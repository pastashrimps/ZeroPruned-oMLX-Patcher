# SPDX-License-Identifier: Apache-2.0
"""Stable dot products and original scale dtypes for compact Flash."""
from functools import cache
import mlx.core as mx
import mlx.nn as nn
@cache
def _kernel():
    return mx.fast.metal_kernel(name='flash_affine8_fixed',input_names=['x','w','scales','bias'],
            output_names=['y'],ensure_row_contiguous=True,source="""
        const uint lane=thread_position_in_grid.x & 31u;
        const uint row=(thread_position_in_grid.x>>5u)*2u;
        const uint K=uint(w_shape[1])*4u;
        const uint R=uint(w_shape[0]);
        float sums[NT][2]={};
        for (uint i=lane*8u; i<K; i+=256u){
            float a[NT][8];
            float total[NT]={};
            #pragma unroll
            for(uint t=0;t<NT;++t) {
                #pragma unroll
                for(uint k=0;k<8u;++k) {
                    a[t][k]=float(x[t*K+i+k]);
                    total[t]+=a[t][k];
                }
            }
            #pragma unroll
            for(uint r=0;r<2u;++r){
                const uint j=((row+r)*K+i);
                const uint2 codes=((const device uint2*)w)[j/8u];
                const float scale=float(scales[j/64u]);
                const float b=float(bias[j/64u]);
                #pragma unroll
                for(uint t=0;t<NT;++t){
                    float accum=0.0f;
                    #pragma unroll
                    for(uint k=0;k<8u;++k)
                        accum=fma(a[t][k],float((codes[k/4u]>>((k&3u)*8u))&255u),accum);
                    sums[t][r]=fma(accum,scale,fma(total[t],b,sums[t][r]));
                }
            }
        }
        #pragma unroll
        for(uint t=0;t<NT;++t){
            #pragma unroll
            for(uint r=0;r<2u;++r){
                const float v=simd_sum(sums[t][r]);
                if(!lane)y[t*R+row+r]=v;
            }
        }
        """)

def dot(x,w):
    if x.size//x.shape[-1]==1 or x.size//x.shape[-1]>4:return x@w.T
    flat=x.reshape(-1,x.shape[-1])
    return mx.concatenate([flat[i:i+1]@w.T for i in range(flat.shape[0])],0).reshape(*x.shape[:-1],w.shape[0])


@cache
def multi_head(n):
    # Each output row uses the same 32-lane, four-weight dot as the direct BF16 head.
    return mx.fast.metal_kernel(name=f'flash_mtp_verify_{n}',input_names=['h','w'],output_names=['y'],source="""
    const uint r=thread_position_in_grid.x/32u;
    const uint lane=thread_position_in_grid.x & 31u;
    float sum[N]={};
    for (uint i=lane*4u;i<5632u;i+=128u) {
        const bfloat4 b=*reinterpret_cast<const device bfloat4*>(w+r*5632u+i);
        #pragma unroll
        for(uint t=0;t<N;++t){
            const bfloat4 a=*reinterpret_cast<const device bfloat4*>(h+t*5632u+i);
            #pragma unroll
            for(uint j=0;j<4u;++j) sum[t]+=float(a[j])*float(b[j]);
        }
    }
    #pragma unroll
    for (uint t=0;t<N;++t) {
        #pragma unroll
        for(ushort o=16;o;o/=2) sum[t]+=simd_shuffle_down(sum[t],o);
        if (!lane)y[t*262144u+r]=sum[t];
    }
    """,ensure_row_contiguous=True)

@cache
def conv_kernel():
    return mx.fast.metal_kernel(name='flash_gdp_conv4',input_names=['win','w'],output_names=['out'],source="""
    uint i=thread_position_in_grid.x;
    const uint c=i%28160u;
    const uint p=i+3u*28160u*(i/(uint(win_shape[1]-3)*28160u));
    float a=0.0f;
    #pragma unroll
    for (uint j=0;j<4;++j) a+=float(win[p+j*28160u])*float(w[c*4u+j]);
    out[i]=bfloat(a/(1.0f+exp(-a)));
    """,ensure_row_contiguous=True)


def convolution(win,w):
    b,t,c=win.shape
    if t<=3 or c!=28160 or w.shape!=(c,4,1):
        raise ValueError("Bad Flash convolution dimensions")
    return conv_kernel()(inputs=[win,w],grid=(b*(t-3)*c,1,1),threadgroup=(256,1,1),
        output_shapes=[(b,t-3,c)],output_dtypes=[mx.bfloat16])[0]

def clamp(x,scale):
    z=(scale*mx.tanh(x.astype(mx.float32)/scale)).astype(x.dtype)
    u=mx.maximum(z,mx.array(0,dtype=x.dtype))
    return u*u

def target_moe(m,x,shortcut):
    # The checkpoint uses FP32 routing and FP32 weighted accumulation.
    b,t,d=x.shape
    shared=m.shared_experts(x)
    sc=shortcut.reshape(-1,d)
    lg=dot(sc.astype(mx.float32),m.gate.weight)
    scores=mx.sigmoid(lg)
    keys=lg+m.router_biases
    selected=mx.argpartition(-keys,kth=9,axis=-1)[:,:10]
    top=mx.take_along_axis(scores,selected,axis=-1)
    weights=(top/mx.sum(top,axis=-1,keepdims=True))*m.routed_scaling_factor
    z=m.routed_expert_down_proj(sc).astype(mx.bfloat16).reshape(b,t,1536)
    output=m.switch_mlp(z,selected.reshape(b,t,10),scores=weights,weighted_sum=True)
    xf=output.astype(mx.float32)
    inv=mx.rsqrt(mx.mean(xf*xf,axis=-1,keepdims=True)+m.routed_expert_norm.eps)
    n=(xf*inv*m.routed_expert_norm.weight.astype(mx.float32)).astype(x.dtype)
    return m.routed_expert_up_proj(n).reshape(b,t,d)+shared

class Affine(nn.Module):
    """Execute the original 8-bit affine codes with their FP16 or BF16 scale arrays."""
    def __init__(self,w,s,b,embed=False):
        super().__init__()
        r,k=w.shape
        if not (k%64==0 and r%4==0 and b.shape==s.shape==(r,k//16)
                and w.dtype==mx.uint32 and s.dtype==b.dtype and s.dtype in (mx.float16,mx.bfloat16)):
            raise ValueError("Unexpected affine projection")
        self.weight,self.scales,self.biases=w,s,b
        self.embed=embed
    def __call__(self,x):
        if self.embed:
            return mx.dequantize(self.weight[x],scales=self.scales[x],biases=self.biases[x],
                                  bits=8,group_size=64,mode='affine').astype(mx.bfloat16)
        n=x.size//x.shape[-1]
        if x.shape[-1]!=self.weight.shape[-1]*4:raise ValueError("Wrong affine input")
        if n<=4 and self.scales.dtype==mx.float16:
            r=self.weight.shape[0]
            return _kernel()(inputs=[x,self.weight,self.scales,self.biases],template=[('NT',n)],
                grid=(r*16,1,1),threadgroup=(64,1,1),output_dtypes=[mx.float32],
                output_shapes=[(*x.shape[:-1],r)])[0]
        return mx.quantized_matmul(x,self.weight,self.scales,self.biases,transpose=True,
                                  bits=8,group_size=64,mode='affine')

class BFHead(nn.Module):
    """Read BF16 words directly and reduce logits in FP32, including verification."""
    def __init__(self,w):
        super().__init__()
        if w.shape!=(262144,5632) or w.dtype!=mx.bfloat16:raise ValueError("Bad output head")
        self.weight=w
    def __call__(self,x):
        n=x.size//5632
        if 1<=n<=4:
            return multi_head(n)(inputs=[x.astype(mx.bfloat16),self.weight],template=[('N',n)],
                grid=(262144*32,1,1),threadgroup=(128,1,1),
                output_shapes=[(*x.shape[:-1],262144)],output_dtypes=[mx.float32])[0]
        # Chunk the vocabulary so prefill does not materialize a second FP32 head.
        return mx.concatenate([x.astype(mx.float32)@self.weight[i:i+8192].astype(mx.float32).T
                               for i in range(0,262144,8192)],axis=-1)

class Unquantized(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.weight=w
    def __call__(self,x):
        return dot(x,self.weight)

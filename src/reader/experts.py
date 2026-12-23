# SPDX-License-Identifier: Apache-2.0
"""Flash MXFP4 banks with a compressed, GPU-indexable E8M0 stream per projection."""
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from . import tiles,pr_packed
from ....custom_kernels.quant_matmul import fast as quant_fast

class PackedExperts(nn.Module):
    @property
    def offloaded(self):
        return False

    def __init__(self,up,down,s1,s2,mask=None):
        super().__init__()
        self.p64_target=mask is not None
        self.native_oq=False
        if mask is not None:
            if mask.shape!=(512,896) or mask.dtype!=mx.uint8:raise ValueError('Invalid Flash channel masks')
            m=np.asarray(mask)
            bits=np.unpackbits(m,axis=1,bitorder='little')
            pop=bits.reshape(512,448,16).sum(axis=-1,dtype=np.uint32)
            prefix=np.cumsum(pop,axis=1,dtype=np.uint32)
            lens=prefix[:,-1].astype(np.int32)
            seg=(m.view('<u2').astype(np.uint32)<<16)|(prefix-pop)
        else:
            lens=np.full(512,7168,dtype=np.int32)
            seg=np.tile((np.arange(448,dtype=np.uint32)*16)|np.uint32(0xffff0000),(512,1))
        self.live=int(lens.sum())
        rows=(lens+7)&~7
        if np.min(rows)<=0:raise ValueError('Invalid Flash widths')
        offsets=np.zeros(513,dtype=np.int32);np.cumsum(rows,out=offsets[1:])
        self.cap=int(rows.max())
        total=int(offsets[-1])
        if not (up.dtype==down.dtype==mx.uint32 and up.size==down.size==total*192):
            raise ValueError('Unexpected Flash weight geometry')
        self.up=up.reshape(-1,192);self.down=down.reshape(-1)
        self.offsets,self.seg=mx.array(offsets),mx.array(seg)
        self.si,self.sp=parts(s1,total*48)
        self.di,self.dp=parts(s2,176160768)
        self.exponent_bytes=s1.nbytes+s2.nbytes
        self.tiled=0
        self.vectors=0

    def __call__(self,x,indices,scores=None,weighted_sum=False):
        b,t,d=x.shape
        if d!=1536 or indices.shape!=(b,t,10):raise ValueError('Bad Flash routing')
        n=b*t
        a=x.astype(mx.bfloat16).reshape(1,n,d)
        ids=indices.astype(mx.uint32).reshape(1,n,10)
        bank=(self.up,(self.si,self.sp),self.down,(self.di,self.dp),self.offsets,self.seg)
        # Split the flattened batch only across token rows. Attention and sequence
        # boundaries are managed by the standard oMLX scheduler.
        groups=(n+1023)//1024
        step=(n+groups-1)//groups
        chunks=[]
        # Match SwitchClampedReLU2MLP in the native 0.8.7 reader. The
        # one/two-row unsorted path uses the ordinary BF16 weighted sum.
        fused=(self.native_oq and weighted_sum and (n*10>=64 or t>2)
               and 10 in quant_fast.moe_weighted_sum_top_ks())
        for lo in range(0,n,step):
            hi=min(n,lo+step)
            w=scores.reshape(1,n,10)[:,lo:hi] if fused else None
            if hi-lo>=205:
                self.tiled+=1
                out=tiles.prefill(a[:,lo:hi],ids[:,lo:hi],bank,self.cap,
                                  native=self.native_oq,combine=w)
                if fused:
                    chunks.append(out.reshape(-1,d))
                    continue
            else:
                self.vectors+=1
                out=pr_packed.decode(a[:,lo:hi],ids[:,lo:hi],bank,self.cap)
            if fused:
                # The vector kernel emits unsorted routes. An identity
                # permutation presents them to the same fused reducer.
                inv=mx.arange((hi-lo)*10,dtype=mx.uint32)
                out=quant_fast.moe_weighted_sum(out.reshape(-1,1,d),inv,w)
                chunks.append(out.reshape(-1,d))
                continue
            if weighted_sum:
                w=scores.reshape(n,10)[lo:hi,:,None]
                vals=out.reshape(-1,10,1536)
                if self.p64_target:
                    out=mx.sum(vals.astype(mx.float32)*w,axis=1).astype(mx.bfloat16)
                else:
                    out=mx.sum(vals*w.astype(vals.dtype),axis=1)
            chunks.append(out)
        y=chunks[0] if len(chunks)==1 else mx.concatenate(chunks,axis=0 if weighted_sum else 1)
        return y.reshape(b,t,d) if weighted_sum else y.reshape(b,t,10,d)

def parts(x,length):
    if x.ndim!=1 or x.dtype!=mx.uint32 or length%64:raise ValueError("Bad p64 shape")
    n=length//64
    from .exponents import validate
    validate(np.asarray(x), length)
    return x[:n],x[n:]

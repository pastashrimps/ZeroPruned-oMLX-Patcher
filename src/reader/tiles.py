"""Sorted tiled runs of 205-1024 prompt tokens, using only the packed scales."""
import mlx.core as mx
from .tile_up import project_up
from .tile_down import project_down
from .precision import clamp as _clamped_relu2

def routes(z, ids):
    n=z.shape[1]
    assert z.shape==(1,n,1536) and ids.shape==(1,n,10) and ids.dtype==mx.uint32 and z.dtype==mx.bfloat16
    assert 205<=n<=1024
    flat=ids.reshape(-1)
    order=mx.argsort(flat).astype(mx.uint32)
    idx=flat[order]
    inverse=mx.argsort(order)
    return z.reshape(n,1,1536),order//10,idx,inverse
def prefill(z,ids,bank,cap,*,native=False,combine=None):
    a,rowmap,idx,inv=routes(z,ids)
    w1,s1,w2,s2,off,seg=bank
    if off.shape!=(513,) or seg.size!=512*448 or not 0<cap<=7168 or cap%8:
        raise ValueError('Invalid expert bank')
    h=project_up(a,rowmap,idx,w1,s1,off,seg,cap)
    if native:
        from ..kernels import clamped_relu2_fast
        h=clamped_relu2_fast(h,16.)
    else:
        h=_clamped_relu2(h,16.)
    out=project_down(h,idx,w2,s2,off,seg)
    if combine is not None:
        from ....custom_kernels.quant_matmul import fast as quant_fast
        return quant_fast.moe_weighted_sum(out,inv,combine)
    return out[inv].reshape(1,z.shape[1],10,1536)

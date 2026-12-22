# SPDX-License-Identifier: Apache-2.0
"""M1 Ultra: one SIMD group per eight-head Qwen4 sparse attention tile."""

import functools
import logging

import mlx.core as mx

from omlx.utils.hardware import is_m1_ultra

SPLIT_AT = 32768
_failed = set()
_proven = set()

_PREFIX = r"""
    // Each lane holds two adjacent columns of an 8x8 MMA fragment.
    // No second (padded) SIMD group and no shared-memory transpose.
    int l=thread_index_in_simdgroup;
    int r=l/16*4+(l%8)/2, c=(l/8%2)*4+(l%2)*2;
    int t=thread_position_in_grid.x/32;
    int h=threadgroup_position_in_grid.y;
    int last=offset+t;
    int blocks=(last+1)/4;
    int nk=k_shape[2];
    auto qp=q+(h*8+r)*q_strides[1]+t*q_strides[2]+c;
"""
_JOINT = r"""
    auto kp=k+h*k_strides[1];
    auto vp=v+h*v_strides[1];
"""
_SPLIT = r"""
    auto kp=h ? k1 : k;
    auto vp=h ? v1 : v;
"""
_BODY = r"""
    auto ids=idx+t*512;
    float mxv=-3.402823466e38f, den=0;
    simdgroup_float8x8 out[32];
    #pragma clang loop unroll(full)
    for(int d=0;d<32;d++) out[d]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    // 512 selected four-token blocks, then up to three causal tail tokens.
    for(int tile=0;tile<33;tile++){
        simdgroup_float8x8 s[8];
        int kr[8],vr[8];
        #pragma clang loop unroll(full)
        for(int j=0;j<8;j++){
            s[j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
            int slot=tile*16+j*2;
            if(tile==32){
                kr[j]=j==0 ? blocks*4+c : -1;
                vr[j]=j==0 ? blocks*4+r : -1;
            }else{
                uint kb=ids[slot+c/4], vb=ids[slot+r/4];
                kr[j]=(slot+c/4<blocks && kb<uint(nk/4)) ? int(kb)*4+c%4 : -1;
                vr[j]=(slot+r/4<blocks && vb<uint(nk/4)) ? int(vb)*4+r%4 : -1;
            }
        }
        #pragma clang loop unroll_count(4)
        for(int d=0;d<32;d++){
            simdgroup_float8x8 a;
            half2 x=*((const device half2*)(qp+d*8));
            a.thread_elements()[0]=float(x.x);
            a.thread_elements()[1]=float(x.y);
            #pragma clang loop unroll(full)
            for(int j=0;j<8;j++){
                simdgroup_float8x8 b;
                int p=clamp(kr[j],0,nk-1);
                b.thread_elements()[0]=float(kp[p*k_strides[2]+d*8+r]);
                b.thread_elements()[1]=float(kp[min(p+1,nk-1)*k_strides[2]+d*8+r]);
                simdgroup_multiply_accumulate(s[j],a,b,s[j]);
            }
        }
        // Match Steel's 64-key online softmax and ordered fragment reductions.
        float hi=mxv;
        #pragma clang loop unroll(full)
        for(int j=0;j<8;j++){
            for(int e=0;e<2;e++){
                int p=kr[j]+e;
                s[j].thread_elements()[e]=(kr[j]>=0 && p<=last && p<nk)
                    ? s[j].thread_elements()[e]*(M_LOG2E_F/16.f) : -INFINITY;
            }
            float f=max(s[j].thread_elements()[0],s[j].thread_elements()[1]);
            f=max(f,simd_shuffle_xor(f,1));
            hi=max(hi,max(f,simd_shuffle_xor(f,8)));
        }
        float factor=fast::exp2(mxv-hi), total=0;
        mxv=hi;
        #pragma clang loop unroll(full)
        for(int j=0;j<8;j++){
            for(int e=0;e<2;e++)
                s[j].thread_elements()[e]=fast::exp2(s[j].thread_elements()[e]-hi);
            float f=s[j].thread_elements()[0]+s[j].thread_elements()[1];
            f+=simd_shuffle_xor(f,1);
            total+=f+simd_shuffle_xor(f,8);
        }
        den=den*factor+total;
        #pragma clang loop unroll(full)
        for(int d=0;d<32;d++){
            for(int e=0;e<2;e++) out[d].thread_elements()[e]*=factor;
            #pragma clang loop unroll(full)
            for(int j=0;j<8;j++){
                simdgroup_float8x8 b;
                int p=vr[j];
                half2 value=(p>=0 && p<=last && p<nk) ?
                    *((const device half2*)(vp+p*v_strides[2]+d*8+c)) : half2(0);
                b.thread_elements()[0]=float(value.x);
                b.thread_elements()[1]=float(value.y);
                simdgroup_multiply_accumulate(out[d],s[j],b,out[d]);
            }
        }
    }
    for(int d=0;d<32;d++)
        for(int e=0;e<2;e++)
            y[((h*8+r)*q_shape[2]+t)*256+d*8+c+e]=half(out[d].thread_elements()[e]/den);
"""
SOURCE = _PREFIX + _JOINT + _BODY


@functools.cache
def _kernel(split):
    names = ["q", "k", "k1", "v", "v1"] if split else ["q", "k", "v"]
    return mx.fast.metal_kernel(
        name="m1_qsa_heads" if split else "m1_qsa",
        input_names=names + ["idx", "offset"],
        output_names=["y"],
        source=_PREFIX + _SPLIT + _BODY if split else SOURCE,
        ensure_row_contiguous=True,
    )


def _sparse(q, k, v, idx, offset, split):
    # Reserved KV has a gap between heads. Each head's live prefix is
    # contiguous, so passing the views separately avoids two full copies.
    kv = [k[:, :1], k[:, 1:], v[:, :1], v[:, 1:]] if split else [k, v]
    return _kernel(split)(
        inputs=[q, *kv, mx.contiguous(idx), offset],
        grid=(q.shape[2] * 32, 2, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]


def try_sparse(q, k, v, idx, offset):
    """Called after qsa_fast's native shape, dtype and offset checks."""
    split = k.shape[2] >= SPLIT_AT
    if (
        split in _failed
        or q.dtype != mx.float16
        or q.shape[1] != 16
        or q.shape[2] < 256
        or offset < 2048
        or k.shape[2] > 65536
        or not is_m1_ultra()
    ):
        return None
    try:
        out = _sparse(q, k, v, idx, offset, split)
        if split not in _proven:
            mx.eval(out)
            _proven.add(split)
        return out
    except RuntimeError as error:
        _failed.add(split)
        logging.getLogger(__name__).warning(
            "M1 Ultra sparse attention failed (split=%s): %s", split, error
        )
        return None

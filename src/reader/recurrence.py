# SPDX-License-Identifier: Apache-2.0
# Local trimmed Mistral Large 5 Metal recurrence from jundot/omlx.
# Run the same sequential recurrence for all lengths, retaining our normalization epsilon.
import mlx.core as mx
from typing import Any
_GDP_METAL_SOURCE = """
    // 8 lanes per value row -> 4 rows in parallel per simdgroup (32 threads/tg).
    // Grid: (32, Dv/4, B*Hv), threadgroup: (32, 1, 1).
    uint lane = thread_position_in_threadgroup.x;       // 0..31
    uint row_in_sg = lane >> 3;                         // 0..3
    uint rlane = lane & 7;                              // 0..7
    uint v_row = threadgroup_position_in_grid.y * 4 + row_in_sg;
    uint bh = threadgroup_position_in_grid.z;           // 0..(B*Hv - 1)

    const uint T = q_shape[1];
    const uint HV = q_shape[2];
    const uint B_HV = q_shape[0] * HV;
    if (bh >= B_HV) return;

    uint b = bh / HV;
    uint h = bh % HV;

    // Coalesced 4-element chunks per lane: 8 lanes * 4 = 32 contiguous K-elements/chunk.
    // State layout: [B, HV, DV, DK]
    const uint state_row_off = (bh * DV + v_row) * DK;
    float s[K_PER_LANE];
    for (uint c = 0; c < K_CHUNKS; ++c) {
        const uint base = state_row_off + c * 32 + rlane * 4;
        s[c * 4 + 0] = state_in[base + 0];
        s[c * 4 + 1] = state_in[base + 1];
        s[c * 4 + 2] = state_in[base + 2];
        s[c * 4 + 3] = state_in[base + 3];
    }

    const float q_scale = rsqrt(float(DK));
    const float eps = 1e-12f;

    for (uint t = 0; t < T; ++t) {
        const uint bth = (b * T + t) * HV + h;
__MASK_CHECK__

        // 1. Apply per-token scalar decay once before Householder updates.
        float g_val = g[bth];
        for (uint ki = 0; ki < K_PER_LANE; ++ki) {
            s[ki] *= g_val;
        }

        // 2. Apply H_STEPS sequential rank-1 Householder delta updates.
        // k: [B, T, HV, H_STEPS, DK], v: [B, T, HV, H_STEPS, DV], beta: [B, T, HV, H_STEPS]
        for (uint m = 0; m < H_STEPS; ++m) {
            const uint bthm = bth * H_STEPS + m;
            const uint k_base = bthm * DK;
            float kv[K_PER_LANE];
            float k_sq = 0.0f;
            for (uint c = 0; c < K_CHUNKS; ++c) {
                const uint off = k_base + c * 32 + rlane * 4;
                float k0 = float(k[off + 0]);
                float k1 = float(k[off + 1]);
                float k2 = float(k[off + 2]);
                float k3 = float(k[off + 3]);
                kv[c * 4 + 0] = k0;
                kv[c * 4 + 1] = k1;
                kv[c * 4 + 2] = k2;
                kv[c * 4 + 3] = k3;
                k_sq = fma(k0, k0, fma(k1, k1, fma(k2, k2, fma(k3, k3, k_sq))));
            }
            k_sq += simd_shuffle_xor(k_sq, 4);
            k_sq += simd_shuffle_xor(k_sq, 2);
            k_sq += simd_shuffle_xor(k_sq, 1);
            float k_inv = rsqrt(k_sq + eps);

            float pred = 0.0f;
            for (uint ki = 0; ki < K_PER_LANE; ++ki) {
                kv[ki] *= k_inv;
                pred = fma(s[ki], kv[ki], pred);
            }
            pred += simd_shuffle_xor(pred, 4);
            pred += simd_shuffle_xor(pred, 2);
            pred += simd_shuffle_xor(pred, 1);

            float delta = beta[bthm] * (float(v[bthm * DV + v_row]) - pred);
            for (uint ki = 0; ki < K_PER_LANE; ++ki) {
                s[ki] = fma(delta, kv[ki], s[ki]);
            }
        }

        // 3. Read output with L2-normalized & scaled q after all updates.
        const uint q_base = bth * DK;
        float qv[K_PER_LANE];
        float q_sq = 0.0f;
        for (uint c = 0; c < K_CHUNKS; ++c) {
            const uint off = q_base + c * 32 + rlane * 4;
            float q0 = float(q[off + 0]);
            float q1 = float(q[off + 1]);
            float q2 = float(q[off + 2]);
            float q3 = float(q[off + 3]);
            qv[c * 4 + 0] = q0;
            qv[c * 4 + 1] = q1;
            qv[c * 4 + 2] = q2;
            qv[c * 4 + 3] = q3;
            q_sq = fma(q0, q0, fma(q1, q1, fma(q2, q2, fma(q3, q3, q_sq))));
        }
        q_sq += simd_shuffle_xor(q_sq, 4);
        q_sq += simd_shuffle_xor(q_sq, 2);
        q_sq += simd_shuffle_xor(q_sq, 1);
        float q_inv = rsqrt(q_sq + eps) * q_scale;

        float acc = 0.0f;
        for (uint ki = 0; ki < K_PER_LANE; ++ki) {
            acc = fma(s[ki], qv[ki] * q_inv, acc);
        }
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (rlane == 0) {
            y[bth * DV + v_row] = T_IO(acc);
        }
__STEP_STORE__
    }

__FINAL_STORE__
"""

_GDP_STEP_STORE = """
        {
            const uint step_row_off = (bth * DV + v_row) * DK;
            for (uint c = 0; c < K_CHUNKS; ++c) {
                const uint sbase = step_row_off + c * 32 + rlane * 4;
                state_out[sbase + 0] = s[c * 4 + 0];
                state_out[sbase + 1] = s[c * 4 + 1];
                state_out[sbase + 2] = s[c * 4 + 2];
                state_out[sbase + 3] = s[c * 4 + 3];
            }
        }
"""

_GDP_FINAL_STORE = """
    // Store final state slice back to global memory.
    for (uint c = 0; c < K_CHUNKS; ++c) {
        const uint base = state_row_off + c * 32 + rlane * 4;
        state_out[base + 0] = s[c * 4 + 0];
        state_out[base + 1] = s[c * 4 + 1];
        state_out[base + 2] = s[c * 4 + 2];
        state_out[base + 3] = s[c * 4 + 3];
    }
"""

_GDP_MASK_CHECK = """
        if (!mask[b * T + t]) {
            if (rlane == 0) {
                y[bth * DV + v_row] = T_IO(0.0f);
            }
__MASK_STEP_STORE__
            continue;
        }
"""

_GDP_KERNEL_CACHE: dict[tuple[bool, int, bool], Any] = {}


def _get_gdp_kernel(
    has_mask: bool, k_chunks: int, return_all_states: bool = False
) -> Any:
    key = (has_mask, k_chunks, return_all_states)
    kernel = _GDP_KERNEL_CACHE.get(key)
    if kernel is None:
        inputs = ["q", "k", "v", "g", "beta", "state_in"]
        if has_mask:
            inputs.append("mask")
        mask_code = (
            _GDP_MASK_CHECK.replace(
                "__MASK_STEP_STORE__",
                _GDP_STEP_STORE if return_all_states else "",
            )
            if has_mask
            else ""
        )
        source = (
            _GDP_METAL_SOURCE.replace("__MASK_CHECK__", mask_code)
            .replace("__STEP_STORE__", _GDP_STEP_STORE if return_all_states else "")
            .replace("__FINAL_STORE__", "" if return_all_states else _GDP_FINAL_STORE)
        )
        kernel = mx.fast.metal_kernel(
            name=f"p64_gdp_recur8_m{int(has_mask)}_c{k_chunks}_a{int(return_all_states)}",
            input_names=inputs,
            output_names=["y", "state_out"],
            source=source,
        )
        _GDP_KERNEL_CACHE[key] = kernel
    return kernel


def gdp_recurrence(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | None = None,
    mask: mx.array | None = None,
    return_all_states: bool = False,
) -> tuple[mx.array, mx.array]:
    batch, seq_len, n_heads, head_k = q.shape
    h_steps = k.shape[3]
    head_v = v.shape[-1]
    if batch<1 or (n_heads,head_k,h_steps,head_v)!=(40,128,3,64): raise ValueError("Wrong GDP dimensions")
    state_in = mx.zeros((batch,n_heads,head_v,head_k),dtype=mx.float32) if state is None else state
    io_dtype=q.dtype
    k_chunks = head_k // 32
    k_per_lane = head_k // 8
    has_mask = mask is not None
    kernel = _get_gdp_kernel(has_mask, k_chunks, return_all_states=return_all_states)

    inputs = [
        mx.contiguous(q),
        mx.contiguous(k),
        mx.contiguous(v),
        mx.contiguous(g.astype(mx.float32)),
        mx.contiguous(beta.astype(mx.float32)),
        mx.contiguous(state_in),
    ]
    if has_mask:
        inputs.append(mx.contiguous(mask.astype(mx.bool_)))

    y, state_out = kernel(
        inputs=inputs,
        template=[
            ("T_IO", io_dtype),
            ("DV", head_v),
            ("DK", head_k),
            ("H_STEPS", h_steps),
            ("K_PER_LANE", k_per_lane),
            ("K_CHUNKS", k_chunks),
        ],
        grid=(32, head_v // 4, batch * n_heads),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (batch, seq_len, n_heads, head_v),
            (batch, seq_len, n_heads, head_v, head_k)
            if return_all_states
            else (batch, n_heads, head_v, head_k),
        ],
        output_dtypes=[io_dtype, mx.float32],
    )
    return y, state_out

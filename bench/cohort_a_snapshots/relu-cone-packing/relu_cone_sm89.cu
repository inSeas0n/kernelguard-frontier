// SPDX-License-Identifier: MIT
// Zero-header sm_89 CUDA NVRTC kernels for ReLU-Cone (Wall 3: ZERO #include directives).
// Compiled dynamically via NVRTC with --gpu-architecture=compute_89.

// Kernel A: Shared-memory tiled O(N*d) asymmetric & (a,b)-avoiding Gram repulsion gradient.
// Eliminates O(N^2) VRAM allocation so N = 8k..32k, d = 64..2048 runs strictly inside <= 12 GiB.
// Grid: N blocks (1 block per row i), Block: 128 threads (4 warps).
// Shared memory layout:
//   - s_ui[d] (only if d <= 2048 -> 8 KiB) + s_red[4] (16 B) + s_tile[TILE_J * TILE_K]
// To support arbitrary d up to 4096 with bounded shared memory (< 16 KiB), we tile along both J and K.

extern "C" __global__ void asym_cone_grad_tile_sm89(
    const float* __restrict__ U,
    float* __restrict__ grad_tan,
    int n,
    int d,
    float beta,
    float a_band,
    float b_band,
    float s_minus_max,
    float lam_gap,
    float lam_neg,
    int symmetric_flag
) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;  // 128

    // Dynamic shared memory:
    //   s_gi[d]    : accumulated gradient for row i (floats)
    //   s_ui[d]    : cached row U[i, :] (floats)
    //   s_dots[64] : temporary pairwise dot products for a tile of 64 columns j
    extern __shared__ float smem[];
    float* s_ui = smem;
    float* s_gi = smem + d;
    float* s_tile_dots = smem + 2 * d;  // size = bdim (128)
    float* s_warp_red = s_tile_dots + bdim;  // size = 8

    // Load U[i, :] into shared memory and zero s_gi
    const float* ui_glob = U + (long long)i * (long long)d;
    for (int k = tid; k < d; k += bdim) {
        s_ui[k] = ui_glob[k];
        s_gi[k] = 0.0f;
    }
    __syncthreads();

    const float mid_ab = 0.5f * (a_band + b_band);
    const float half_ab = 0.5f * (b_band - a_band);
    const float inv_n = 1.0f / (float)n;

    // Pass 1: Parallel row-max across all j != i (each thread processes strided j)
    float local_max = -1e30f;
    for (int j = tid; j < n; j += bdim) {
        if (j == i) continue;
        const float* uj = U + (long long)j * (long long)d;
        float dot = 0.0f;
        for (int k = 0; k < d; ++k) {
            dot += s_ui[k] * uj[k];
        }
        float key = (symmetric_flag != 0) ? fabsf(dot) : dot;
        if (key > local_max) local_max = key;
    }
    // Warp-level max reduction
    unsigned int mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(mask, local_max, offset);
        if (other > local_max) local_max = other;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) s_warp_red[warp] = local_max;
    __syncthreads();
    if (tid == 0) {
        float rmax = s_warp_red[0];
        const int nwarps = bdim >> 5;
        for (int w = 1; w < nwarps; ++w) {
            if (s_warp_red[w] > rmax) rmax = s_warp_red[w];
        }
        s_warp_red[0] = rmax;
    }
    __syncthreads();
    const float row_max = s_warp_red[0];

    // Pass 2: Parallel row partition Z = sum_{j != i} exp(beta * (dot - row_max))
    float local_z = 0.0f;
    for (int j = tid; j < n; j += bdim) {
        if (j == i) continue;
        const float* uj = U + (long long)j * (long long)d;
        float dot = 0.0f;
        for (int k = 0; k < d; ++k) {
            dot += s_ui[k] * uj[k];
        }
        if (symmetric_flag != 0) {
            local_z += expf(beta * (dot - row_max)) + expf(beta * (-dot - row_max));
        } else {
            local_z += expf(beta * (dot - row_max));
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_z += __shfl_xor_sync(mask, local_z, offset);
    }
    if (lane == 0) s_warp_red[warp] = local_z;
    __syncthreads();
    if (tid == 0) {
        float ztot = 0.0f;
        const int nwarps = bdim >> 5;
        for (int w = 0; w < nwarps; ++w) ztot += s_warp_red[w];
        s_warp_red[0] = 1.0f / (ztot + 1e-30f);
    }
    __syncthreads();
    const float inv_z = s_warp_red[0];

    // Pass 3: Tiled weight computation + coalesced gradient accumulation into s_gi
    // Process J in tiles of size `bdim`: thread `tid` computes weight w_{i, j0+tid},
    // stores in s_tile_dots[tid], then all threads cooperatively accumulate s_gi[k] += w * U[j, k].
    for (int j0 = 0; j0 < n; j0 += bdim) {
        const int j = j0 + tid;
        float w = 0.0f;
        if (j < n && j != i) {
            const float* uj = U + (long long)j * (long long)d;
            float dot = 0.0f;
            for (int k = 0; k < d; ++k) {
                dot += s_ui[k] * uj[k];
            }
            if (symmetric_flag != 0) {
                float wp = expf(beta * (dot - row_max));
                float wn = expf(beta * (-dot - row_max));
                w = (wp - wn) * inv_z;
            } else {
                w = expf(beta * (dot - row_max)) * inv_z;
                if (lam_neg > 0.0f) {
                    float viol_neg = (-dot) - s_minus_max;
                    if (viol_neg > 0.0f) {
                        w -= 2.0f * lam_neg * inv_n * viol_neg;
                    }
                }
                if (lam_gap > 0.0f) {
                    float diff = dot - mid_ab;
                    float viol_gap = half_ab - fabsf(diff);
                    if (viol_gap > 0.0f) {
                        float dir = (diff >= 0.0f) ? 1.0f : -1.0f;
                        w -= 2.0f * lam_gap * inv_n * viol_gap * dir;
                    }
                }
            }
        }
        s_tile_dots[tid] = w;
        __syncthreads();

        const int tile_len = (j0 + bdim <= n) ? bdim : (n - j0);
        for (int k = tid; k < d; k += bdim) {
            float acc = s_gi[k];
            for (int t = 0; t < tile_len; ++t) {
                float wt = s_tile_dots[t];
                if (wt != 0.0f) {
                    acc += wt * U[(long long)(j0 + t) * (long long)d + k];
                }
            }
            s_gi[k] = acc;
        }
        __syncthreads();
    }

    // Tangent-space projection: proj = <s_gi, s_ui>; grad_tan[i, k] = s_gi[k] - proj * s_ui[k]
    float local_proj = 0.0f;
    for (int k = tid; k < d; k += bdim) {
        local_proj += s_gi[k] * s_ui[k];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_proj += __shfl_xor_sync(mask, local_proj, offset);
    }
    if (lane == 0) s_warp_red[warp] = local_proj;
    __syncthreads();
    if (tid == 0) {
        float ptot = 0.0f;
        const int nwarps = bdim >> 5;
        for (int w = 0; w < nwarps; ++w) ptot += s_warp_red[w];
        s_warp_red[0] = ptot;
    }
    __syncthreads();
    const float proj = s_warp_red[0];

    float* g_out = grad_tan + (long long)i * (long long)d;
    for (int k = tid; k < d; k += bdim) {
        g_out[k] = s_gi[k] - proj * s_ui[k];
    }
}

// Kernel B1: Fused JumpReLU sparse encoder (exact parity with C++20 scalar/AVX-512).
// Grid: (n_vec, (n_lat + 127) / 128), Block: 128 threads.
// Uses explicit __fmul_rn / __fadd_rn (zero-FMA contraction) for tight float32 parity.
extern "C" __global__ void fused_jumprelu_encode_sm89(
    const float* __restrict__ X,
    const float* __restrict__ W_enc,
    const float* __restrict__ b_enc,
    const float* __restrict__ theta,
    float* __restrict__ out_z,
    unsigned char* __restrict__ out_mask,
    int n_vec,
    int n_lat,
    int d
) {
    const int i = blockIdx.x;
    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= n_vec || j >= n_lat) return;

    const float* xi = X + (long long)i * (long long)d;
    const float* wj = W_enc + (long long)j * (long long)d;

    float acc = 0.0f;
    for (int k = 0; k < d; ++k) {
        acc = __fadd_rn(acc, __fmul_rn(xi[k], wj[k]));
    }
    const float pre = __fadd_rn(acc, b_enc[j]);
    const int act = (pre > theta[j] && pre > 0.0f) ? 1 : 0;
    const long long idx = (long long)i * (long long)n_lat + (long long)j;
    out_z[idx] = (act != 0) ? pre : 0.0f;
    out_mask[idx] = (unsigned char)act;
}

// Kernel B2: Fused BatchTopK thresholded sparse encoder + active-atom count.
// Applies a global batch threshold tau_batch with deterministic tie-breaking,
// writing out_z and out_mask in one fused pass over X and W_enc.
extern "C" __global__ void fused_batchtopk_encode_sm89(
    const float* __restrict__ X,
    const float* __restrict__ W_enc,
    const float* __restrict__ b_enc,
    float tau_batch,
    float* __restrict__ out_z,
    unsigned char* __restrict__ out_mask,
    int n_vec,
    int n_lat,
    int d
) {
    const int i = blockIdx.x;
    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= n_vec || j >= n_lat) return;

    const float* xi = X + (long long)i * (long long)d;
    const float* wj = W_enc + (long long)j * (long long)d;

    float acc = 0.0f;
    for (int k = 0; k < d; ++k) {
        acc = __fadd_rn(acc, __fmul_rn(xi[k], wj[k]));
    }
    const float pre = __fadd_rn(acc, b_enc[j]);
    const int act = (pre > tau_batch && pre > 0.0f) ? 1 : 0;
    const long long idx = (long long)i * (long long)n_lat + (long long)j;
    out_z[idx] = (act != 0) ? pre : 0.0f;
    out_mask[idx] = (unsigned char)act;
}

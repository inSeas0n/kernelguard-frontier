// Cone-RaBitQ v3.0.0 — Zero-Header NVRTC CUDA (sm_89) Algebraic Golay/Leech &
// Progressive Split-Slab 2xGolay FastScan Kernels (supports arbitrary D <= 1536, n_blk24 <= 64).
//
// Zero external CUDA headers: uses pure uint16_t/uint32_t + inline PTX (`cvt.f32.f16`, `lop3.b32`).

typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef unsigned int       uint32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

template <int IMM8>
__device__ __forceinline__ uint32_t lop3_imm(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(d) : "r"(a), "r"(b), "r"(c), "n"(IMM8));
    return d;
}

// ============================================================================
// 1. Z3-UNSAT 21-Op `lop3.b32` 32-Way Bit-Sliced Systematic G24 Parity SLP
//    (3.43x fewer ops than 72 naive 2-input XORs; zero branches, zero LUTs!)
// ============================================================================
__device__ __forceinline__ void slp_g24_parity_lop3_32x(const uint32_t w[12], uint32_t out[12]) {
    uint32_t w12 = lop3_imm<0x96>(w[1], w[7], w[11]);
    uint32_t w13 = lop3_imm<0x96>(w[8], w[4], w12);
    uint32_t w14 = lop3_imm<0x96>(w[6], w13, w[0]);
    uint32_t w15 = lop3_imm<0x96>(w[2], w[8], w[10]);
    uint32_t w16 = lop3_imm<0x96>(w13, w15, w[3]);
    uint32_t w17 = lop3_imm<0x96>(w[1], w[6], w[9]);
    uint32_t w18 = lop3_imm<0x96>(w15, w17, w12);
    uint32_t w19 = lop3_imm<0x96>(w[0], w[2], w[5]);
    uint32_t w20 = lop3_imm<0x96>(w18, w19, w12);
    uint32_t w21 = lop3_imm<0x96>(w19, w[11], w17);
    uint32_t w22 = lop3_imm<0x96>(w16, w21, w[5]);
    uint32_t w23 = lop3_imm<0x96>(w14, w21, w12);
    uint32_t w24 = lop3_imm<0x96>(w20, w[9], w[4]);
    uint32_t w25 = lop3_imm<0x96>(w15, w24, w[3]);
    uint32_t w26 = lop3_imm<0x96>(w22, w24, w19);
    uint32_t w27 = lop3_imm<0x96>(w[3], w[5], w[6]);
    uint32_t w28 = lop3_imm<0x96>(w24, w27, w23);
    uint32_t w29 = lop3_imm<0x96>(w12, w27, w[9]);
    uint32_t w30 = lop3_imm<0x96>(w[4], w[8], w[10]);
    uint32_t w31 = lop3_imm<0x96>(w27, w30, w[11]);
    uint32_t w32 = lop3_imm<0x96>(w19, w30, w[7]);
    out[0] = w25; out[1] = w26; out[2] = w20; out[3] = w32;
    out[4] = w22; out[5] = w23; out[6] = w14; out[7] = w29;
    out[8] = w16; out[9] = w31; out[10] = w28; out[11] = w18;
}

extern "C" __global__ void k_lop3_g24_parity_32x(
    const uint32_t* __restrict__ in_soa,
    uint32_t* __restrict__ out_soa,
    uint32_t n_blocks)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_blocks) return;
    uint32_t w[12], p[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) w[i] = in_soa[(size_t)i * n_blocks + tid];
    slp_g24_parity_lop3_32x(w, p);
    #pragma unroll
    for (int i = 0; i < 12; ++i) out_soa[(size_t)i * n_blocks + tid] = p[i];
}

// ============================================================================
// 2. FP16-Dense & RaBitQ-1.0b GPU Baselines (Arbitrary D <= 1536)
// ============================================================================
extern "C" __global__ void k_fp16_dense_scan(
    const uint32_t* __restrict__ db_h2_soa, // (D/2) * N uint32 half2 pairs
    const float* __restrict__ q_f32,
    float* __restrict__ out_scores,
    uint32_t N,
    uint32_t D)
{
    __shared__ float sq[1536];
    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) sq[i] = q_f32[i];
    __syncthreads();

    uint32_t n_pairs = D >> 1;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < N; tid += stride) {
        float acc = 0.0f;
        for (uint32_t p = 0; p < n_pairs; ++p) {
            uint32_t raw = db_h2_soa[(size_t)p * N + tid];
            float x0 = f16_to_f32((uint16_t)(raw & 0xFFFFu));
            float x1 = f16_to_f32((uint16_t)(raw >> 16));
            acc = fmaf(x0, sq[2u * p], acc);
            acc = fmaf(x1, sq[2u * p + 1u], acc);
        }
        out_scores[tid] = acc;
    }
}

extern "C" __global__ void k_rabitq_1b_scan(
    const uint32_t* __restrict__ db_u32_soa, // n_words32 * N (D = 32 * n_words32)
    const uint16_t* __restrict__ q_nib_lut_h16, // (8 * n_words32) * 16 f16 (<= 12 KiB)
    const float* __restrict__ scales,
    const float* __restrict__ c_est_raw,
    float* __restrict__ out_scores,
    uint32_t N,
    uint32_t n_words32,
    float neg_alpha)
{
    __shared__ uint16_t slut[384 * 16]; // up to 1536D = 12 KiB
    uint32_t lut_len = n_words32 * 128u;
    for (uint32_t i = threadIdx.x; i < lut_len; i += blockDim.x) slut[i] = q_nib_lut_h16[i];
    __syncthreads();

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < N; tid += stride) {
        float acc = 0.0f;
        for (uint32_t w = 0; w < n_words32; ++w) {
            uint32_t v = db_u32_soa[(size_t)w * N + tid];
            uint32_t b = w * 128u;
            acc += f16_to_f32(slut[b +   0u + ( v        & 0xFu)]);
            acc += f16_to_f32(slut[b +  16u + ((v >>  4) & 0xFu)]);
            acc += f16_to_f32(slut[b +  32u + ((v >>  8) & 0xFu)]);
            acc += f16_to_f32(slut[b +  48u + ((v >> 12) & 0xFu)]);
            acc += f16_to_f32(slut[b +  64u + ((v >> 16) & 0xFu)]);
            acc += f16_to_f32(slut[b +  80u + ((v >> 20) & 0xFu)]);
            acc += f16_to_f32(slut[b +  96u + ((v >> 24) & 0xFu)]);
            acc += f16_to_f32(slut[b + 112u + ((v >> 28) & 0xFu)]);
        }
        out_scores[tid] = scales[tid] * acc + neg_alpha * c_est_raw[tid];
    }
}

// ============================================================================
// 3. Cone-GFNI-Golay-[24,8,8] 0.333b GPU FastScan (n_blk24 <= 64, <= 32 KiB SMEM!)
//    Layout: db_u32_soa has (n_blk24 / 4) * N uint32 words (4 x 8-bit codes per uint32).
// ============================================================================
extern "C" __global__ void k_cone_g8_033b_scan(
    const uint32_t* __restrict__ db_u32_soa,
    const uint16_t* __restrict__ q_g8_lut_h16, // n_blk24 * 256 f16 (<= 32 KiB)
    const float* __restrict__ scales,
    const float* __restrict__ c_est_raw,
    float* __restrict__ out_scores,
    uint32_t N,
    uint32_t n_words32, // n_blk24_pad4 / 4
    float neg_alpha)
{
    __shared__ uint16_t slut[64 * 256]; // 32 KiB
    uint32_t n_halfs = n_words32 * 4u * 256u;
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(q_g8_lut_h16);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(slut);
    for (uint32_t i = threadIdx.x; i < (n_halfs >> 1); i += blockDim.x) dst32[i] = src32[i];
    __syncthreads();

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < N; tid += stride) {
        float acc = 0.0f;
        for (uint32_t w = 0; w < n_words32; ++w) {
            uint32_t v = db_u32_soa[(size_t)w * N + tid];
            uint32_t b = w * 1024u;
            acc += f16_to_f32(slut[b +   0u + ( v        & 0xFFu)]);
            acc += f16_to_f32(slut[b + 256u + ((v >>  8) & 0xFFu)]);
            acc += f16_to_f32(slut[b + 512u + ((v >> 16) & 0xFFu)]);
            acc += f16_to_f32(slut[b + 768u + ((v >> 24) & 0xFFu)]);
        }
        out_scores[tid] = scales[tid] * acc + neg_alpha * c_est_raw[tid];
    }
}

// ============================================================================
// 4. Cone-GFNI-Golay-G24 0.500b GPU FastScan (n_groups8 = n_blk24_pad8 / 8 <= 8)
//    3 uint32 SoA words = 8 x 12-bit Golay indices = 192D per group.
//    SMEM: 8 KiB spar[4096] + 12 KiB f16 q_nib_lut = 20 KiB total!
// ============================================================================
extern "C" __global__ void k_cone_g24_050b_scan(
    const uint32_t* __restrict__ db_u32_soa, // (3 * n_groups8) * N uint32
    const uint16_t* __restrict__ g24_par_4096,
    const uint16_t* __restrict__ q_nib_lut_h16, // (6 * 8 * n_groups8) * 16 f16
    const float* __restrict__ scales,
    const float* __restrict__ c_est_raw,
    float* __restrict__ out_scores,
    uint32_t N,
    uint32_t n_groups8,
    float neg_alpha)
{
    __shared__ uint16_t spar[4096];
    __shared__ uint16_t slut[384 * 16];
    for (uint32_t i = threadIdx.x; i < 4096u; i += blockDim.x) spar[i] = g24_par_4096[i];
    uint32_t lut_len = n_groups8 * 8u * 96u;
    for (uint32_t i = threadIdx.x; i < lut_len; i += blockDim.x) slut[i] = q_nib_lut_h16[i];
    __syncthreads();

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < N; tid += stride) {
        float acc = 0.0f;
        for (uint32_t g = 0; g < n_groups8; ++g) {
            uint32_t w0 = db_u32_soa[(size_t)(3u * g + 0u) * N + tid];
            uint32_t w1 = db_u32_soa[(size_t)(3u * g + 1u) * N + tid];
            uint32_t w2 = db_u32_soa[(size_t)(3u * g + 2u) * N + tid];
            uint32_t ms[8] = {
                w0 & 0xFFFu,
                (w0 >> 12) & 0xFFFu,
                ((w0 >> 24) | ((w1 & 0xFu) << 8)) & 0xFFFu,
                (w1 >> 4) & 0xFFFu,
                (w1 >> 16) & 0xFFFu,
                ((w1 >> 28) | ((w2 & 0xFFu) << 4)) & 0xFFFu,
                (w2 >> 8) & 0xFFFu,
                (w2 >> 20) & 0xFFFu
            };
            #pragma unroll
            for (uint32_t k = 0; k < 8u; ++k) {
                uint32_t m = ms[k];
                uint32_t p = spar[m];
                uint32_t b = (g * 8u + k) * 96u;
                acc += f16_to_f32(slut[b +  0u + ( m       & 0xFu)])
                     + f16_to_f32(slut[b + 16u + ((m >> 4) & 0xFu)])
                     + f16_to_f32(slut[b + 32u + ((m >> 8) & 0xFu)])
                     + f16_to_f32(slut[b + 48u + ( p       & 0xFu)])
                     + f16_to_f32(slut[b + 64u + ((p >> 4) & 0xFu)])
                     + f16_to_f32(slut[b + 80u + ((p >> 8) & 0xFu)]);
            }
        }
        out_scores[tid] = scales[tid] * acc + neg_alpha * c_est_raw[tid];
    }
}

// ============================================================================
// 5. Cone-GFNI-Leech-Shape3 0.750b GPU FastScan (n_groups8 <= 8, 28 KiB SMEM!)
//    Golay slab: (3 * n_groups8) * N uint32; Spike slab: (3 * (n_groups8/2)) or packed 6b.
//    Pack 8 spikes of 6 bits = 48 bits -> 16 spikes in 3 uint32 words!
//    For generality on any n_groups8 (1..8), pack 4 spikes (24 bits) into 1 uint32?
//    Even tighter (zero waste!): 16 spikes (96 bits) = 3 uint32 -> OR 8 spikes (48 bits) = 2 uint32
//    (or exact 3 uint16 / 24-bit? Use 2 uint32 per 8 blocks = 64 bits holding 8x6b = 48b, or
//    exact 3 uint32 per 16 blocks = 96 bits for even n_groups8! Use byte-exact SoA uint16[3]!).
//    Cleanest coalesced zero-waste: pack 4 spikes (24 bits) + next 1.33? Actually packing 8 spikes
//    into (uint32 lo_5spk, uint16 hi_3spk) is 6 bytes/8 blocks = 0.75 B/blk exact!
// ============================================================================
extern "C" __global__ void k_cone_leech_075b_scan(
    const uint32_t* __restrict__ db_g24_soa,    // (3 * n_groups8) * N uint32
    const uint32_t* __restrict__ db_spk_u32_soa,// (3 * n_groups16) * N uint32 (16 x 6b = 96b = 3 u32)
    const uint16_t* __restrict__ g24_par_4096,
    const uint16_t* __restrict__ q_nib_lut_h16, // (6 * 8 * n_groups8) * 16 f16 (<= 12 KiB)
    const uint16_t* __restrict__ q_spk_lut_h16, // (8 * n_groups8) * 64 f16 (<= 8 KiB)
    const float* __restrict__ scales,
    const float* __restrict__ c_est_raw,
    float* __restrict__ out_scores,
    uint32_t N,
    uint32_t n_groups8,
    float neg_alpha)
{
    __shared__ uint16_t spar[4096];
    __shared__ uint16_t slut[384 * 16];
    __shared__ uint16_t sspk[64 * 64];
    for (uint32_t i = threadIdx.x; i < 4096u; i += blockDim.x) spar[i] = g24_par_4096[i];
    uint32_t lut_len = n_groups8 * 8u * 96u;
    for (uint32_t i = threadIdx.x; i < lut_len; i += blockDim.x) slut[i] = q_nib_lut_h16[i];
    uint32_t spk_len = n_groups8 * 8u * 64u;
    for (uint32_t i = threadIdx.x; i < spk_len; i += blockDim.x) sspk[i] = q_spk_lut_h16[i];
    __syncthreads();

    uint32_t n_groups16 = (n_groups8 + 1u) >> 1;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < N; tid += stride) {
        float acc = 0.0f;
        for (uint32_t g = 0; g < n_groups8; ++g) {
            uint32_t w0 = db_g24_soa[(size_t)(3u * g + 0u) * N + tid];
            uint32_t w1 = db_g24_soa[(size_t)(3u * g + 1u) * N + tid];
            uint32_t w2 = db_g24_soa[(size_t)(3u * g + 2u) * N + tid];
            uint32_t ms[8] = {
                w0 & 0xFFFu, (w0 >> 12) & 0xFFFu,
                ((w0 >> 24) | ((w1 & 0xFu) << 8)) & 0xFFFu,
                (w1 >> 4) & 0xFFFu, (w1 >> 16) & 0xFFFu,
                ((w1 >> 28) | ((w2 & 0xFFu) << 4)) & 0xFFFu,
                (w2 >> 8) & 0xFFFu, (w2 >> 20) & 0xFFFu
            };
            #pragma unroll
            for (uint32_t k = 0; k < 8u; ++k) {
                uint32_t m = ms[k], p = spar[m];
                uint32_t b = (g * 8u + k) * 96u;
                acc += f16_to_f32(slut[b +  0u + ( m       & 0xFu)])
                     + f16_to_f32(slut[b + 16u + ((m >> 4) & 0xFu)])
                     + f16_to_f32(slut[b + 32u + ((m >> 8) & 0xFu)])
                     + f16_to_f32(slut[b + 48u + ( p       & 0xFu)])
                     + f16_to_f32(slut[b + 64u + ((p >> 4) & 0xFu)])
                     + f16_to_f32(slut[b + 80u + ((p >> 8) & 0xFu)]);
            }
        }
        // Unpack 16 x 6-bit spikes from every 3 uint32 SoA words
        for (uint32_t q = 0; q < n_groups16; ++q) {
            uint32_t s0 = db_spk_u32_soa[(size_t)(3u * q + 0u) * N + tid];
            uint32_t s1 = db_spk_u32_soa[(size_t)(3u * q + 1u) * N + tid];
            uint32_t s2 = db_spk_u32_soa[(size_t)(3u * q + 2u) * N + tid];
            uint32_t ks[16] = {
                 s0        & 0x3Fu, (s0 >>  6) & 0x3Fu, (s0 >> 12) & 0x3Fu,
                (s0 >> 18) & 0x3Fu, (s0 >> 24) & 0x3Fu,
                ((s0 >> 30) | ((s1 & 0xFu) << 2)) & 0x3Fu,
                (s1 >>  4) & 0x3Fu, (s1 >> 10) & 0x3Fu, (s1 >> 16) & 0x3Fu,
                (s1 >> 22) & 0x3Fu,
                ((s1 >> 28) | ((s2 & 0x3u) << 4)) & 0x3Fu,
                (s2 >>  2) & 0x3Fu, (s2 >>  8) & 0x3Fu, (s2 >> 14) & 0x3Fu,
                (s2 >> 20) & 0x3Fu, (s2 >> 26) & 0x3Fu
            };
            uint32_t b0 = q * 16u;
            uint32_t lim = (b0 + 16u <= n_groups8 * 8u) ? 16u : (n_groups8 * 8u - b0);
            for (uint32_t j = 0; j < lim; ++j) {
                acc += f16_to_f32(sspk[(b0 + j) * 64u + ks[j]]);
            }
        }
        out_scores[tid] = scales[tid] * acc + neg_alpha * c_est_raw[tid];
    }
}

// ============================================================================
// 6. Cone-GFNI-2xGolay 1.000b GPU FastScan (Shares ONE 20 KiB SMEM Table!)
// ============================================================================
extern "C" __global__ void k_cone_2xgolay_100b_scan(
    const uint32_t* __restrict__ db_m1_soa,
    const uint32_t* __restrict__ db_m2_soa,
    const uint16_t* __restrict__ g24_par_4096,
    const uint16_t* __restrict__ q_nib_lut_h16,
    const float* __restrict__ scales,
    const float* __restrict__ c_est_raw,
    float* __restrict__ out_scores,
    uint32_t N,
    uint32_t n_groups8,
    float neg_alpha)
{
    __shared__ uint16_t spar[4096];
    __shared__ uint16_t slut[384 * 16];
    for (uint32_t i = threadIdx.x; i < 4096u; i += blockDim.x) spar[i] = g24_par_4096[i];
    uint32_t lut_len = n_groups8 * 8u * 96u;
    for (uint32_t i = threadIdx.x; i < lut_len; i += blockDim.x) slut[i] = q_nib_lut_h16[i];
    __syncthreads();

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < N; tid += stride) {
        float a1 = 0.0f, a2 = 0.0f;
        for (uint32_t g = 0; g < n_groups8; ++g) {
            uint32_t u0 = db_m1_soa[(size_t)(3u * g + 0u) * N + tid];
            uint32_t u1 = db_m1_soa[(size_t)(3u * g + 1u) * N + tid];
            uint32_t u2 = db_m1_soa[(size_t)(3u * g + 2u) * N + tid];
            uint32_t v0 = db_m2_soa[(size_t)(3u * g + 0u) * N + tid];
            uint32_t v1 = db_m2_soa[(size_t)(3u * g + 1u) * N + tid];
            uint32_t v2 = db_m2_soa[(size_t)(3u * g + 2u) * N + tid];
            uint32_t m1s[8] = {
                u0 & 0xFFFu, (u0 >> 12) & 0xFFFu, ((u0 >> 24) | ((u1 & 0xFu) << 8)) & 0xFFFu,
                (u1 >> 4) & 0xFFFu, (u1 >> 16) & 0xFFFu, ((u1 >> 28) | ((u2 & 0xFFu) << 4)) & 0xFFFu,
                (u2 >> 8) & 0xFFFu, (u2 >> 20) & 0xFFFu
            };
            uint32_t m2s[8] = {
                v0 & 0xFFFu, (v0 >> 12) & 0xFFFu, ((v0 >> 24) | ((v1 & 0xFu) << 8)) & 0xFFFu,
                (v1 >> 4) & 0xFFFu, (v1 >> 16) & 0xFFFu, ((v1 >> 28) | ((v2 & 0xFFu) << 4)) & 0xFFFu,
                (v2 >> 8) & 0xFFFu, (v2 >> 20) & 0xFFFu
            };
            #pragma unroll
            for (uint32_t k = 0; k < 8u; ++k) {
                uint32_t m1 = m1s[k], p1 = spar[m1];
                uint32_t m2 = m2s[k], p2 = spar[m2];
                uint32_t b = (g * 8u + k) * 96u;
                a1 += f16_to_f32(slut[b +  0u + ( m1       & 0xFu)])
                    + f16_to_f32(slut[b + 16u + ((m1 >> 4) & 0xFu)])
                    + f16_to_f32(slut[b + 32u + ((m1 >> 8) & 0xFu)])
                    + f16_to_f32(slut[b + 48u + ( p1       & 0xFu)])
                    + f16_to_f32(slut[b + 64u + ((p1 >> 4) & 0xFu)])
                    + f16_to_f32(slut[b + 80u + ((p1 >> 8) & 0xFu)]);
                a2 += f16_to_f32(slut[b +  0u + ( m2       & 0xFu)])
                    + f16_to_f32(slut[b + 16u + ((m2 >> 4) & 0xFu)])
                    + f16_to_f32(slut[b + 32u + ((m2 >> 8) & 0xFu)])
                    + f16_to_f32(slut[b + 48u + ( p2       & 0xFu)])
                    + f16_to_f32(slut[b + 64u + ((p2 >> 4) & 0xFu)])
                    + f16_to_f32(slut[b + 80u + ((p2 >> 8) & 0xFu)]);
            }
        }
        out_scores[tid] = scales[tid] * (3.0f * a1 + 2.0f * a2) + neg_alpha * c_est_raw[tid];
    }
}

// ============================================================================
// 7. GPU Progressive Split-Slab 2xGolay: Stage-1 (0.50b) Compact + Stage-2 Refine
// ============================================================================
extern "C" __global__ void k_cone_progressive_stage1_compact(
    const uint32_t* __restrict__ db_m1_soa,
    const uint16_t* __restrict__ g24_par_4096,
    const uint16_t* __restrict__ q_nib_lut_h16,
    const float* __restrict__ s1_scales,
    const float* __restrict__ net_bias1,
    const float* __restrict__ res_tan1_pad,
    uint32_t* __restrict__ out_surv_ids,
    float* __restrict__ out_surv_a1,
    uint32_t* __restrict__ out_surv_count,
    uint32_t N,
    uint32_t n_groups8,
    float alpha,
    float q_eff_udel,
    float ip_thresh,
    uint32_t max_surv)
{
    __shared__ uint16_t spar[4096];
    __shared__ uint16_t slut[384 * 16];
    for (uint32_t i = threadIdx.x; i < 4096u; i += blockDim.x) spar[i] = g24_par_4096[i];
    uint32_t lut_len = n_groups8 * 8u * 96u;
    for (uint32_t i = threadIdx.x; i < lut_len; i += blockDim.x) slut[i] = q_nib_lut_h16[i];
    __syncthreads();

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < N; tid += stride) {
        float a1 = 0.0f;
        for (uint32_t g = 0; g < n_groups8; ++g) {
            uint32_t u0 = db_m1_soa[(size_t)(3u * g + 0u) * N + tid];
            uint32_t u1 = db_m1_soa[(size_t)(3u * g + 1u) * N + tid];
            uint32_t u2 = db_m1_soa[(size_t)(3u * g + 2u) * N + tid];
            uint32_t m1s[8] = {
                u0 & 0xFFFu, (u0 >> 12) & 0xFFFu, ((u0 >> 24) | ((u1 & 0xFu) << 8)) & 0xFFFu,
                (u1 >> 4) & 0xFFFu, (u1 >> 16) & 0xFFFu, ((u1 >> 28) | ((u2 & 0xFFu) << 4)) & 0xFFFu,
                (u2 >> 8) & 0xFFFu, (u2 >> 20) & 0xFFFu
            };
            #pragma unroll
            for (uint32_t k = 0; k < 8u; ++k) {
                uint32_t m1 = m1s[k], p1 = spar[m1];
                uint32_t b = (g * 8u + k) * 96u;
                a1 += f16_to_f32(slut[b +  0u + ( m1       & 0xFu)])
                    + f16_to_f32(slut[b + 16u + ((m1 >> 4) & 0xFu)])
                    + f16_to_f32(slut[b + 32u + ((m1 >> 8) & 0xFu)])
                    + f16_to_f32(slut[b + 48u + ( p1       & 0xFu)])
                    + f16_to_f32(slut[b + 64u + ((p1 >> 4) & 0xFu)])
                    + f16_to_f32(slut[b + 80u + ((p1 >> 8) & 0xFu)]);
            }
        }
        float ub = s1_scales[tid] * a1 + alpha * net_bias1[tid] + res_tan1_pad[tid] * q_eff_udel;
        if (ub > ip_thresh) {
            uint32_t slot = atomicAdd(out_surv_count, 1u);
            if (slot < max_surv) {
                out_surv_ids[slot] = tid;
                out_surv_a1[slot] = a1;
            }
        }
    }
}

extern "C" __global__ void k_cone_progressive_stage2_refine(
    const uint32_t* __restrict__ db_m2_soa,
    const uint16_t* __restrict__ g24_par_4096,
    const uint16_t* __restrict__ q_nib_lut_h16,
    const float* __restrict__ s12_scales,
    const float* __restrict__ c12_est_raw,
    const uint32_t* __restrict__ surv_ids,
    const float* __restrict__ surv_a1,
    float* __restrict__ out_surv_scores,
    uint32_t N,
    uint32_t n_surv,
    uint32_t n_groups8,
    float neg_alpha)
{
    __shared__ uint16_t spar[4096];
    __shared__ uint16_t slut[384 * 16];
    for (uint32_t i = threadIdx.x; i < 4096u; i += blockDim.x) spar[i] = g24_par_4096[i];
    uint32_t lut_len = n_groups8 * 8u * 96u;
    for (uint32_t i = threadIdx.x; i < lut_len; i += blockDim.x) slut[i] = q_nib_lut_h16[i];
    __syncthreads();

    uint32_t sid = blockIdx.x * blockDim.x + threadIdx.x;
    if (sid >= n_surv) return;
    uint32_t tid = surv_ids[sid];
    float a1 = surv_a1[sid];
    float a2 = 0.0f;
    for (uint32_t g = 0; g < n_groups8; ++g) {
        uint32_t v0 = db_m2_soa[(size_t)(3u * g + 0u) * N + tid];
        uint32_t v1 = db_m2_soa[(size_t)(3u * g + 1u) * N + tid];
        uint32_t v2 = db_m2_soa[(size_t)(3u * g + 2u) * N + tid];
        uint32_t m2s[8] = {
            v0 & 0xFFFu, (v0 >> 12) & 0xFFFu, ((v0 >> 24) | ((v1 & 0xFu) << 8)) & 0xFFFu,
            (v1 >> 4) & 0xFFFu, (v1 >> 16) & 0xFFFu, ((v1 >> 28) | ((v2 & 0xFFu) << 4)) & 0xFFFu,
            (v2 >> 8) & 0xFFFu, (v2 >> 20) & 0xFFFu
        };
        #pragma unroll
        for (uint32_t k = 0; k < 8u; ++k) {
            uint32_t m2 = m2s[k], p2 = spar[m2];
            uint32_t b = (g * 8u + k) * 96u;
            a2 += f16_to_f32(slut[b +  0u + ( m2       & 0xFu)])
                + f16_to_f32(slut[b + 16u + ((m2 >> 4) & 0xFu)])
                + f16_to_f32(slut[b + 32u + ((m2 >> 8) & 0xFu)])
                + f16_to_f32(slut[b + 48u + ( p2       & 0xFu)])
                + f16_to_f32(slut[b + 64u + ((p2 >> 4) & 0xFu)])
                + f16_to_f32(slut[b + 80u + ((p2 >> 8) & 0xFu)]);
        }
    }
    out_surv_scores[sid] = s12_scales[tid] * (3.0f * a1 + 2.0f * a2) + neg_alpha * c12_est_raw[tid];
}

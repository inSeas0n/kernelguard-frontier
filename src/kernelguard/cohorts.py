# SPDX-License-Identifier: MIT
"""Sealed 3-Cohort KernelGuard Audit Suite (Cohort A: >=14 real sm_89 kernels,
Cohort B: 6 canonical sm_80/89/90/100 async templates, Cohort C: >=12 adversarial bug classes)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TEMPLATES_DIR = REPO_ROOT / "bench" / "templates"
COHORT_A_DIR = REPO_ROOT / "bench" / "cohort_a_snapshots"


@dataclass(frozen=True)
class KernelAuditTarget:
    """Single audited kernel entry across Cohort A, B, or C."""

    cohort: str  # "A", "B", "C", or "FAIL_CLOSED"
    target_id: str
    repo_label: str
    file_path: Path
    kernel_name: str
    expected_verdict: str  # "SAFE", "UNSAFE", "UNSUPPORTED_FAIL_CLOSED"
    category: str
    description: str


# =============================================================================
# Cohort A: 22 Real Read-Only sm_89 Kernels Across 4 Sibling Repos (Strictly Read-Only!)
# =============================================================================
COHORT_A_TARGETS: tuple[KernelAuditTarget, ...] = (
    # SphereLUT/cuda/spherelut_sm89_kernels.cu (9 kernels)
    KernelAuditTarget(
        cohort="A",
        target_id="A01_int4_dequant_gemv_sm89",
        repo_label="SphereLUT",
        file_path=COHORT_A_DIR / "SphereLUT" / "spherelut_sm89_kernels.cu",
        kernel_name="int4_dequant_gemv_sm89",
        expected_verdict="SAFE",
        category="smem_double_barrier_loop",
        description="Group-128 INT4 dequant GEMV with 4 KiB SMEM x-tile and RAW+WAR loop barriers",
    ),
    KernelAuditTarget(
        cohort="A",
        target_id="A02_spherelut_2b_warpshfl_wide_sm89",
        repo_label="SphereLUT",
        file_path=COHORT_A_DIR / "SphereLUT" / "spherelut_sm89_kernels.cu",
        kernel_name="spherelut_2b_warpshfl_wide_sm89",
        expected_verdict="SAFE",
        category="warp_shfl_smem_epilogue_splitk",
        description="2-bit SphereLUT wide-M GEMV with register __shfl_sync LUT, SMEM epilogue, and split_k atomicAdd",
    ),
    KernelAuditTarget(
        cohort="A",
        target_id="A03_spherelut_2b_warpshfl_narrowk32_sm89",
        repo_label="SphereLUT",
        file_path=COHORT_A_DIR / "SphereLUT" / "spherelut_sm89_kernels.cu",
        kernel_name="spherelut_2b_warpshfl_narrowk32_sm89",
        expected_verdict="SAFE",
        category="warp_shfl_smem_epilogue",
        description="Narrow-M 16-warp K-split SphereLUT GEMV with 2 KiB SMEM warp reduction",
    ),
    KernelAuditTarget(
        cohort="A",
        target_id="A04_spherelut_2b_warpshfl_narrowk16_sm89",
        repo_label="SphereLUT",
        file_path=COHORT_A_DIR / "SphereLUT" / "spherelut_sm89_kernels.cu",
        kernel_name="spherelut_2b_warpshfl_narrowk16_sm89",
        expected_verdict="SAFE",
        category="halfwarp_shfl_smem_epilogue",
        description="Ultra-narrow 16-row half-warp shuffle SphereLUT GEMV with 32x16 SMEM reduction",
    ),
    KernelAuditTarget(
        cohort="A",
        target_id="A05_spherelut_2b_warpshfl_batch4_sm89",
        repo_label="SphereLUT",
        file_path=COHORT_A_DIR / "SphereLUT" / "spherelut_sm89_kernels.cu",
        kernel_name="spherelut_2b_warpshfl_batch4_sm89",
        expected_verdict="SAFE",
        category="batch4_warp_shfl_3d_smem",
        description="Speculative decode batch-4 SphereLUT GEMV with 4x8x32 SMEM epilogue",
    ),
    KernelAuditTarget(
        cohort="A",
        target_id="A06_nr16_kstage_smem128_i8_sm89",
        repo_label="SphereLUT",
        file_path=COHORT_A_DIR / "SphereLUT" / "spherelut_sm89_kernels.cu",
        kernel_name="nr16_kstage_smem128_i8_sm89",
        expected_verdict="SAFE",
        category="smem_double_barrier_loop_splitk",
        description="NR16 k-stage bank-conflict-free int8[128] SMEM LUT loop + epilogue barrier",
    ),
    KernelAuditTarget(
        cohort="A",
        target_id="A07_fused_silu_fwht_k4lut_pass1_sm89",
        repo_label="SphereLUT",
        file_path=COHORT_A_DIR / "SphereLUT" / "spherelut_sm89_kernels.cu",
        kernel_name="fused_silu_fwht_k4lut_pass1_sm89",
        expected_verdict="SAFE",
        category="fwht128_double_barrier_butterfly",
        description="Fused SiLU + 7-stage 128-pt SMEM FWHT double-barrier butterfly + K(4) LUT + atomicMax",
    ),
    KernelAuditTarget(
        cohort="A",
        target_id="A08_mips_05b_lmhead_stage1_sm89",
        repo_label="SphereLUT",
        file_path=COHORT_A_DIR / "SphereLUT" / "spherelut_sm89_kernels.cu",
        kernel_name="mips_05b_lmhead_stage1_sm89",
        expected_verdict="SAFE",
        category="dynamic_smem_atomic_argmax",
        description="0.5-bpd LM-head stage-1 pruner with extern __shared__ LUT, atomicAdd, and CTA argmax",
    ),
    KernelAuditTarget(
        cohort="A",
        target_id="A09_fp16_flashdecode_attn_split_sm89",
        repo_label="SphereLUT",
        file_path=COHORT_A_DIR / "SphereLUT" / "spherelut_sm89_kernels.cu",
        kernel_name="fp16_flashdecode_attn_split_sm89",
        expected_verdict="SAFE",
        category="flashdecode_warp_merge",
        description="Split-S FP16 FlashDecoding attention with __shfl_xor_sync and 4-warp SMEM merge",
    ),
    # SphereLUT/runtime/spherelut_sm89_decode.cu (3 kernels)
    KernelAuditTarget(
        cohort="A",
        target_id="A10_rmsnorm_f32_kernel",
        repo_label="SphereLUT",
        file_path=COHORT_A_DIR / "SphereLUT" / "spherelut_sm89_decode.cu",
        kernel_name="rmsnorm_f32_kernel",
        expected_verdict="SAFE",
        category="warp_cta_two_barrier_reduction",
        description="FP32 RMSNorm with 2-stage warp-shuffle + SMEM CTA reduction",
    ),
    KernelAuditTarget(
        cohort="A",
        target_id="A11_build_lut_generic_f32_kernel",
        repo_label="SphereLUT",
        file_path=COHORT_A_DIR / "SphereLUT" / "spherelut_sm89_decode.cu",
        kernel_name="build_lut_generic_f32_kernel",
        expected_verdict="SAFE",
        category="smem_precondition_discovered",
        description="FP32 generic LUT builder (discovers explicit WF1 launch precondition blockDim.x <= 128)",
    ),
    KernelAuditTarget(
        cohort="A",
        target_id="A12_gemv_ms8d_g128_kernel",
        repo_label="SphereLUT",
        file_path=COHORT_A_DIR / "SphereLUT" / "spherelut_sm89_decode.cu",
        kernel_name="gemv_ms8d_g128_kernel",
        expected_verdict="SAFE",
        category="smem_double_barrier_splitk_slab",
        description="Group-128 SphereLUT GEMV with 8 KiB SMEM LUT double-barrier loop and deterministic split_k",
    ),
    # Cone-RaBitQ/cuda/cone_golay_sm89.cu (5 kernels)
    KernelAuditTarget(
        cohort="A",
        target_id="A13_k_lop3_g24_parity_32x",
        repo_label="Cone-RaBitQ",
        file_path=COHORT_A_DIR / "Cone-RaBitQ" / "cone_golay_sm89.cu",
        kernel_name="k_lop3_g24_parity_32x",
        expected_verdict="SAFE",
        category="inline_ptx_lop3_disjoint",
        description="21-op inline PTX lop3.b32 bit-sliced Golay G24 parity SLP",
    ),
    KernelAuditTarget(
        cohort="A",
        target_id="A14_k_cone_g24_050b_scan",
        repo_label="Cone-RaBitQ",
        file_path=COHORT_A_DIR / "Cone-RaBitQ" / "cone_golay_sm89.cu",
        kernel_name="k_cone_g24_050b_scan",
        expected_verdict="SAFE",
        category="dual_smem_table_barrier",
        description="0.50-bpd Golay G24 FastScan with 20 KiB dual SMEM tables (spar + slut)",
    ),
    KernelAuditTarget(
        cohort="A",
        target_id="A15_k_cone_leech_075b_scan",
        repo_label="Cone-RaBitQ",
        file_path=COHORT_A_DIR / "Cone-RaBitQ" / "cone_golay_sm89.cu",
        kernel_name="k_cone_leech_075b_scan",
        expected_verdict="SAFE",
        category="triple_smem_table_barrier",
        description="0.75-bpd Leech-Shape3 FastScan with 28 KiB triple SMEM tables (spar + slut + sspk)",
    ),
    KernelAuditTarget(
        cohort="A",
        target_id="A16_k_cone_2xgolay_100b_scan",
        repo_label="Cone-RaBitQ",
        file_path=COHORT_A_DIR / "Cone-RaBitQ" / "cone_golay_sm89.cu",
        kernel_name="k_cone_2xgolay_100b_scan",
        expected_verdict="SAFE",
        category="dual_smem_table_barrier",
        description="1.00-bpd 2xGolay FastScan sharing 20 KiB SMEM table",
    ),
    KernelAuditTarget(
        cohort="A",
        target_id="A17_k_cone_progressive_stage1_compact",
        repo_label="Cone-RaBitQ",
        file_path=COHORT_A_DIR / "Cone-RaBitQ" / "cone_golay_sm89.cu",
        kernel_name="k_cone_progressive_stage1_compact",
        expected_verdict="SAFE",
        category="smem_table_atomic_compact",
        description="Progressive Stage-1 Golay scan with atomicAdd survivor compaction",
    ),
    # relu-cone-packing/cuda/relu_cone_sm89.cu (3 kernels — includes genuine discovered WAR race!)
    KernelAuditTarget(
        cohort="A",
        target_id="A18_fused_jumprelu_encode_sm89",
        repo_label="relu-cone-packing",
        file_path=COHORT_A_DIR / "relu-cone-packing" / "relu_cone_sm89.cu",
        kernel_name="fused_jumprelu_encode_sm89",
        expected_verdict="SAFE",
        category="disjoint_global_encode",
        description="Fused JumpReLU sparse encoder with disjoint per-thread output indexing",
    ),
    KernelAuditTarget(
        cohort="A",
        target_id="A19_fused_batchtopk_encode_sm89",
        repo_label="relu-cone-packing",
        file_path=COHORT_A_DIR / "relu-cone-packing" / "relu_cone_sm89.cu",
        kernel_name="fused_batchtopk_encode_sm89",
        expected_verdict="SAFE",
        category="disjoint_global_encode",
        description="Fused BatchTopK thresholded sparse encoder",
    ),
    KernelAuditTarget(
        cohort="A",
        target_id="A20_asym_cone_grad_tile_sm89",
        repo_label="relu-cone-packing",
        file_path=COHORT_A_DIR / "relu-cone-packing" / "relu_cone_sm89.cu",
        kernel_name="asym_cone_grad_tile_sm89",
        expected_verdict="UNSAFE",
        category="real_world_discovery_war_race",
        description=(
            "REAL-WORLD DISCOVERY: 4-region extern __shared__ slices are Z3-proved disjoint (0 WF2 bugs), "
            "but s_warp_red[0] has a genuine WAR race between line 83 (all warps read row_max) and line 103 "
            "(warp 0 overwrites s_warp_red[0] with local_z without an intervening __syncthreads())"
        ),
    ),
    # ez-lattice/cuda/ez_lattice_sm89.cu (3 kernels)
    KernelAuditTarget(
        cohort="A",
        target_id="A21_k_ez_score_byte_lut16",
        repo_label="ez-lattice",
        file_path=COHORT_A_DIR / "ez-lattice" / "ez_lattice_sm89.cu",
        kernel_name="k_ez_score_byte_lut16",
        expected_verdict="SAFE",
        category="dynamic_smem_lut_barrier",
        description="E8Q/NR16 byte codebook scorer with extern __shared__ int16 LUT",
    ),
    KernelAuditTarget(
        cohort="A",
        target_id="A22_k_ez_compact_survivors",
        repo_label="ez-lattice",
        file_path=COHORT_A_DIR / "ez-lattice" / "ez_lattice_sm89.cu",
        kernel_name="k_ez_compact_survivors",
        expected_verdict="SAFE",
        category="warp_ballot_shfl_atomic",
        description="Warp-cooperative Stage-1 UCB survivor compaction (__ballot_sync + atomicAdd + __shfl_sync)",
    ),
    KernelAuditTarget(
        cohort="A",
        target_id="A23_k_ez_kv_fused_attn_decode",
        repo_label="ez-lattice",
        file_path=COHORT_A_DIR / "ez-lattice" / "ez_lattice_sm89.cu",
        kernel_name="k_ez_kv_fused_attn_decode",
        expected_verdict="SAFE",
        category="multi_smem_3barrier_fused_attn",
        description="Fused compressed-domain KV-cache decode attention with 6 SMEM buffers and 3 CTA barriers",
    ),
)


# =============================================================================
# Cohort B: 6 Canonical sm_80/89/90/100 Async & Warp-Specialized Templates
# =============================================================================
COHORT_B_SOURCES: dict[str, tuple[str, str, str]] = {
    "b1_cp_async_s2_gemm.cu": (
        "cp_async_s2_gemm_sm80",
        "cp_async_s2_wait_group0",
        r"""// SPDX-License-Identifier: MIT
// Cohort B1 (sm_80/89): S=2 double-buffered cp.async GEMM tile pipeline with wait_group 0 (N = S - 2 = 0).
extern "C" __global__ void cp_async_s2_gemm_sm80(
    const float* __restrict__ A,
    float* __restrict__ out,
    int K_tiles)
{
    constexpr int S = 2;
    __shared__ float smem_tile[2][128];
    int tid = threadIdx.x;
    float acc = 0.0f;

    for (int k = 0; k < K_tiles; ++k) {
        int stage = k % S;
        unsigned int smem_addr = (unsigned int)stage;
        const float* gptr = A + k * 128 + tid;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gptr));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        acc += smem_tile[stage][tid ^ 1];
        __syncthreads();
    }
    out[blockIdx.x * blockDim.x + tid] = acc;
}
""",
    ),
    "b2_cp_async_s3_wait_group1.cu": (
        "cp_async_s3_wait_group1_sm89",
        "cp_async_s3_wait_group1",
        r"""// SPDX-License-Identifier: MIT
// Cohort B2 (sm_80/89): S=3 triple-buffered cp.async.cg pipeline with wait_group 1 (N = S - 2 = 1).
extern "C" __global__ void cp_async_s3_wait_group1_sm89(
    const float* __restrict__ A,
    float* __restrict__ out,
    int K_tiles)
{
    constexpr int S = 3;
    __shared__ float smem_pipe[3][128];
    int tid = threadIdx.x;
    float acc = 0.0f;

    for (int k = 0; k < K_tiles; ++k) {
        int stage = k % S;
        unsigned int smem_addr = (unsigned int)stage;
        const float* gptr = A + k * 128 + tid;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gptr));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        acc += smem_pipe[stage][tid ^ 1];
        __syncthreads();
    }
    out[blockIdx.x * blockDim.x + tid] = acc;
}
""",
    ),
    "b3_cp_async_s4_wait_group2.cu": (
        "cp_async_s4_wait_group2_sm89",
        "cp_async_s4_wait_group2",
        r"""// SPDX-License-Identifier: MIT
// Cohort B3 (sm_80/89): S=4 4-stage cp.async pipeline with wait_group 2 (N = S - 2 = 2) + wait_all drain.
extern "C" __global__ void cp_async_s4_wait_group2_sm89(
    const float* __restrict__ A,
    float* __restrict__ out,
    int K_tiles)
{
    constexpr int S = 4;
    __shared__ float smem_ring[4][128];
    int tid = threadIdx.x;
    float acc = 0.0f;

    for (int k = 0; k < K_tiles; ++k) {
        int stage = k % S;
        unsigned int smem_addr = (unsigned int)stage;
        const float* gptr = A + k * 128 + tid;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gptr));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        acc += smem_ring[stage][tid ^ 1];
        __syncthreads();
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    out[blockIdx.x * blockDim.x + tid] = acc;
}
""",
    ),
    "b4_mbarrier_ring_s3_ws.cu": (
        "mbarrier_ring_s3_ws_sm90",
        "mbarrier_circular_ring_s3",
        r"""// SPDX-License-Identifier: MIT
// Cohort B4 (sm_90/100): S=3 warp-specialized mbarrier circular ring buffer with exact tx balance,
// phase-parity flip, and explicit fence.proxy.async.shared::cta.
extern "C" __global__ void mbarrier_ring_s3_ws_sm90(
    const float* __restrict__ gmem_in,
    float* __restrict__ out,
    int K_tiles)
{
    constexpr int S = 3;
    constexpr int TX_BYTES = 4096;
    __shared__ float smem_ring[3][1024];
    __shared__ unsigned long long full_bar[3];
    __shared__ unsigned long long empty_bar[3];
    int tid = threadIdx.x;

    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(full_bar), "r"(1));
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(empty_bar), "r"(1));
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    int parity = 0;
    float acc = 0.0f;
    for (int k = 0; k < K_tiles; ++k) {
        int stage = k % S;
        int ready = 0;
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" :: "r"(full_bar + stage), "r"(TX_BYTES));
        asm volatile("cp.async.bulk.shared.global [%0], [%1], 4096;\n" :: "r"(smem_ring), "l"(gmem_in + k * 1024));
        asm volatile("mbarrier.try_wait.parity.shared.b64 %0, [%1], %2;\n" : "=r"(ready) : "r"(full_bar + stage), "r"(parity));
        acc += smem_ring[stage][tid ^ 1];
        asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(empty_bar + stage));
        asm volatile("mbarrier.try_wait.parity.shared.b64 %0, [%1], %2;\n" : "=r"(ready) : "r"(empty_bar + stage), "r"(parity));
        if (stage == S - 1) {
            parity ^= 1;
        }
    }
    out[blockIdx.x * blockDim.x + tid] = acc;
}
""",
    ),
    "b5_fence_proxy_async_tma_handoff.cu": (
        "fence_proxy_async_handoff_sm100",
        "fence_proxy_async_handoff",
        r"""// SPDX-License-Identifier: MIT
// Cohort B5 (sm_90/100): Generic SMEM initialization -> fence.proxy.async.shared::cta -> async bulk handoff.
extern "C" __global__ void fence_proxy_async_handoff_sm100(
    const float* __restrict__ src,
    float* __restrict__ out)
{
    constexpr int S = 2;
    constexpr int TX_BYTES = 2048;
    __shared__ float smem_stage[2][512];
    __shared__ unsigned long long full_bar[2];
    int tid = threadIdx.x;

    smem_stage[0][tid] = src[tid];
    __syncthreads();
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(full_bar), "r"(1));
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

    int parity = 0;
    int ready = 0;
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" :: "r"(full_bar), "r"(TX_BYTES));
    asm volatile("cp.async.bulk.shared.global [%0], [%1], 2048;\n" :: "r"(smem_stage), "l"(src));
    asm volatile("mbarrier.try_wait.parity.shared.b64 %0, [%1], %2;\n" : "=r"(ready) : "r"(full_bar), "r"(parity));
    parity ^= 1;
    __syncthreads();
    out[blockIdx.x * blockDim.x + tid] = smem_stage[0][tid ^ 1];
}
""",
    ),
    "b6_subwarp_shfl_xor_butterfly.cu": (
        "subwarp_shfl_xor_butterfly_sm89",
        "warp_shfl_xor_butterfly",
        r"""// SPDX-License-Identifier: MIT
// Cohort B6 (sm_80/89/90/100): Full-mask 0xFFFFFFFFu __shfl_xor_sync 5-stage reduction + 2-barrier SMEM epilogue.
extern "C" __global__ void subwarp_shfl_xor_butterfly_sm89(
    const float* __restrict__ x,
    float* __restrict__ out,
    int N)
{
    __shared__ float s_warp[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int gid = blockIdx.x * blockDim.x + tid;
    float v = (gid < N) ? x[gid] : 0.0f;

    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    if (lane == 0) s_warp[wid] = v;
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) s_warp[0] = tot;
    }
    __syncthreads();
    if (tid == 0) out[blockIdx.x] = s_warp[0];
}
""",
    ),
}


# =============================================================================
# Cohort C: 13 Adversarial Bug Classes (Must Achieve 100% Catch Rate, 0 FN!)
# Plus 1 Fail-Closed Unsupported Probe (Wall H3)
# =============================================================================
COHORT_C_SOURCES: dict[str, tuple[str, str, str, str]] = {
    "c01_missing_raw_syncthreads.cu": (
        "bug_missing_raw_syncthreads",
        "UNSAFE",
        "missing_raw_barrier",
        r"""// SPDX-License-Identifier: MIT
// Cohort C01: Missing RAW __syncthreads() between SMEM tile load and cross-thread consumption.
extern "C" __global__ void bug_missing_raw_syncthreads(
    const float* __restrict__ x,
    float* __restrict__ y,
    int K)
{
    __shared__ float s_x[256];
    int tid = threadIdx.x;
    int lane = tid & 31;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 256) {
        s_x[tid] = x[k0 + tid];
        // BUG: missing RAW __syncthreads() here!
        acc += s_x[(lane * 8) & 255];
        __syncthreads();
    }
    y[blockIdx.x * blockDim.x + tid] = acc;
}
""",
    ),
    "c02_missing_loop_carry_war_syncthreads.cu": (
        "bug_missing_loop_carry_war",
        "UNSAFE",
        "missing_loop_carry_war_barrier",
        r"""// SPDX-License-Identifier: MIT
// Cohort C02: Missing loop-carried WAR __syncthreads() at end of SMEM tile loop.
extern "C" __global__ void bug_missing_loop_carry_war(
    const float* __restrict__ x,
    float* __restrict__ y,
    int K)
{
    __shared__ float s_x[256];
    int tid = threadIdx.x;
    int lane = tid & 31;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 256) {
        s_x[tid] = x[k0 + tid];
        __syncthreads();
        acc += s_x[(lane * 8) & 255];
        // BUG: missing loop-carried WAR __syncthreads() before next iter overwrites s_x[tid]!
    }
    y[blockIdx.x * blockDim.x + tid] = acc;
}
""",
    ),
    "c03_warp_divergent_early_return_deadlock.cu": (
        "bug_warp_divergent_deadlock",
        "UNSAFE",
        "wf1_warp_divergent_deadlock",
        r"""// SPDX-License-Identifier: MIT
// Cohort C03: WF1 warp-divergent early return (`bid * 8 + warp_id >= M`) before __syncthreads().
extern "C" __global__ void bug_warp_divergent_deadlock(
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int K)
{
    int warp_id = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= M) return; // BUG: warp-divergent early return before CTA-wide __syncthreads()!
    __shared__ float s_x[256];
    int tid = threadIdx.x;
    s_x[tid] = x[tid];
    __syncthreads();
    y[row] = s_x[tid ^ 1];
}
""",
    ),
    "c04_cp_async_wait_group_off_by_one.cu": (
        "bug_cp_async_wait_group_off_by_one",
        "UNSAFE",
        "wf3_cp_async_wait_group_off_by_one",
        r"""// SPDX-License-Identifier: MIT
// Cohort C04: PTX ISA 9.7.10.28 off-by-one cp.async.wait_group (S - 1) = 2 in S=3 pipeline!
extern "C" __global__ void bug_cp_async_wait_group_off_by_one(
    const float* __restrict__ A,
    float* __restrict__ out,
    int K_tiles)
{
    constexpr int S = 3;
    __shared__ float smem_pipe[3][128];
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int k = 0; k < K_tiles; ++k) {
        int stage = k % S;
        unsigned int smem_addr = (unsigned int)stage;
        const float* gptr = A + k * 128 + tid;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gptr));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_group 2;\n" ::: "memory"); // BUG: N = S - 1 = 2 leaves oldest stage in-flight!
        __syncthreads();
        acc += smem_pipe[stage][tid ^ 1];
        __syncthreads();
    }
    out[blockIdx.x * blockDim.x + tid] = acc;
}
""",
    ),
    "c05_missing_cp_async_commit_group.cu": (
        "bug_missing_cp_async_commit",
        "UNSAFE",
        "wf3_cp_async_missing_commit",
        r"""// SPDX-License-Identifier: MIT
// Cohort C05: cp.async issued inside loop without cp.async.commit_group before wait_group!
extern "C" __global__ void bug_missing_cp_async_commit(
    const float* __restrict__ A,
    float* __restrict__ out,
    int K_tiles)
{
    constexpr int S = 3;
    __shared__ float smem_pipe[3][128];
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int k = 0; k < K_tiles; ++k) {
        int stage = k % S;
        unsigned int smem_addr = (unsigned int)stage;
        const float* gptr = A + k * 128 + tid;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gptr));
        // BUG: missing cp.async.commit_group!
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        acc += smem_pipe[stage][tid ^ 1];
        __syncthreads();
    }
    out[blockIdx.x * blockDim.x + tid] = acc;
}
""",
    ),
    "c06_circular_ring_premature_reuse.cu": (
        "bug_circular_ring_premature_reuse",
        "UNSAFE",
        "wf3_circular_ring_wrap_off_by_one",
        r"""// SPDX-License-Identifier: MIT
// Cohort C06: S=3 circular ring buffer off-by-one empty_bar wrap (k + S + 1) causes premature reuse!
extern "C" __global__ void bug_circular_ring_premature_reuse(
    const float* __restrict__ gmem_in,
    float* __restrict__ out,
    int K_tiles)
{
    constexpr int S = 3;
    constexpr int TX_BYTES = 4096;
    __shared__ float smem_ring[3][1024];
    __shared__ unsigned long long full_bar[3];
    __shared__ unsigned long long empty_bar[3];
    int tid = threadIdx.x;

    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(full_bar), "r"(1));
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(empty_bar), "r"(1));
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    int parity = 0;
    float acc = 0.0f;
    for (int k = 0; k < K_tiles; ++k) {
        int stage = k % S;
        int ready = 0;
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" :: "r"(full_bar + stage), "r"(TX_BYTES));
        asm volatile("cp.async.bulk.shared.global [%0], [%1], 4096;\n" :: "r"(smem_ring), "l"(gmem_in + k * 1024));
        asm volatile("mbarrier.try_wait.parity.shared.b64 %0, [%1], %2;\n" : "=r"(ready) : "r"(full_bar + stage), "r"(parity));
        acc += smem_ring[stage][tid ^ 1];
        // BUG: off-by-one empty_bar release lag `(k + S + 1) % S`!
        asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(empty_bar + ((k + S + 1) % S)));
        asm volatile("mbarrier.try_wait.parity.shared.b64 %0, [%1], %2;\n" : "=r"(ready) : "r"(empty_bar + ((k + S + 1) % S)), "r"(parity));
        if (stage == S - 1) {
            parity ^= 1;
        }
    }
    out[blockIdx.x * blockDim.x + tid] = acc;
}
""",
    ),
    "c07_stale_mbarrier_parity_wrap.cu": (
        "bug_stale_mbarrier_parity_wrap",
        "UNSAFE",
        "wf3_stale_mbarrier_parity",
        r"""// SPDX-License-Identifier: MIT
// Cohort C07: mbarrier.try_wait.parity reuses constant stale parity `0` without flipping across wrap!
extern "C" __global__ void bug_stale_mbarrier_parity_wrap(
    const float* __restrict__ gmem_in,
    float* __restrict__ out,
    int K_tiles)
{
    constexpr int S = 3;
    constexpr int TX_BYTES = 4096;
    __shared__ float smem_ring[3][1024];
    __shared__ unsigned long long full_bar[3];
    __shared__ unsigned long long empty_bar[3];
    int tid = threadIdx.x;

    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(full_bar), "r"(1));
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(empty_bar), "r"(1));
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    float acc = 0.0f;
    for (int k = 0; k < K_tiles; ++k) {
        int stage = k % S;
        int ready = 0;
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" :: "r"(full_bar + stage), "r"(TX_BYTES));
        asm volatile("cp.async.bulk.shared.global [%0], [%1], 4096;\n" :: "r"(smem_ring), "l"(gmem_in + k * 1024));
        // BUG: constant stale parity `0` across wrap -> premature pass when occ_c=2, occ_p=0!
        asm volatile("mbarrier.try_wait.parity.shared.b64 %0, [%1], %2;\n" : "=r"(ready) : "r"(full_bar + stage), "r"(0));
        acc += smem_ring[stage][tid ^ 1];
        asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(empty_bar + stage));
        asm volatile("mbarrier.try_wait.parity.shared.b64 %0, [%1], %2;\n" : "=r"(ready) : "r"(empty_bar + stage), "r"(0));
    }
    out[blockIdx.x * blockDim.x + tid] = acc;
}
""",
    ),
    "c08_mbarrier_expect_tx_mismatch.cu": (
        "bug_mbarrier_expect_tx_mismatch",
        "UNSAFE",
        "wf4_mbarrier_expect_tx_mismatch",
        r"""// SPDX-License-Identifier: MIT
// Cohort C08: WF4 mbarrier.arrive.expect_tx expects 4096 B while bulk copy only transfers 2048 B (deadlock)!
extern "C" __global__ void bug_mbarrier_expect_tx_mismatch(
    const float* __restrict__ gmem_in,
    float* __restrict__ out,
    int K_tiles)
{
    constexpr int S = 3;
    constexpr int TX_BYTES = 4096;
    __shared__ float smem_ring[3][1024];
    __shared__ unsigned long long full_bar[3];
    __shared__ unsigned long long empty_bar[3];
    int tid = threadIdx.x;

    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(full_bar), "r"(1));
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(empty_bar), "r"(1));
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    int parity = 0;
    float acc = 0.0f;
    for (int k = 0; k < K_tiles; ++k) {
        int stage = k % S;
        int ready = 0;
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" :: "r"(full_bar + stage), "r"(TX_BYTES));
        // BUG: transfers only 2048 B instead of 4096 B!
        asm volatile("cp.async.bulk.shared.global [%0], [%1], 2048;\n" :: "r"(smem_ring), "l"(gmem_in + k * 512));
        asm volatile("mbarrier.try_wait.parity.shared.b64 %0, [%1], %2;\n" : "=r"(ready) : "r"(full_bar + stage), "r"(parity));
        acc += smem_ring[stage][tid ^ 1];
        asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(empty_bar + stage));
        asm volatile("mbarrier.try_wait.parity.shared.b64 %0, [%1], %2;\n" : "=r"(ready) : "r"(empty_bar + stage), "r"(parity));
        if (stage == S - 1) {
            parity ^= 1;
        }
    }
    out[blockIdx.x * blockDim.x + tid] = acc;
}
""",
    ),
    "c09_missing_fence_proxy_async.cu": (
        "bug_missing_fence_proxy_async",
        "UNSAFE",
        "wf5_missing_fence_proxy_async",
        r"""// SPDX-License-Identifier: MIT
// Cohort C09: WF5 generic SMEM init handed to async proxy without fence.proxy.async.shared::cta!
extern "C" __global__ void bug_missing_fence_proxy_async(
    const float* __restrict__ src,
    float* __restrict__ out)
{
    constexpr int S = 2;
    constexpr int TX_BYTES = 2048;
    __shared__ float smem_stage[2][512];
    __shared__ unsigned long long full_bar[2];
    int tid = threadIdx.x;

    smem_stage[0][tid] = src[tid];
    __syncthreads();
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(full_bar), "r"(1));
    // BUG: missing fence.proxy.async.shared::cta before generic <-> async proxy handoff!

    int parity = 0;
    int ready = 0;
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" :: "r"(full_bar), "r"(TX_BYTES));
    asm volatile("cp.async.bulk.shared.global [%0], [%1], 2048;\n" :: "r"(smem_stage), "l"(src));
    asm volatile("mbarrier.try_wait.parity.shared.b64 %0, [%1], %2;\n" : "=r"(ready) : "r"(full_bar), "r"(parity));
    parity ^= 1;
    __syncthreads();
    out[blockIdx.x * blockDim.x + tid] = smem_stage[0][tid ^ 1];
}
""",
    ),
    "c10_dynamic_smem_overlap.cu": (
        "bug_dynamic_smem_overlap",
        "UNSAFE",
        "wf2_dynamic_smem_aliasing",
        r"""// SPDX-License-Identifier: MIT
// Cohort C10: WF2 dynamic extern __shared__ mis-offset `s_tile_dots = smem + d + 64` aliases `s_gi = [d, 2*d)`!
extern "C" __global__ void bug_dynamic_smem_overlap(
    const float* __restrict__ U,
    float* __restrict__ out,
    int d)
{
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int warp = tid >> 5;
    extern __shared__ float smem[];
    float* s_ui = smem;
    float* s_gi = smem + d;
    float* s_tile_dots = smem + d + 64; // BUG: overlaps s_gi=[d, 2*d) at addr=192 for d=128!
    float* s_warp_red = s_tile_dots + bdim;

    for (int k = tid; k < d; k += bdim) {
        s_ui[k] = U[k];
        s_gi[k] = 0.0f;
    }
    s_tile_dots[tid] = 1.0f;
    if ((tid & 31) == 0) s_warp_red[warp] = 0.0f;
    __syncthreads();
    out[blockIdx.x * bdim + tid] = s_ui[0] + s_gi[0] + s_tile_dots[0] + s_warp_red[0];
}
""",
    ),
    "c11_partial_mask_shfl_divergence.cu": (
        "bug_partial_mask_shfl_divergence",
        "UNSAFE",
        "wf1_partial_mask_shfl_divergence",
        r"""// SPDX-License-Identifier: MIT
// Cohort C11: Partial warp-shuffle mask `0x0000FFFFu` leaves upper 16 lanes unparticipating/undefined!
extern "C" __global__ void bug_partial_mask_shfl_divergence(
    const float* __restrict__ x,
    float* __restrict__ out)
{
    int tid = threadIdx.x;
    float v = x[blockIdx.x * blockDim.x + tid];
    // BUG: partial mask 0x0000FFFFu excludes lanes 16..31 during warp-wide butterfly!
    v += __shfl_xor_sync(0x0000FFFFu, v, 16);
    out[blockIdx.x * blockDim.x + tid] = v;
}
""",
    ),
    "c12_splitk_nonatomic_epilogue.cu": (
        "bug_splitk_nonatomic_epilogue",
        "UNSAFE",
        "global_splitk_nonatomic_race",
        r"""// SPDX-License-Identifier: MIT
// Cohort C12: Unsynchronized split_k > 1 epilogue writes y[row] non-atomically across distinct CTAs!
extern "C" __global__ void bug_splitk_nonatomic_epilogue(
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int K, int split_k)
{
    int tid = threadIdx.x;
    int row = blockIdx.x * blockDim.x + tid;
    int sk_id = blockIdx.y;
    int k0 = (K * sk_id) / split_k;
    int k1 = (K * (sk_id + 1)) / split_k;
    float acc = 0.0f;
    for (int k = k0; k < k1; ++k) {
        acc += x[k];
    }
    if (row < M) {
        // BUG: split_k > 1 cross-CTA non-atomic read-modify-write on y[row] without atomicAdd!
        y[row] += acc;
    }
}
""",
    ),
    "c13_butterfly_missing_bar1_war.cu": (
        "bug_butterfly_missing_bar1_war",
        "UNSAFE",
        "butterfly_missing_bar1_war",
        r"""// SPDX-License-Identifier: MIT
// Cohort C13: FWHT128 SMEM butterfly missing read-before-write __syncthreads() #1 -> immediate WAR race!
extern "C" __global__ void bug_butterfly_missing_bar1_war(
    const float* __restrict__ x,
    float* __restrict__ out)
{
    __shared__ float s_x[128];
    int tid = threadIdx.x;
    s_x[tid] = x[blockIdx.x * 128 + tid];
    __syncthreads();
    for (int stride = 1; stride < 128; stride <<= 1) {
        int pair = tid ^ stride;
        float a = s_x[tid];
        float b = s_x[pair];
        // BUG: deleted read-before-write __syncthreads() #1 -> thread 1 overwrites s_x[1] while thread 0 reads s_x[1]!
        s_x[tid] = (tid < pair) ? (a + b) : (b - a);
        __syncthreads();
    }
    out[blockIdx.x * 128 + tid] = s_x[tid];
}
""",
    ),
    "c14_unsupported_fail_closed.cu": (
        "probe_unsupported_fail_closed",
        "UNSUPPORTED_FAIL_CLOSED",
        "fail_closed_boundary",
        r"""// SPDX-License-Identifier: MIT
// Wall H3 Fail-Closed Boundary Probe: unmodeled grid-wide sync + data-dependent indirect SMEM write.
extern "C" __global__ void probe_unsupported_fail_closed(
    const int* __restrict__ idx,
    int* __restrict__ out)
{
    __shared__ int s_buf[128];
    int tid = threadIdx.x;
    s_buf[idx[tid]] = tid;
    cooperative_groups::this_grid().sync();
    out[tid] = s_buf[tid];
}
""",
    ),
}


def materialize_cohort_bc_templates(
    base_dir: Path = TEMPLATES_DIR,
) -> tuple[list[KernelAuditTarget], list[KernelAuditTarget], KernelAuditTarget]:
    """Write Cohort B and Cohort C canonical/adversarial .cu templates under bench/templates/."""
    dir_b = base_dir / "cohort_b"
    dir_c = base_dir / "cohort_c"
    dir_b.mkdir(parents=True, exist_ok=True)
    dir_c.mkdir(parents=True, exist_ok=True)

    targets_b: list[KernelAuditTarget] = []
    for idx, (fname, (kname, cat, src)) in enumerate(sorted(COHORT_B_SOURCES.items()), start=1):
        fpath = dir_b / fname
        if not fpath.exists() or fpath.read_text(encoding="utf-8") != src:
            fpath.write_text(src, encoding="utf-8")
        targets_b.append(
            KernelAuditTarget(
                cohort="B",
                target_id=f"B{idx:02d}_{kname}",
                repo_label="KernelGuard-CohortB",
                file_path=fpath,
                kernel_name=kname,
                expected_verdict="SAFE",
                category=cat,
                description=f"Canonical async/warp-specialized template ({cat})",
            )
        )

    targets_c: list[KernelAuditTarget] = []
    fail_closed_probe: KernelAuditTarget | None = None
    c_idx = 0
    for fname, (kname, exp_verdict, cat, src) in sorted(COHORT_C_SOURCES.items()):
        fpath = dir_c / fname
        if not fpath.exists() or fpath.read_text(encoding="utf-8") != src:
            fpath.write_text(src, encoding="utf-8")
        if exp_verdict == "UNSUPPORTED_FAIL_CLOSED":
            fail_closed_probe = KernelAuditTarget(
                cohort="FAIL_CLOSED",
                target_id=f"H3_{kname}",
                repo_label="KernelGuard-H3Probe",
                file_path=fpath,
                kernel_name=kname,
                expected_verdict="UNSUPPORTED_FAIL_CLOSED",
                category=cat,
                description="Wall H3 fail-closed probe for unmodeled grid sync and indirect SMEM write",
            )
        else:
            c_idx += 1
            targets_c.append(
                KernelAuditTarget(
                    cohort="C",
                    target_id=f"C{c_idx:02d}_{kname}",
                    repo_label="KernelGuard-CohortC",
                    file_path=fpath,
                    kernel_name=kname,
                    expected_verdict="UNSAFE",
                    category=cat,
                    description=f"Adversarial red-team bug class ({cat})",
                )
            )

    if fail_closed_probe is None:
        raise RuntimeError("Missing fail-closed H3 probe in COHORT_C_SOURCES")
    return targets_b, targets_c, fail_closed_probe


def get_all_targets(
    base_dir: Path = TEMPLATES_DIR,
) -> tuple[list[KernelAuditTarget], list[KernelAuditTarget], list[KernelAuditTarget], KernelAuditTarget]:
    """Return (cohort_a, cohort_b, cohort_c, fail_closed_probe)."""
    targets_b, targets_c, probe = materialize_cohort_bc_templates(base_dir)
    return list(COHORT_A_TARGETS), targets_b, targets_c, probe

// SPDX-License-Identifier: MIT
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

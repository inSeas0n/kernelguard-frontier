// SPDX-License-Identifier: MIT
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

// SPDX-License-Identifier: MIT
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

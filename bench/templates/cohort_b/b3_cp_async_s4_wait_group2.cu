// SPDX-License-Identifier: MIT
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

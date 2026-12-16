// SPDX-License-Identifier: MIT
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

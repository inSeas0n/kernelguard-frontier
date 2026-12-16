// SPDX-License-Identifier: MIT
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

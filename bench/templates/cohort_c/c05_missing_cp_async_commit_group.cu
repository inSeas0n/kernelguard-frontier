// SPDX-License-Identifier: MIT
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

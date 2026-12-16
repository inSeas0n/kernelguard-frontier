// SPDX-License-Identifier: MIT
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

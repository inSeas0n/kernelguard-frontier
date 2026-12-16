// SPDX-License-Identifier: MIT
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

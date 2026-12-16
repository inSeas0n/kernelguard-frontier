// SPDX-License-Identifier: MIT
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

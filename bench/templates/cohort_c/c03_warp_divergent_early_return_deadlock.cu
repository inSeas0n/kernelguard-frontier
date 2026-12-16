// SPDX-License-Identifier: MIT
// Cohort C03: WF1 warp-divergent early return (`bid * 8 + warp_id >= M`) before __syncthreads().
extern "C" __global__ void bug_warp_divergent_deadlock(
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int K)
{
    int warp_id = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= M) return; // BUG: warp-divergent early return before CTA-wide __syncthreads()!
    __shared__ float s_x[256];
    int tid = threadIdx.x;
    s_x[tid] = x[tid];
    __syncthreads();
    y[row] = s_x[tid ^ 1];
}

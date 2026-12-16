// SPDX-License-Identifier: MIT
// Cohort C01: Missing RAW __syncthreads() between SMEM tile load and cross-thread consumption.
extern "C" __global__ void bug_missing_raw_syncthreads(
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
        // BUG: missing RAW __syncthreads() here!
        acc += s_x[(lane * 8) & 255];
        __syncthreads();
    }
    y[blockIdx.x * blockDim.x + tid] = acc;
}

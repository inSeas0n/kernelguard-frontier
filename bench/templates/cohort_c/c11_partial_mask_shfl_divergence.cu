// SPDX-License-Identifier: MIT
// Cohort C11: Partial warp-shuffle mask `0x0000FFFFu` leaves upper 16 lanes unparticipating/undefined!
extern "C" __global__ void bug_partial_mask_shfl_divergence(
    const float* __restrict__ x,
    float* __restrict__ out)
{
    int tid = threadIdx.x;
    float v = x[blockIdx.x * blockDim.x + tid];
    // BUG: partial mask 0x0000FFFFu excludes lanes 16..31 during warp-wide butterfly!
    v += __shfl_xor_sync(0x0000FFFFu, v, 16);
    out[blockIdx.x * blockDim.x + tid] = v;
}

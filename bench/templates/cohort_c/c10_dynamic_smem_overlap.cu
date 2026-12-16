// SPDX-License-Identifier: MIT
// Cohort C10: WF2 dynamic extern __shared__ mis-offset `s_tile_dots = smem + d + 64` aliases `s_gi = [d, 2*d)`!
extern "C" __global__ void bug_dynamic_smem_overlap(
    const float* __restrict__ U,
    float* __restrict__ out,
    int d)
{
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int warp = tid >> 5;
    extern __shared__ float smem[];
    float* s_ui = smem;
    float* s_gi = smem + d;
    float* s_tile_dots = smem + d + 64; // BUG: overlaps s_gi=[d, 2*d) at addr=192 for d=128!
    float* s_warp_red = s_tile_dots + bdim;

    for (int k = tid; k < d; k += bdim) {
        s_ui[k] = U[k];
        s_gi[k] = 0.0f;
    }
    s_tile_dots[tid] = 1.0f;
    if ((tid & 31) == 0) s_warp_red[warp] = 0.0f;
    __syncthreads();
    out[blockIdx.x * bdim + tid] = s_ui[0] + s_gi[0] + s_tile_dots[0] + s_warp_red[0];
}

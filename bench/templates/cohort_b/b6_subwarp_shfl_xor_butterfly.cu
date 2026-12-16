// SPDX-License-Identifier: MIT
// Cohort B6 (sm_80/89/90/100): Full-mask 0xFFFFFFFFu __shfl_xor_sync 5-stage reduction + 2-barrier SMEM epilogue.
extern "C" __global__ void subwarp_shfl_xor_butterfly_sm89(
    const float* __restrict__ x,
    float* __restrict__ out,
    int N)
{
    __shared__ float s_warp[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int gid = blockIdx.x * blockDim.x + tid;
    float v = (gid < N) ? x[gid] : 0.0f;

    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    if (lane == 0) s_warp[wid] = v;
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) s_warp[0] = tot;
    }
    __syncthreads();
    if (tid == 0) out[blockIdx.x] = s_warp[0];
}

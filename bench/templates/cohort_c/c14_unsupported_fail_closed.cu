// SPDX-License-Identifier: MIT
// Wall H3 Fail-Closed Boundary Probe: unmodeled grid-wide sync + data-dependent indirect SMEM write.
extern "C" __global__ void probe_unsupported_fail_closed(
    const int* __restrict__ idx,
    int* __restrict__ out)
{
    __shared__ int s_buf[128];
    int tid = threadIdx.x;
    s_buf[idx[tid]] = tid;
    cooperative_groups::this_grid().sync();
    out[tid] = s_buf[tid];
}

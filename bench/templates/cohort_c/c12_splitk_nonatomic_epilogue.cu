// SPDX-License-Identifier: MIT
// Cohort C12: Unsynchronized split_k > 1 epilogue writes y[row] non-atomically across distinct CTAs!
extern "C" __global__ void bug_splitk_nonatomic_epilogue(
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int K, int split_k)
{
    int tid = threadIdx.x;
    int row = blockIdx.x * blockDim.x + tid;
    int sk_id = blockIdx.y;
    int k0 = (K * sk_id) / split_k;
    int k1 = (K * (sk_id + 1)) / split_k;
    float acc = 0.0f;
    for (int k = k0; k < k1; ++k) {
        acc += x[k];
    }
    if (row < M) {
        // BUG: split_k > 1 cross-CTA non-atomic read-modify-write on y[row] without atomicAdd!
        y[row] += acc;
    }
}

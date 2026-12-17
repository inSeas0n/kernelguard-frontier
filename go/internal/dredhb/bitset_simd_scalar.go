//go:build !amd64 || !goexperiment.simd

// SPDX-License-Identifier: MIT
// Package dredhb: portable scalar bitset kernels for DRed-HB barrier-conflict intersection.
package dredhb

import "math/bits"

// BitsetSIMDActive reports whether AVX-512 simd/archsimd bitset kernels are active.
func BitsetSIMDActive() bool {
	return false
}

// bitsetFindFirstAnd returns the lowest bit index set in both a and b, or -1 if disjoint.
func bitsetFindFirstAnd(a, b []uint64) int {
	for i := 0; i < len(a); i++ {
		if w := a[i] & b[i]; w != 0 {
			return (i << 6) + bits.TrailingZeros64(w)
		}
	}
	return -1
}

// bitsetAndClear computes out[w] = dst[w] & mask[w], clears those bits in dst
// (dst[w] &^= out[w]), and returns the total popcount of cleared bits.
func bitsetAndClear(dst, mask, out []uint64) int {
	cleared := 0
	for i := 0; i < len(dst); i++ {
		h := dst[i] & mask[i]
		out[i] = h
		if h != 0 {
			dst[i] &^= h
			cleared += bits.OnesCount64(h)
		}
	}
	return cleared
}

//go:build amd64 && goexperiment.simd

// SPDX-License-Identifier: MIT
// Package dredhb: opt-in AVX-512 simd/archsimd 512-bit bitset kernels for DRed-HB
// barrier-conflict intersection (Wall 1: CGO_ENABLED=0, Go stdlib only).
package dredhb

import (
	"math/bits"
	"simd/archsimd"
)

var (
	hasAVX512       = archsimd.X86.AVX512()
	hasAVX512Popcnt = archsimd.X86.AVX512() && archsimd.X86.AVX512VPOPCNTDQ()
)

// BitsetSIMDActive reports whether AVX-512 simd/archsimd bitset kernels are active.
func BitsetSIMDActive() bool {
	return hasAVX512
}

// bitsetFindFirstAnd returns the lowest bit index set in both a and b, or -1 if disjoint.
// Small-word slices (<8 words = <=512 bits) stay inline in RetractBarrier with zero call overhead;
// >=8 words dispatch to AVX-512 512-bit SIMD.
func bitsetFindFirstAnd(a, b []uint64) int {
	if hasAVX512 && len(a) >= 8 {
		return bitsetFindFirstAndAVX512(a, b)
	}
	for i := 0; i < len(a); i++ {
		if w := a[i] & b[i]; w != 0 {
			return (i << 6) + bits.TrailingZeros64(w)
		}
	}
	return -1
}

func bitsetFindFirstAndAVX512(a, b []uint64) int {
	n := len(a)
	_ = b[n-1]
	zero := archsimd.BroadcastUint64x8(0)
	i := 0
	for ; i+8 <= n; i += 8 {
		va := archsimd.LoadUint64x8(a[i : i+8])
		vb := archsimd.LoadUint64x8(b[i : i+8])
		nz := va.And(vb).NotEqual(zero).ToBits()
		if nz != 0 {
			wIdx := i + bits.TrailingZeros8(nz)
			return (wIdx << 6) + bits.TrailingZeros64(a[wIdx]&b[wIdx])
		}
	}
	for ; i < n; i++ {
		if w := a[i] & b[i]; w != 0 {
			return (i << 6) + bits.TrailingZeros64(w)
		}
	}
	return -1
}

// bitsetAndClear computes out[w] = dst[w] & mask[w], clears those bits in dst
// (dst[w] &^= out[w]), and returns the total popcount of cleared bits.
// Small-word slices (<8 words) stay inline in RestoreBarrier; >=8 words use
// parallel AVX-512 VPANDQ + VPANDNQ + VPOPCNTQ with deferred reduction.
func bitsetAndClear(dst, mask, out []uint64) int {
	if hasAVX512Popcnt && len(dst) >= 8 {
		return bitsetAndClearAVX512(dst, mask, out)
	}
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

func bitsetAndClearAVX512(dst, mask, out []uint64) int {
	n := len(dst)
	_ = mask[n-1]
	_ = out[n-1]
	vSum := archsimd.BroadcastUint64x8(0)
	i := 0
	for ; i+8 <= n; i += 8 {
		vd := archsimd.LoadUint64x8(dst[i : i+8])
		vm := archsimd.LoadUint64x8(mask[i : i+8])
		vh := vd.And(vm)
		vr := vd.AndNot(vm)
		vh.Store(out[i : i+8])
		vr.Store(dst[i : i+8])
		vSum = vSum.Add(vh.OnesCount())
	}
	var acc [8]uint64
	vSum.StoreArray(&acc)
	cleared := int(acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[5] + acc[6] + acc[7])
	for ; i < n; i++ {
		h := dst[i] & mask[i]
		out[i] = h
		if h != 0 {
			dst[i] &^= h
			cleared += bits.OnesCount64(h)
		}
	}
	return cleared
}

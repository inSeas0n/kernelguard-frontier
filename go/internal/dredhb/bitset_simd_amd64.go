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
// Kept small so the common single-word (<=64 barriers) fast path inlines into RetractBarrier.
func bitsetFindFirstAnd(a, b []uint64) int {
	if len(a) == 1 {
		if w := a[0] & b[0]; w != 0 {
			return bits.TrailingZeros64(w)
		}
		return -1
	}
	return bitsetFindFirstAndMulti(a, b)
}

func bitsetFindFirstAndMulti(a, b []uint64) int {
	n := len(a)
	i := 0
	if hasAVX512 && n >= 8 {
		zero := archsimd.BroadcastUint64x8(0)
		for ; i+8 <= n; i += 8 {
			va := archsimd.LoadUint64x8(a[i : i+8])
			vb := archsimd.LoadUint64x8(b[i : i+8])
			nz := va.And(vb).NotEqual(zero).ToBits()
			if nz != 0 {
				wIdx := i + bits.TrailingZeros8(nz)
				return (wIdx << 6) + bits.TrailingZeros64(a[wIdx]&b[wIdx])
			}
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
// Uses AVX-512 VPANDQ + VPANDNQ + VPOPCNTQ with deferred single-reduction accumulation
// to avoid 512-bit-to-64-bit store-to-load forwarding stalls.
func bitsetAndClear(dst, mask, out []uint64) int {
	n := len(dst)
	cleared := 0
	i := 0
	if hasAVX512Popcnt && n >= 8 {
		vSum := archsimd.BroadcastUint64x8(0)
		for ; i+8 <= n; i += 8 {
			vd := archsimd.LoadUint64x8(dst[i : i+8])
			vm := archsimd.LoadUint64x8(mask[i : i+8])
			vh := vd.And(vm)
			vh.Store(out[i : i+8])
			vd.AndNot(vh).Store(dst[i : i+8])
			vSum = vSum.Add(vh.OnesCount())
		}
		var acc [8]uint64
		vSum.StoreArray(&acc)
		cleared = int(acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[5] + acc[6] + acc[7])
	}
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

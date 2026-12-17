// SPDX-License-Identifier: MIT
package dredhb

import (
	"fmt"
	"math/bits"
	"math/rand/v2"
	"reflect"
	"slices"
	"testing"

	"github.com/inSeas0n/kernelguard-frontier/go/internal/ir"
)

func assertTypeNoPointers(t *testing.T, typ reflect.Type) {
	t.Helper()
	switch typ.Kind() {
	case reflect.Pointer, reflect.UnsafePointer, reflect.Slice, reflect.Map,
		reflect.Chan, reflect.Func, reflect.Interface, reflect.String:
		t.Fatalf("noscan violation: %v has pointer-bearing kind %v", typ, typ.Kind())
	case reflect.Array:
		assertTypeNoPointers(t, typ.Elem())
	case reflect.Struct:
		for i := 0; i < typ.NumField(); i++ {
			assertTypeNoPointers(t, typ.Field(i).Type)
		}
	}
}

func TestNoscanStructuralInvariants(t *testing.T) {
	assertTypeNoPointers(t, reflect.TypeFor[eventFastMeta]())
	assertTypeNoPointers(t, reflect.TypeFor[barrierFastMeta]())
	assertTypeNoPointers(t, reflect.TypeFor[conflictFastMeta]())
}

func scalarBitsetFindFirstAndRef(a, b []uint64) int {
	for i := range a {
		if w := a[i] & b[i]; w != 0 {
			return (i << 6) + bits.TrailingZeros64(w)
		}
	}
	return -1
}

func scalarBitsetAndClearRef(dst, mask, out []uint64) int {
	cleared := 0
	for i := range dst {
		h := dst[i] & mask[i]
		out[i] = h
		if h != 0 {
			dst[i] &^= h
			cleared += bits.OnesCount64(h)
		}
	}
	return cleared
}

func TestBitsetSIMDKernelsParity(t *testing.T) {
	rng := rand.New(rand.NewPCG(20261216, 991))
	for nWords := 1; nWords <= 20; nWords++ {
		a := make([]uint64, nWords)
		b := make([]uint64, nWords)
		dst1 := make([]uint64, nWords)
		dst2 := make([]uint64, nWords)
		out1 := make([]uint64, nWords)
		out2 := make([]uint64, nWords)
		for trial := 0; trial < 200; trial++ {
			density := trial % 5
			for i := 0; i < nWords; i++ {
				switch density {
				case 0:
					a[i] = 0
					b[i] = rng.Uint64()
				case 1:
					a[i] = rng.Uint64() & rng.Uint64() & rng.Uint64()
					b[i] = rng.Uint64() & rng.Uint64() & rng.Uint64()
				default:
					a[i] = rng.Uint64()
					b[i] = rng.Uint64()
				}
			}
			gotFirst := bitsetFindFirstAnd(a, b)
			wantFirst := scalarBitsetFindFirstAndRef(a, b)
			if gotFirst != wantFirst {
				t.Fatalf("nWords=%d trial=%d bitsetFindFirstAnd=%d want=%d", nWords, trial, gotFirst, wantFirst)
			}

			copy(dst1, a)
			copy(dst2, a)
			gotClr := bitsetAndClear(dst1, b, out1)
			wantClr := scalarBitsetAndClearRef(dst2, b, out2)
			if gotClr != wantClr || !slices.Equal(dst1, dst2) || !slices.Equal(out1, out2) {
				t.Fatalf("nWords=%d trial=%d bitsetAndClear mismatch: got=%d want=%d", nWords, trial, gotClr, wantClr)
			}
		}
	}
}

func FuzzBitsetSIMDKernelsParity(f *testing.F) {
	f.Add(uint8(1), []byte{1, 2, 3, 4, 5, 6, 7, 8})
	f.Add(uint8(8), []byte{0xff, 0, 0xaa, 0x55, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})
	f.Add(uint8(17), []byte{0x13, 0x37, 0xde, 0xad, 0xbe, 0xef})
	f.Fuzz(func(t *testing.T, rawWords uint8, data []byte) {
		nWords := int(rawWords%20) + 1
		a := make([]uint64, nWords)
		b := make([]uint64, nWords)
		for i := 0; i < len(data); i++ {
			w := (i / 8) % nWords
			shift := uint((i % 8) * 8)
			if (i/8)/nWords%2 == 0 {
				a[w] ^= uint64(data[i]) << shift
			} else {
				b[w] ^= uint64(data[i]) << shift
			}
		}
		if got, want := bitsetFindFirstAnd(a, b), scalarBitsetFindFirstAndRef(a, b); got != want {
			t.Fatalf("bitsetFindFirstAnd=%d want=%d (nWords=%d)", got, want, nWords)
		}
		dst1 := slices.Clone(a)
		dst2 := slices.Clone(a)
		out1 := make([]uint64, nWords)
		out2 := make([]uint64, nWords)
		gotClr := bitsetAndClear(dst1, b, out1)
		wantClr := scalarBitsetAndClearRef(dst2, b, out2)
		if gotClr != wantClr || !slices.Equal(dst1, dst2) || !slices.Equal(out1, out2) {
			t.Fatalf("bitsetAndClear mismatch: got=%d want=%d", gotClr, wantClr)
		}
	})
}

func TestFastVsDynamicBarrierPredicateParity(t *testing.T) {
	// 1. Multi-stage kernels with and without loops.
	kernels := []*ir.KernelIR{
		buildSyntheticMultiStageKernel(16, false),
		buildSyntheticMultiStageKernel(16, true),
	}

	// 2. Specialized edge-case kernel: warp-sync, cross-proxy, ring buffer lag, sparse barID > 65536.
	edgeKernel := &ir.KernelIR{
		Name: "edge_cases",
		Loops: []ir.LoopContext{
			{LoopID: 0, Var: "k", Uniformity: ir.UniformCTA, Depth: 1},
		},
		RingBufferSpec: &ir.RingBufferSpec{
			Stages:           2,
			EmptyReleaseLag:  1,
			PhaseFlipped:     true,
			ExpectedArrivals: 1,
			ActualArrivals:   1,
		},
		Events: []ir.SyncEvent{
			{ID: 0, Line: 1, Kind: ir.EventCpAsync, Scope: ir.ScopeCTA, Proxy: ir.ProxyAsync, Space: ir.SpaceShared, Buffer: "s0", IndexPattern: ir.IndexCrossThread, Uniformity: ir.UniformCTA, LoopID: 0, LoopDepth: 1, WaitGroupN: -1},
			{ID: 1, Line: 2, Kind: ir.EventCpAsyncWaitGrp, Scope: ir.ScopeCTA, Proxy: ir.ProxyAsync, BarrierID: 70001, BarrierName: "cp_wait", Uniformity: ir.UniformCTA, LoopID: 0, LoopDepth: 1, WaitGroupN: 0},
			{ID: 2, Line: 3, Kind: ir.EventMemRead, Scope: ir.ScopeCTA, Proxy: ir.ProxyGeneric, Space: ir.SpaceShared, Buffer: "s0", IndexPattern: ir.IndexCrossThread, Uniformity: ir.UniformCTA, LoopID: 0, LoopDepth: 1, WaitGroupN: -1},
			{ID: 3, Line: 4, Kind: ir.EventMBarrierWait, Scope: ir.ScopeCTA, Proxy: ir.ProxyAsync, BarrierID: 70002, BarrierName: "empty_bar", Uniformity: ir.UniformCTA, LoopID: 0, LoopDepth: 1, WaitGroupN: -1},
			{ID: 4, Line: 5, Kind: ir.EventMemWrite, Scope: ir.ScopeCTA, Proxy: ir.ProxyGeneric, Space: ir.SpaceShared, Buffer: "s1", IndexPattern: ir.IndexCrossThread, Uniformity: ir.UniformWarp, GuardExpr: "wid == 0", LoopID: -1, LoopDepth: 0, WaitGroupN: -1},
			{ID: 5, Line: 6, Kind: ir.EventWarpSync, Scope: ir.ScopeWarp, Proxy: ir.ProxyGeneric, BarrierID: 70003, BarrierName: "__syncwarp", Uniformity: ir.UniformWarp, GuardExpr: "wid == 0", ActiveMask: "0xffffffff", LoopID: -1, LoopDepth: 0, WaitGroupN: -1},
			{ID: 6, Line: 7, Kind: ir.EventMemRead, Scope: ir.ScopeCTA, Proxy: ir.ProxyGeneric, Space: ir.SpaceShared, Buffer: "s1", IndexPattern: ir.IndexCrossThread, Uniformity: ir.UniformWarp, GuardExpr: "wid == 0", LoopID: -1, LoopDepth: 0, WaitGroupN: -1},
			{ID: 7, Line: 8, Kind: ir.EventFenceProxyAsync, Scope: ir.ScopeCTA, Proxy: ir.ProxyAsync, BarrierID: 70004, BarrierName: "fence.proxy.async", Uniformity: ir.UniformCTA, LoopID: 0, LoopDepth: 1, WaitGroupN: -1},
		},
	}
	kernels = append(kernels, edgeKernel)

	for _, k := range kernels {
		eng, err := NewEngine(k)
		if err != nil {
			t.Fatalf("NewEngine(%s): %v", k.Name, err)
		}
		for b := range eng.barriers {
			for c := range eng.conflicts {
				got := eng.barrierFastSeparatesConflict(b, c)
				want := eng.barrierSeparatesConflict(b, eng.conflicts[c])
				if got != want {
					t.Fatalf("%s: b=%d c=%d fast=%v dynamic=%v", k.Name, b, c, got, want)
				}
			}
		}
		// Exercise sparse barID retract/restore parity.
		for _, bid := range eng.BarrierIDs() {
			if err := eng.RetractBarrier(bid); err != nil {
				t.Fatalf("RetractBarrier(%d): %v", bid, err)
			}
			assertExactDRedRebuildParity(t, k, eng, fmt.Sprintf("%s retract %d", k.Name, bid))
			if err := eng.RestoreBarrier(bid); err != nil {
				t.Fatalf("RestoreBarrier(%d): %v", bid, err)
			}
			assertExactDRedRebuildParity(t, k, eng, fmt.Sprintf("%s restore %d", k.Name, bid))
		}
	}
}

func TestDRedSteadyStateZeroAlloc(t *testing.T) {
	k := buildSyntheticMultiStageKernel(16, true)
	eng, err := NewEngine(k)
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	bars := eng.BarrierIDs()
	// Warm up barDeps slice capacities across one full sweep.
	for _, b := range bars {
		if err := eng.RetractBarrier(b); err != nil {
			t.Fatal(err)
		}
		if err := eng.RestoreBarrier(b); err != nil {
			t.Fatal(err)
		}
	}
	allocs := testing.AllocsPerRun(100, func() {
		for _, b := range bars {
			_ = eng.RetractBarrier(b)
			_ = eng.RestoreBarrier(b)
		}
	})
	if allocs != 0 {
		t.Fatalf("expected 0 steady-state allocs/run for Retract+Restore sweep, got %.2f", allocs)
	}
}

func BenchmarkDRedRetractRestore16StageLoop(b *testing.B) {
	k := buildSyntheticMultiStageKernel(16, true)
	eng, err := NewEngine(k)
	if err != nil {
		b.Fatal(err)
	}
	bars := eng.BarrierIDs()
	for _, id := range bars {
		_ = eng.RetractBarrier(id)
		_ = eng.RestoreBarrier(id)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		for _, id := range bars {
			_ = eng.RetractBarrier(id)
			_ = eng.RestoreBarrier(id)
		}
	}
}

func BenchmarkDRedRetractRestore24StageLoop(b *testing.B) {
	// 24 stages on 4 buffers => >512 conflicts (9+ uint64 words); retracting all barriers
	// makes all conflicts unordered so RestoreBarrier exercises AVX-512 bitsetAndClear.
	k := buildSyntheticMultiStageKernel(24, true)
	eng, err := NewEngine(k)
	if err != nil {
		b.Fatal(err)
	}
	bars := eng.BarrierIDs()
	for _, id := range bars {
		_ = eng.RetractBarrier(id)
	}
	for _, id := range bars {
		_ = eng.RestoreBarrier(id)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		for _, id := range bars {
			_ = eng.RetractBarrier(id)
		}
		for _, id := range bars {
			_ = eng.RestoreBarrier(id)
		}
	}
}

func BenchmarkBitsetAndClear1024(b *testing.B) {
	const words = 16
	baseDst := make([]uint64, words)
	mask := make([]uint64, words)
	dst := make([]uint64, words)
	out := make([]uint64, words)
	rng := rand.New(rand.NewPCG(42, 1337))
	for i := range words {
		baseDst[i] = rng.Uint64()
		mask[i] = rng.Uint64()
	}
	sink := 0
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		copy(dst, baseDst)
		sink += bitsetAndClear(dst, mask, out)
	}
	if sink < 0 {
		b.Fatal("impossible")
	}
}

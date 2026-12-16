// SPDX-License-Identifier: MIT
package dredhb

import (
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"

	"github.com/inSeas0n/kernelguard-frontier/go/internal/ir"
	"github.com/inSeas0n/kernelguard-frontier/go/internal/lifter"
)

func TestVerifyRealCohortAKernelsSafe(t *testing.T) {
	targets := []struct {
		file   string
		kernel string
	}{
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_kernels.cu"), "int4_dequant_gemv_sm89"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_kernels.cu"), "spherelut_2b_warpshfl_wide_sm89"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_kernels.cu"), "spherelut_2b_warpshfl_narrowk32_sm89"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_kernels.cu"), "spherelut_2b_warpshfl_narrowk16_sm89"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_kernels.cu"), "spherelut_2b_warpshfl_batch4_sm89"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_kernels.cu"), "nr16_kstage_smem128_i8_sm89"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_kernels.cu"), "fused_silu_fwht_k4lut_pass1_sm89"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_kernels.cu"), "mips_05b_lmhead_stage1_sm89"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_kernels.cu"), "fp16_flashdecode_attn_split_sm89"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_decode.cu"), "rmsnorm_f32_kernel"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_decode.cu"), "gemv_ms8d_g128_kernel"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "Cone-RaBitQ", "cone_golay_sm89.cu"), "k_lop3_g24_parity_32x"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "Cone-RaBitQ", "cone_golay_sm89.cu"), "k_cone_g24_050b_scan"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "Cone-RaBitQ", "cone_golay_sm89.cu"), "k_cone_leech_075b_scan"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "Cone-RaBitQ", "cone_golay_sm89.cu"), "k_cone_2xgolay_100b_scan"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "Cone-RaBitQ", "cone_golay_sm89.cu"), "k_cone_progressive_stage1_compact"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "Cone-RaBitQ", "cone_golay_sm89.cu"), "k_cone_progressive_stage2_refine"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "relu-cone-packing", "relu_cone_sm89.cu"), "fused_jumprelu_encode_sm89"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "relu-cone-packing", "relu_cone_sm89.cu"), "fused_batchtopk_encode_sm89"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "ez-lattice", "ez_lattice_sm89.cu"), "k_ez_score_byte_lut16"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "ez-lattice", "ez_lattice_sm89.cu"), "k_ez_score_g8"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "ez-lattice", "ez_lattice_sm89.cu"), "k_ez_compact_survivors"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "ez-lattice", "ez_lattice_sm89.cu"), "k_ez_kv_fused_attn_decode"},
	}

	for _, tc := range targets {
		if _, err := os.Stat(tc.file); err != nil {
			t.Skipf("sibling file absent: %s", tc.file)
		}
		k, err := lifter.LiftKernelFromFile(tc.file, tc.kernel)
		if err != nil {
			t.Fatalf("lift %s failed: %v", tc.kernel, err)
		}
		eng, err := NewEngine(k)
		if err != nil {
			t.Fatalf("NewEngine(%s) failed: %v", tc.kernel, err)
		}
		rep := eng.Report()
		if rep.Verdict != VerdictSafe {
			t.Errorf("kernel %s: got verdict %s, want SAFE (wf=%+v, unordered=%d, conflicts=%+v)",
				tc.kernel, rep.Verdict, rep.WFViolations, rep.UnorderedCount, rep.Conflicts)
		}
	}
}

// TestRealWorldDiscoveryAsymConeGradWarRace confirms that KernelGuard detects the genuine
// WAR data race on `s_warp_red[0]` between line 83 (all warps read `s_warp_red[0]`) and
// line 103 (warp 0 lane 0 overwrites `s_warp_red[0]` without an intervening `__syncthreads()`)
// while simultaneously certifying all 4 dynamic `extern __shared__` slices disjoint (0 WF2 violations).
func TestRealWorldDiscoveryAsymConeGradWarRace(t *testing.T) {
	path := filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "relu-cone-packing", "relu_cone_sm89.cu")
	if _, err := os.Stat(path); err != nil {
		t.Skipf("sibling file absent: %s", path)
	}
	k, err := lifter.LiftKernelFromFile(path, "asym_cone_grad_tile_sm89")
	if err != nil {
		t.Fatalf("lift failed: %v", err)
	}
	eng, err := NewEngine(k)
	if err != nil {
		t.Fatalf("NewEngine failed: %v", err)
	}
	rep := eng.Report()
	if rep.DynamicSmemPairs != 6 {
		t.Fatalf("expected 6 dynamic SMEM region pairs, got %d", rep.DynamicSmemPairs)
	}
	if len(rep.WFViolations) != 0 {
		t.Fatalf("expected 0 WF violations (4-region SMEM disjoint & CTA-uniform barriers), got %+v", rep.WFViolations)
	}
	if rep.Verdict != VerdictUnsafe || rep.UnorderedCount < 1 {
		t.Fatalf("expected UNSAFE catching genuine s_warp_red[0] WAR race (lines 83->103), got %s (unordered=%d)",
			rep.Verdict, rep.UnorderedCount)
	}
	foundRealWar := false
	for _, c := range rep.Conflicts {
		if !c.Ordered && c.Buffer == "s_warp_red" && c.HazardKind == "WAR" {
			foundRealWar = true
			break
		}
	}
	if !foundRealWar {
		t.Fatalf("expected unordered WAR conflict on s_warp_red, got %+v", rep.Conflicts)
	}
}

func buildSyntheticMultiStageKernel(nStages int, withLoop bool) *ir.KernelIR {
	k := &ir.KernelIR{
		Name:   fmt.Sprintf("synth_stages_%d", nStages),
		Loops:  []ir.LoopContext{},
		Events: []ir.SyncEvent{},
	}
	loopID := -1
	loopDepth := 0
	if withLoop {
		loopID = 0
		loopDepth = 1
		k.Loops = append(k.Loops, ir.LoopContext{
			LoopID:     0,
			Var:        "iter",
			Uniformity: ir.UniformCTA,
			Depth:      1,
		})
	}
	evID := 0
	barID := 0
	for s := 0; s < nStages; s++ {
		buf := fmt.Sprintf("s_buf_%d", s%4)
		k.Events = append(k.Events, ir.SyncEvent{
			ID:           evID,
			Line:         evID + 1,
			Kind:         ir.EventMemWrite,
			Scope:        ir.ScopeCTA,
			Proxy:        ir.ProxyGeneric,
			Space:        ir.SpaceShared,
			Buffer:       buf,
			IndexExpr:    "[tid]",
			IndexPattern: ir.IndexTidOwned,
			Uniformity:   ir.UniformCTA,
			LoopID:       loopID,
			LoopDepth:    loopDepth,
			WaitGroupN:   -1,
		})
		evID++
		barID++
		k.Events = append(k.Events, ir.SyncEvent{
			ID:          evID,
			Line:        evID + 1,
			Kind:        ir.EventBarrier,
			Scope:       ir.ScopeCTA,
			Proxy:       ir.ProxyGeneric,
			BarrierID:   barID,
			BarrierName: fmt.Sprintf("__syncthreads#%d", barID),
			Uniformity:  ir.UniformCTA,
			LoopID:      loopID,
			LoopDepth:   loopDepth,
			WaitGroupN:  -1,
		})
		evID++
		k.Events = append(k.Events, ir.SyncEvent{
			ID:           evID,
			Line:         evID + 1,
			Kind:         ir.EventMemRead,
			Scope:        ir.ScopeCTA,
			Proxy:        ir.ProxyGeneric,
			Space:        ir.SpaceShared,
			Buffer:       buf,
			IndexExpr:    "[other]",
			IndexPattern: ir.IndexCrossThread,
			Uniformity:   ir.UniformCTA,
			LoopID:       loopID,
			LoopDepth:    loopDepth,
			WaitGroupN:   -1,
		})
		evID++
		barID++
		k.Events = append(k.Events, ir.SyncEvent{
			ID:          evID,
			Line:        evID + 1,
			Kind:        ir.EventBarrier,
			Scope:       ir.ScopeCTA,
			Proxy:       ir.ProxyGeneric,
			BarrierID:   barID,
			BarrierName: fmt.Sprintf("__syncthreads#%d", barID),
			Uniformity:  ir.UniformCTA,
			LoopID:      loopID,
			LoopDepth:   loopDepth,
			WaitGroupN:  -1,
		})
		evID++
	}
	return k
}

func assertExactDRedRebuildParity(t *testing.T, k *ir.KernelIR, eng *Engine, stepDesc string) {
	t.Helper()
	activeSet := eng.ActiveBarrierSet()
	ref, err := FromScratchRebuild(k, activeSet)
	if err != nil {
		t.Fatalf("%s: FromScratchRebuild failed: %v", stepDesc, err)
	}
	gotUnord := eng.UnorderedConflictIDs()
	wantUnord := ref.UnorderedConflictIDs()
	if !slices.Equal(gotUnord, wantUnord) {
		t.Fatalf("%s: DRed-HB vs Rebuild mismatch (GHOST OR MISSED HB EDGE!): got unordered=%v, want=%v",
			stepDesc, gotUnord, wantUnord)
	}
	// Verify ZERO edges in ActiveEdges carry a retracted barrier ID!
	for _, ed := range eng.ActiveEdges() {
		if !activeSet[ed.BarID] {
			t.Fatalf("%s: GHOST EDGE DETECTED! ActiveEdges contains retracted barrier %d: %+v",
				stepDesc, ed.BarID, ed)
		}
	}
	// Verify every unordered conflict's equal-time schedule strictly respects all active edges!
	rep := eng.Report()
	for _, c := range rep.Conflicts {
		if c.Ordered {
			if !activeSet[c.WitnessBarID] {
				t.Fatalf("%s: conflict %d cites retracted witness barrier %d", stepDesc, c.ID, c.WitnessBarID)
			}
			continue
		}
		if c.EqualTimeSched[c.A] != c.EqualTimeSched[c.B] {
			t.Fatalf("%s: conflict %d equal-time schedule mismatch: sched[%d]=%d != sched[%d]=%d",
				stepDesc, c.ID, c.A, c.EqualTimeSched[c.A], c.B, c.EqualTimeSched[c.B])
		}
		for _, ed := range rep.ActiveEdges {
			if c.EqualTimeSched[ed.Src] >= c.EqualTimeSched[ed.Dst] {
				t.Fatalf("%s: conflict %d schedule violates RespectsHB on edge %+v: %d >= %d",
					stepDesc, c.ID, ed, c.EqualTimeSched[ed.Src], c.EqualTimeSched[ed.Dst])
			}
		}
	}
}

func TestDRedRetractAndRestoreExactParity(t *testing.T) {
	for _, withLoop := range []bool{false, true} {
		k := buildSyntheticMultiStageKernel(12, withLoop)
		eng, err := NewEngine(k)
		if err != nil {
			t.Fatalf("NewEngine failed: %v", err)
		}
		bars := eng.BarrierIDs()
		rng := rand.New(rand.NewPCG(20261215, uint64(len(bars))))
		for step := 0; step < 80; step++ {
			b := bars[rng.IntN(len(bars))]
			active := eng.ActiveBarrierSet()
			if active[b] {
				if err := eng.RetractBarrier(b); err != nil {
					t.Fatalf("step %d retract %d: %v", step, b, err)
				}
			} else {
				if err := eng.RestoreBarrier(b); err != nil {
					t.Fatalf("step %d restore %d: %v", step, b, err)
				}
			}
			assertExactDRedRebuildParity(t, k, eng, fmt.Sprintf("loop=%v step=%d bar=%d", withLoop, step, b))
		}
	}
}

func TestDRedConcurrentRaceSafety(t *testing.T) {
	k := buildSyntheticMultiStageKernel(10, true)
	var wg sync.WaitGroup
	for worker := 0; worker < 8; worker++ {
		wg.Add(1)
		go func(seed uint64) {
			defer wg.Done()
			eng, err := NewEngine(k)
			if err != nil {
				t.Errorf("worker %d NewEngine: %v", seed, err)
				return
			}
			bars := eng.BarrierIDs()
			rng := rand.New(rand.NewPCG(seed+1, 42))
			for step := 0; step < 40; step++ {
				b := bars[rng.IntN(len(bars))]
				if eng.ActiveBarrierSet()[b] {
					_ = eng.RetractBarrier(b)
				} else {
					_ = eng.RestoreBarrier(b)
				}
				_ = eng.Report()
			}
		}(uint64(worker))
	}
	wg.Wait()
}

func FuzzDRedRetractEquivalence(f *testing.F) {
	f.Add(uint8(4), true, []byte{0, 1, 2, 1, 0, 3})
	f.Add(uint8(8), false, []byte{5, 2, 7, 2, 5, 0, 1, 4})
	f.Add(uint8(12), true, []byte{10, 3, 11, 3, 0, 1, 2, 9, 8})
	f.Fuzz(func(t *testing.T, rawStages uint8, withLoop bool, ops []byte) {
		nStages := int(rawStages%14) + 2
		k := buildSyntheticMultiStageKernel(nStages, withLoop)
		eng, err := NewEngine(k)
		if err != nil {
			t.Fatalf("NewEngine: %v", err)
		}
		bars := eng.BarrierIDs()
		if len(bars) == 0 {
			return
		}
		limit := min(len(ops), 32)
		for i := 0; i < limit; i++ {
			b := bars[int(ops[i])%len(bars)]
			if eng.ActiveBarrierSet()[b] {
				if err := eng.RetractBarrier(b); err != nil {
					t.Fatalf("retract %d: %v", b, err)
				}
			} else {
				if err := eng.RestoreBarrier(b); err != nil {
					t.Fatalf("restore %d: %v", b, err)
				}
			}
			assertExactDRedRebuildParity(t, k, eng, fmt.Sprintf("fuzz stages=%d loop=%v i=%d b=%d", nStages, withLoop, i, b))
		}
	})
}

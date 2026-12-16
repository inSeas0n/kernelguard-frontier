// SPDX-License-Identifier: MIT
// Command kernelguard is the zero-dependency (CGO_ENABLED=0) CLI frontend for KernelGuard:
//   - lift:          Lift CUDA (.cu) & inline PTX kernels into KernelGuard-IR JSON.
//   - verify:        Run WF1-WF5 + DRed-HB verification and emit structured JSON report.
//   - emit-lean:     Emit standalone zero-axiom Pure-Init Lean 4.37.0 cert or refutation.
//   - retract-bench: Run 100-trajectory DRed-HB vs From-Scratch Rebuild incremental repair benchmark.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"time"

	"github.com/inSeas0n/kernelguard-frontier/go/internal/dredhb"
	"github.com/inSeas0n/kernelguard-frontier/go/internal/ir"
	"github.com/inSeas0n/kernelguard-frontier/go/internal/leanemit"
	"github.com/inSeas0n/kernelguard-frontier/go/internal/lifter"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintf(os.Stderr, "usage: kernelguard <lift|verify|emit-lean|retract-bench> [flags]\n")
		os.Exit(2)
	}
	sub := os.Args[1]
	args := os.Args[2:]
	var err error
	switch sub {
	case "lift":
		err = cmdLift(args)
	case "verify":
		err = cmdVerify(args)
	case "emit-lean":
		err = cmdEmitLean(args)
	case "retract-bench":
		err = cmdRetractBench(args)
	default:
		err = fmt.Errorf("unknown subcommand %q", sub)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "kernelguard %s error: %v\n", sub, err)
		os.Exit(1)
	}
}

func writeJSONOutput(outPath string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if outPath == "" || outPath == "-" {
		_, err = os.Stdout.Write(data)
		return err
	}
	return os.WriteFile(outPath, data, 0o644)
}

func cmdLift(args []string) error {
	fs := flag.NewFlagSet("lift", flag.ContinueOnError)
	filePath := fs.String("file", "", "CUDA .cu file path (read-only)")
	kernelName := fs.String("kernel", "", "optional single kernel name")
	outPath := fs.String("out", "-", "output JSON path or '-' for stdout")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *filePath == "" {
		return fmt.Errorf("--file is required")
	}
	if *kernelName != "" {
		k, err := lifter.LiftKernelFromFile(*filePath, *kernelName)
		if err != nil {
			return err
		}
		return writeJSONOutput(*outPath, k)
	}
	ks, err := lifter.LiftFile(*filePath)
	if err != nil {
		return err
	}
	return writeJSONOutput(*outPath, ks)
}

type verifyBundle struct {
	IR        *ir.KernelIR        `json:"ir"`
	Report    dredhb.VerifyReport `json:"report"`
	LiftMs    float64             `json:"lift_ms"`
	VerifyMs  float64             `json:"verify_ms"`
	TotalGoMs float64             `json:"total_go_ms"`
}

func cmdVerify(args []string) error {
	fs := flag.NewFlagSet("verify", flag.ContinueOnError)
	filePath := fs.String("file", "", "CUDA .cu file path (read-only)")
	kernelName := fs.String("kernel", "", "kernel name to verify")
	outPath := fs.String("out", "-", "output JSON path or '-' for stdout")
	retractBar := fs.Int("retract-bar", 0, "optional barrier ID to retract via DRed-HB before reporting")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *filePath == "" {
		return fmt.Errorf("--file is required")
	}
	t0 := time.Now()
	var k *ir.KernelIR
	var err error
	if *kernelName != "" {
		k, err = lifter.LiftKernelFromFile(*filePath, *kernelName)
	} else {
		var ks []*ir.KernelIR
		ks, err = lifter.LiftFile(*filePath)
		if err == nil && len(ks) > 0 {
			k = ks[0]
		}
	}
	if err != nil {
		return err
	}
	tLift := time.Since(t0)

	t1 := time.Now()
	eng, err := dredhb.NewEngine(k)
	if err != nil {
		return err
	}
	if *retractBar > 0 {
		if err := eng.RetractBarrier(*retractBar); err != nil {
			return err
		}
	}
	rep := eng.Report()
	tVerify := time.Since(t1)

	return writeJSONOutput(*outPath, verifyBundle{
		IR:        k,
		Report:    rep,
		LiftMs:    float64(tLift.Nanoseconds()) / 1e6,
		VerifyMs:  float64(tVerify.Nanoseconds()) / 1e6,
		TotalGoMs: float64((tLift + tVerify).Nanoseconds()) / 1e6,
	})
}

func cmdEmitLean(args []string) error {
	fs := flag.NewFlagSet("emit-lean", flag.ContinueOnError)
	filePath := fs.String("file", "", "CUDA .cu file path (read-only)")
	kernelName := fs.String("kernel", "", "kernel name")
	outPath := fs.String("out", "", "output .lean certificate path")
	witnessPath := fs.String("witness-json", "", "optional JSON file with concrete Z3 witness values")
	retractBar := fs.Int("retract-bar", 0, "optional barrier ID to retract before emission")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *filePath == "" || *outPath == "" {
		return fmt.Errorf("--file and --out are required")
	}
	var k *ir.KernelIR
	var err error
	if *kernelName != "" {
		k, err = lifter.LiftKernelFromFile(*filePath, *kernelName)
	} else {
		var ks []*ir.KernelIR
		ks, err = lifter.LiftFile(*filePath)
		if err == nil && len(ks) > 0 {
			k = ks[0]
		}
	}
	if err != nil {
		return err
	}
	eng, err := dredhb.NewEngine(k)
	if err != nil {
		return err
	}
	if *retractBar > 0 {
		if err := eng.RetractBarrier(*retractBar); err != nil {
			return err
		}
	}
	rep := eng.Report()

	var witness map[string]any
	if *witnessPath != "" {
		raw, err := os.ReadFile(*witnessPath)
		if err != nil {
			return fmt.Errorf("read witness json: %w", err)
		}
		if err := json.Unmarshal(raw, &witness); err != nil {
			return fmt.Errorf("parse witness json: %w", err)
		}
	}

	leanSrc, thmName, err := leanemit.EmitKernelLean(k, rep, leanemit.EmitOptions{WitnessJSON: witness})
	if err != nil {
		return err
	}
	if err := os.WriteFile(*outPath, []byte(leanSrc), 0o644); err != nil {
		return err
	}
	return writeJSONOutput("-", map[string]any{
		"kernel":       rep.KernelName,
		"verdict":      rep.Verdict,
		"theorem_name": thmName,
		"lean_path":    *outPath,
		"active_edges": len(rep.ActiveEdges),
	})
}

type benchTargetSpec struct {
	Label  string `json:"label"`
	File   string `json:"file"`
	Kernel string `json:"kernel"`
}

type trajectoryRecord struct {
	TrajectoryID   int     `json:"trajectory_id"`
	TargetLabel    string  `json:"target_label"`
	NumBarriers    int     `json:"num_barriers"`
	NumConflicts   int     `json:"num_conflicts"`
	NumEdits       int     `json:"num_edits"`
	DRedTotalNs    int64   `json:"dred_total_ns"`
	RebuildTotalNs int64   `json:"rebuild_total_ns"`
	DRedPerEditNs  float64 `json:"dred_per_edit_ns"`
	RebuildPerEdNs float64 `json:"rebuild_per_edit_ns"`
	SpeedupRatio   float64 `json:"speedup_ratio"`
	TotalDelta     int     `json:"total_delta_checked"`
	GhostEdges     int     `json:"ghost_edges"`
	ParityExact    bool    `json:"parity_exact"`
}

type retractBenchOutput struct {
	Seed         uint64             `json:"seed"`
	Trajectories int                `json:"trajectories"`
	EditsPerTraj int                `json:"edits_per_trajectory"`
	TotalGhost   int                `json:"total_ghost_edges"`
	AllExact     bool               `json:"all_exact_parity"`
	Records      []trajectoryRecord `json:"records"`
}

func buildScaledPipelineKernel(name string, nStages int) *ir.KernelIR {
	k := &ir.KernelIR{
		Name:   name,
		Loops:  []ir.LoopContext{{LoopID: 0, Var: "iter", Uniformity: ir.UniformCTA, Depth: 1}},
		Events: []ir.SyncEvent{},
	}
	evID := 0
	barID := 0
	for s := 0; s < nStages; s++ {
		buf := fmt.Sprintf("s_pipe_%d", s%8)
		k.Events = append(k.Events, ir.SyncEvent{
			ID: evID, Line: evID + 1, Kind: ir.EventMemWrite, Scope: ir.ScopeCTA,
			Proxy: ir.ProxyGeneric, Space: ir.SpaceShared, Buffer: buf,
			IndexExpr: "[tid]", IndexPattern: ir.IndexTidOwned,
			Uniformity: ir.UniformCTA, LoopID: 0, LoopDepth: 1, WaitGroupN: -1,
		})
		evID++
		barID++
		k.Events = append(k.Events, ir.SyncEvent{
			ID: evID, Line: evID + 1, Kind: ir.EventBarrier, Scope: ir.ScopeCTA,
			Proxy: ir.ProxyGeneric, BarrierID: barID, BarrierName: fmt.Sprintf("__syncthreads#%d", barID),
			Uniformity: ir.UniformCTA, LoopID: 0, LoopDepth: 1, WaitGroupN: -1,
		})
		evID++
		k.Events = append(k.Events, ir.SyncEvent{
			ID: evID, Line: evID + 1, Kind: ir.EventMemRead, Scope: ir.ScopeCTA,
			Proxy: ir.ProxyGeneric, Space: ir.SpaceShared, Buffer: buf,
			IndexExpr: "[other]", IndexPattern: ir.IndexCrossThread,
			Uniformity: ir.UniformCTA, LoopID: 0, LoopDepth: 1, WaitGroupN: -1,
		})
		evID++
		barID++
		k.Events = append(k.Events, ir.SyncEvent{
			ID: evID, Line: evID + 1, Kind: ir.EventBarrier, Scope: ir.ScopeCTA,
			Proxy: ir.ProxyGeneric, BarrierID: barID, BarrierName: fmt.Sprintf("__syncthreads#%d", barID),
			Uniformity: ir.UniformCTA, LoopID: 0, LoopDepth: 1, WaitGroupN: -1,
		})
		evID++
	}
	return k
}

func cmdRetractBench(args []string) error {
	fs := flag.NewFlagSet("retract-bench", flag.ContinueOnError)
	manifestPath := fs.String("manifest", "", "optional JSON list of {label, file, kernel} targets")
	nTraj := fs.Int("trajectories", 100, "number of barrier-edit trajectories")
	editsPerTraj := fs.Int("edits", 20, "number of single-barrier toggle edits per trajectory")
	seed := fs.Uint64("seed", 20261215, "PRNG seed")
	outPath := fs.String("out", "-", "output JSON path")
	if err := fs.Parse(args); err != nil {
		return err
	}

	type targetEntry struct {
		label string
		ir    *ir.KernelIR
	}
	var targets []targetEntry
	if *manifestPath != "" {
		raw, err := os.ReadFile(*manifestPath)
		if err != nil {
			return fmt.Errorf("read manifest: %w", err)
		}
		var specs []benchTargetSpec
		if err := json.Unmarshal(raw, &specs); err != nil {
			return fmt.Errorf("parse manifest: %w", err)
		}
		for _, sp := range specs {
			k, err := lifter.LiftKernelFromFile(sp.File, sp.Kernel)
			if err != nil {
				return fmt.Errorf("lift %s (%s): %w", sp.Label, sp.Kernel, err)
			}
			targets = append(targets, targetEntry{label: sp.Label, ir: k})
		}
	}
	// Always include multi-stage fused pipeline kernels alongside real lifted kernels to cover
	// realistic iterative repair workloads (6 to 32 barriers per fused mega-kernel).
	targets = append(targets,
		targetEntry{label: "fused_pipeline_8stage", ir: buildScaledPipelineKernel("fused_pipeline_8stage", 8)},
		targetEntry{label: "fused_pipeline_16stage", ir: buildScaledPipelineKernel("fused_pipeline_16stage", 16)},
		targetEntry{label: "fused_pipeline_24stage", ir: buildScaledPipelineKernel("fused_pipeline_24stage", 24)},
	)
	// Filter to targets with >= 2 barriers so single-barrier toggle trajectories are non-trivial.
	var validTargets []targetEntry
	for _, te := range targets {
		eng, err := dredhb.NewEngine(te.ir)
		if err == nil && len(eng.BarrierIDs()) >= 2 {
			validTargets = append(validTargets, te)
		}
	}
	if len(validTargets) == 0 {
		return fmt.Errorf("no targets with >= 2 barriers available for retract-bench")
	}

	rng := rand.New(rand.NewPCG(*seed, 0x9E3779B97F4A7C15))
	records := make([]trajectoryRecord, 0, *nTraj)
	totalGhost := 0
	allExact := true

	// Warmup pass (not timed) to settle Go allocator caches.
	{
		te := validTargets[0]
		eng, _ := dredhb.NewEngine(te.ir)
		bars := eng.BarrierIDs()
		_ = eng.RetractBarrier(bars[0])
		_ = eng.RestoreBarrier(bars[0])
		_, _ = dredhb.FromScratchRebuild(te.ir, eng.ActiveBarrierSet())
	}

	// Execute N independent trajectories, alternating DRed-first vs Rebuild-first to eliminate order bias.
	for tid := 0; tid < *nTraj; tid++ {
		te := validTargets[tid%len(validTargets)]
		baseEng, err := dredhb.NewEngine(te.ir)
		if err != nil {
			return err
		}
		bars := baseEng.BarrierIDs()
		rep0 := baseEng.Report()

		// Pre-generate deterministic sequence of barrier-toggle edits plus return-to-initial cleanup
		// so every timed repeat starts and ends from the exact same active barrier state.
		type editOp struct {
			barID     int
			retract   bool
			activeMap map[int]bool
		}
		simActive := baseEng.ActiveBarrierSet()
		ops := make([]editOp, 0, *editsPerTraj)
		halfEdits := *editsPerTraj / 2
		if halfEdits < 1 {
			halfEdits = 1
		}
		toggled := make([]int, 0, halfEdits)
		for ei := 0; ei < halfEdits; ei++ {
			b := bars[rng.IntN(len(bars))]
			retract := simActive[b]
			if retract {
				delete(simActive, b)
			} else {
				simActive[b] = true
			}
			snap := make(map[int]bool, len(simActive))
			for k, v := range simActive {
				snap[k] = v
			}
			ops = append(ops, editOp{barID: b, retract: retract, activeMap: snap})
			toggled = append(toggled, b)
		}
		// Reverse-toggle in reverse order to return cleanly to the initial state (exact 2*halfEdits trajectory).
		for ei := len(toggled) - 1; ei >= 0; ei-- {
			b := toggled[ei]
			retract := simActive[b]
			if retract {
				delete(simActive, b)
			} else {
				simActive[b] = true
			}
			snap := make(map[int]bool, len(simActive))
			for k, v := range simActive {
				snap[k] = v
			}
			ops = append(ops, editOp{barID: b, retract: retract, activeMap: snap})
		}

		// Adaptive minimum-window timing (>= 2 ms per measurement) eliminates sub-microsecond Windows timer quantization!
		const minWindow = 2 * time.Millisecond
		var dredPerTrajNs, rebuildPerTrajNs float64
		var deltaTotal int

		runDRed := func() float64 {
			eng, _ := dredhb.NewEngine(te.ir)
			iters := 0
			t0 := time.Now()
			for {
				for _, op := range ops {
					if op.retract {
						_ = eng.RetractBarrier(op.barID)
					} else {
						_ = eng.RestoreBarrier(op.barID)
					}
					if iters == 0 {
						deltaTotal += eng.LastDeltaChecked()
					}
				}
				iters++
				elapsed := time.Since(t0)
				if elapsed >= minWindow && iters >= 5 {
					return float64(elapsed.Nanoseconds()) / float64(iters)
				}
			}
		}

		runRebuild := func() float64 {
			iters := 0
			t0 := time.Now()
			for {
				for _, op := range ops {
					_, _ = dredhb.FromScratchRebuild(te.ir, op.activeMap)
				}
				iters++
				elapsed := time.Since(t0)
				if elapsed >= minWindow && iters >= 5 {
					return float64(elapsed.Nanoseconds()) / float64(iters)
				}
			}
		}

		if tid%2 == 0 {
			dredPerTrajNs = runDRed()
			rebuildPerTrajNs = runRebuild()
		} else {
			rebuildPerTrajNs = runRebuild()
			dredPerTrajNs = runDRed()
		}

		// Untimed exact parity & zero-ghost-edge verification on EVERY edit of EVERY trajectory!
		verifyEng, _ := dredhb.NewEngine(te.ir)
		ghosts := 0
		exact := true
		for _, op := range ops {
			if op.retract {
				_ = verifyEng.RetractBarrier(op.barID)
			} else {
				_ = verifyEng.RestoreBarrier(op.barID)
			}
			refEng, _ := dredhb.FromScratchRebuild(te.ir, op.activeMap)
			if !slices.Equal(verifyEng.UnorderedConflictIDs(), refEng.UnorderedConflictIDs()) {
				exact = false
			}
			for _, ed := range verifyEng.ActiveEdges() {
				if !op.activeMap[ed.BarID] {
					ghosts++
				}
			}
		}
		if ghosts > 0 {
			totalGhost += ghosts
		}
		if !exact {
			allExact = false
		}

		speedup := rebuildPerTrajNs / max(dredPerTrajNs, 1.0)
		records = append(records, trajectoryRecord{
			TrajectoryID:   tid,
			TargetLabel:    te.label,
			NumBarriers:    len(bars),
			NumConflicts:   len(rep0.Conflicts),
			NumEdits:       len(ops),
			DRedTotalNs:    int64(dredPerTrajNs + 0.5),
			RebuildTotalNs: int64(rebuildPerTrajNs + 0.5),
			DRedPerEditNs:  dredPerTrajNs / float64(len(ops)),
			RebuildPerEdNs: rebuildPerTrajNs / float64(len(ops)),
			SpeedupRatio:   speedup,
			TotalDelta:     deltaTotal,
			GhostEdges:     ghosts,
			ParityExact:    exact,
		})
	}

	return writeJSONOutput(*outPath, retractBenchOutput{
		Seed:         *seed,
		Trajectories: *nTraj,
		EditsPerTraj: *editsPerTraj,
		TotalGhost:   totalGhost,
		AllExact:     allExact,
		Records:      records,
	})
}

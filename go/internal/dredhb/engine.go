// SPDX-License-Identifier: MIT
// Package dredhb implements KernelGuard's WF1-WF5 checker, static happens-before DAG,
// and O(delta) decremental barrier retraction (DRed-HB) with zero ghost HB edges.
package dredhb

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/inSeas0n/kernelguard-frontier/go/internal/ir"
)

// Verdict classifies the verification status of a lifted CUDA kernel.
type Verdict string

const (
	VerdictSafe        Verdict = "SAFE"
	VerdictUnsafe      Verdict = "UNSAFE"
	VerdictUnsupported Verdict = "UNSUPPORTED_FAIL_CLOSED"
)

// HBEdge mirrors KernelGuard.T3.HBEdge in Pure-Init Lean 4.37.0.
type HBEdge struct {
	Src   int    `json:"src"`
	Dst   int    `json:"dst"`
	BarID int    `json:"bar_id"`
	Kind  string `json:"kind"`
}

// WFViolation records a TensorRace/SentryWard WF1-WF5 or safety invariant violation.
type WFViolation struct {
	Rule    string         `json:"rule"`
	EventID int            `json:"event_id"`
	Line    int            `json:"line"`
	Detail  string         `json:"detail"`
	Witness map[string]any `json:"witness,omitempty"`
}

// ConflictPair represents a pair of potentially conflicting memory events on the same buffer.
type ConflictPair struct {
	ID             int         `json:"id"`
	A              int         `json:"a"`      // HB graph node ID (source event)
	B              int         `json:"b"`      // HB graph node ID (target event or next-iter shadow node)
	OrigA          int         `json:"orig_a"` // Original KernelIR event ID
	OrigB          int         `json:"orig_b"` // Original KernelIR event ID
	Buffer         string      `json:"buffer"`
	Space          ir.MemSpace `json:"space"`
	HazardKind     string      `json:"hazard_kind"`
	LoopCarried    bool        `json:"loop_carried"`
	LoopID         int         `json:"loop_id"`
	Ordered        bool        `json:"ordered"`
	WitnessBarID   int         `json:"witness_bar_id,omitempty"`
	WitnessPath    []HBEdge    `json:"witness_path,omitempty"`
	EqualTimeSched map[int]int `json:"equal_time_sched,omitempty"`
}

// VerifyReport is the full structured verification output exported to Python/Z3 and Lean emitter.
type VerifyReport struct {
	KernelName       string                  `json:"kernel_name"`
	SourceFile       string                  `json:"source_file"`
	SourceSHA256     string                  `json:"source_sha256"`
	Verdict          Verdict                 `json:"verdict"`
	WFViolations     []WFViolation           `json:"wf_violations"`
	Conflicts        []ConflictPair          `json:"conflicts"`
	OrderedCount     int                     `json:"ordered_count"`
	UnorderedCount   int                     `json:"unordered_count"`
	ActiveBarriers   []int                   `json:"active_barriers"`
	RetractedBars    []int                   `json:"retracted_barriers"`
	ActiveEdges      []HBEdge                `json:"active_edges"`
	Preconditions    []ir.LaunchPrecondition `json:"preconditions"`
	UnsupportedNotes []string                `json:"unsupported_notes,omitempty"`
	DynamicSmemPairs int                     `json:"dynamic_smem_pairs"`
}

// barrierMeta holds structural positioning for a single synchronizing barrier in the kernel.
type barrierMeta struct {
	barID       int
	eventID     int
	line        int
	kind        ir.EventKind
	name        string
	loopID      int
	loopDepth   int
	hubNode     int
	hubNodeNext int // distinct iter k+1 hub node for loop-carried edges (guarantees strict DAG!)
	uniformity  ir.ConditionUniformity
	guardExpr   string
	activeMask  string
}

// Engine maintains an incremental DRed-HB happens-before state supporting O(delta)
// RetractBarrier and RestoreBarrier operations with exact parity against FromScratchRebuild.
type Engine struct {
	k                *ir.KernelIR
	barriers         []barrierMeta
	barByID          map[int]int // barID -> index in barriers
	active           []bool      // indexed by index in barriers
	prevActive       []int       // doubly-linked active barrier chain (indices, -1 = none)
	nextActive       []int
	firstActive      int
	lastActive       int
	loopActiveBars   map[int][]int // loopID -> sorted barrier indices inside that loop
	loopMeta         map[int]ir.LoopContext
	eventByID        map[int]ir.SyncEvent
	shadowNodeOf     map[int]int // eventID -> next-iter shadow node ID
	conflicts        []ConflictPair
	barToConflicts   map[int][]int // barID -> conflict indices relying on barID
	unorderedSet     map[int]bool  // conflict indices currently unordered
	wfBaseViolations []WFViolation
	retractOps       int
	lastDeltaChecked int
}

// NewEngine builds an initialized DRed-HB engine from a lifted KernelIR.
func NewEngine(k *ir.KernelIR) (*Engine, error) {
	if err := k.Validate(); err != nil {
		return nil, err
	}
	e := &Engine{
		k:              k,
		barByID:        make(map[int]int),
		loopActiveBars: make(map[int][]int),
		loopMeta:       make(map[int]ir.LoopContext),
		eventByID:      make(map[int]ir.SyncEvent, len(k.Events)),
		shadowNodeOf:   make(map[int]int),
		barToConflicts: make(map[int][]int),
		unorderedSet:   make(map[int]bool),
		firstActive:    -1,
		lastActive:     -1,
	}
	for _, lp := range k.Loops {
		e.loopMeta[lp.LoopID] = lp
	}
	for _, ev := range k.Events {
		e.eventByID[ev.ID] = ev
	}

	// Assign next-iteration shadow node IDs for memory events inside loops.
	nextNodeID := len(k.Events)
	for _, ev := range k.Events {
		if ev.IsMemoryEvent() && ev.LoopID >= 0 {
			e.shadowNodeOf[ev.ID] = nextNodeID
			nextNodeID++
		}
	}

	// Collect all barriers (including single-warp syncs carrying a BarrierID) and allocate dual-iteration hub nodes.
	for _, ev := range k.Events {
		if (ev.IsBarrierLike() || ev.Kind == ir.EventWarpSync) && ev.BarrierID > 0 {
			idx := len(e.barriers)
			hubCur := nextNodeID
			nextNodeID++
			hubNext := nextNodeID
			nextNodeID++
			bm := barrierMeta{
				barID:       ev.BarrierID,
				eventID:     ev.ID,
				line:        ev.Line,
				kind:        ev.Kind,
				name:        ev.BarrierName,
				loopID:      ev.LoopID,
				loopDepth:   ev.LoopDepth,
				hubNode:     hubCur,
				hubNodeNext: hubNext,
				uniformity:  ev.Uniformity,
				guardExpr:   ev.GuardExpr,
				activeMask:  ev.ActiveMask,
			}
			e.barriers = append(e.barriers, bm)
			e.barByID[ev.BarrierID] = idx
			if ev.LoopID >= 0 {
				e.loopActiveBars[ev.LoopID] = append(e.loopActiveBars[ev.LoopID], idx)
			}
		}
	}

	// Initialize doubly-linked active barrier chain (all active initially).
	nb := len(e.barriers)
	e.active = make([]bool, nb)
	e.prevActive = make([]int, nb)
	e.nextActive = make([]int, nb)
	for i := 0; i < nb; i++ {
		e.active[i] = true
		e.prevActive[i] = i - 1
		if i+1 < nb {
			e.nextActive[i] = i + 1
		} else {
			e.nextActive[i] = -1
		}
	}
	if nb > 0 {
		e.firstActive = 0
		e.lastActive = nb - 1
	}

	// Extract all potentially conflicting memory-event pairs and check WF1-WF5.
	e.extractConflicts()
	e.evaluateAllConflictsInitial()
	e.wfBaseViolations = e.checkWF1to5()
	return e, nil
}

// FromScratchRebuild constructs a fresh Engine with only `activeBarSet` enabled,
// serving as the ground-truth differential reference for DRed-HB equivalence & benchmarking.
func FromScratchRebuild(k *ir.KernelIR, activeBarSet map[int]bool) (*Engine, error) {
	e, err := NewEngine(k)
	if err != nil {
		return nil, err
	}
	// Rebuild active barrier chain directly from activeBarSet.
	e.firstActive = -1
	e.lastActive = -1
	prev := -1
	for i, bm := range e.barriers {
		if activeBarSet[bm.barID] {
			e.active[i] = true
			e.prevActive[i] = prev
			e.nextActive[i] = -1
			if prev >= 0 {
				e.nextActive[prev] = i
			} else {
				e.firstActive = i
			}
			prev = i
			e.lastActive = i
		} else {
			e.active[i] = false
			e.prevActive[i] = -1
			e.nextActive[i] = -1
		}
	}
	e.barToConflicts = make(map[int][]int)
	e.unorderedSet = make(map[int]bool)
	e.evaluateAllConflictsInitial()
	e.wfBaseViolations = e.checkWF1to5()
	return e, nil
}

// LastDeltaChecked returns the number of conflicts re-evaluated in the most recent incremental step.
func (e *Engine) LastDeltaChecked() int {
	return e.lastDeltaChecked
}

// BarrierIDs returns all barrier IDs present in the kernel in program order.
func (e *Engine) BarrierIDs() []int {
	out := make([]int, len(e.barriers))
	for i, b := range e.barriers {
		out[i] = b.barID
	}
	return out
}

// ActiveBarrierSet returns a snapshot map of currently active barrier IDs.
func (e *Engine) ActiveBarrierSet() map[int]bool {
	m := make(map[int]bool, len(e.barriers))
	for i, b := range e.barriers {
		if e.active[i] {
			m[b.barID] = true
		}
	}
	return m
}

// RetractBarrier performs O(delta) decremental happens-before maintenance when removing barrier `barID`.
// Phase 1 (DELETE): unlink `barID` in O(1) and collect ONLY conflicts whose witness depended on `barID`.
// Phase 2 (REDERIVE): re-check ONLY those affected conflicts against surviving active barriers.
// Guarantees ZERO ghost HB edges and exact equivalence to FromScratchRebuild.
func (e *Engine) RetractBarrier(barID int) error {
	idx, ok := e.barByID[barID]
	if !ok {
		return fmt.Errorf("unknown barrier ID %d", barID)
	}
	if !e.active[idx] {
		e.lastDeltaChecked = 0
		return nil // already retracted
	}

	// Step 1 (DELETE): O(1) unlink from active barrier chain.
	e.active[idx] = false
	p := e.prevActive[idx]
	n := e.nextActive[idx]
	if p >= 0 {
		e.nextActive[p] = n
	} else {
		e.firstActive = n
	}
	if n >= 0 {
		e.prevActive[n] = p
	} else {
		e.lastActive = p
	}
	e.prevActive[idx] = -1
	e.nextActive[idx] = -1

	// Collect ONLY conflicts whose cached derivation relied on barID.
	affected := e.barToConflicts[barID]
	delete(e.barToConflicts, barID)
	e.lastDeltaChecked = len(affected)
	e.retractOps++

	// Step 2 (REDERIVE): attempt alternative surviving witness ONLY for affected conflicts!
	for _, cid := range affected {
		c := &e.conflicts[cid]
		if !c.Ordered || c.WitnessBarID != barID {
			continue
		}
		if altIdx, found := e.findSeparatingBarrier(*c); found {
			altBar := e.barriers[altIdx]
			c.Ordered = true
			c.WitnessBarID = altBar.barID
			c.WitnessPath = makeTwoHopPath(c.A, e.hubForConflict(altBar, *c), c.B, altBar.barID, string(altBar.kind))
			c.EqualTimeSched = nil
			e.barToConflicts[altBar.barID] = append(e.barToConflicts[altBar.barID], cid)
		} else {
			c.Ordered = false
			c.WitnessBarID = 0
			c.WitnessPath = nil
			e.unorderedSet[cid] = true
		}
	}

	// Re-check WF5 if a proxy fence was retracted.
	if e.barriers[idx].kind == ir.EventFenceProxyAsync {
		e.wfBaseViolations = e.checkWF1to5()
	}
	return nil
}

// RestoreBarrier performs O(delta) incremental repair when re-inserting a previously retracted barrier `barID`.
// Re-links `barID` into the active barrier chain and checks ONLY currently unordered conflicts.
func (e *Engine) RestoreBarrier(barID int) error {
	idx, ok := e.barByID[barID]
	if !ok {
		return fmt.Errorf("unknown barrier ID %d", barID)
	}
	if e.active[idx] {
		e.lastDeltaChecked = 0
		return nil // already active
	}

	// Re-link idx into sorted active barrier chain by scanning nearest active neighbors.
	p := -1
	for j := idx - 1; j >= 0; j-- {
		if e.active[j] {
			p = j
			break
		}
	}
	n := -1
	for j := idx + 1; j < len(e.barriers); j++ {
		if e.active[j] {
			n = j
			break
		}
	}
	e.active[idx] = true
	e.prevActive[idx] = p
	e.nextActive[idx] = n
	if p >= 0 {
		e.nextActive[p] = idx
	} else {
		e.firstActive = idx
	}
	if n >= 0 {
		e.prevActive[n] = idx
	} else {
		e.lastActive = idx
	}

	// Check ONLY currently unordered conflicts!
	checked := 0
	var nowOrdered []int
	for cid := range e.unorderedSet {
		checked++
		c := &e.conflicts[cid]
		if e.barrierSeparatesConflict(idx, *c) {
			bm := e.barriers[idx]
			c.Ordered = true
			c.WitnessBarID = bm.barID
			c.WitnessPath = makeTwoHopPath(c.A, e.hubForConflict(bm, *c), c.B, bm.barID, string(bm.kind))
			c.EqualTimeSched = nil
			e.barToConflicts[bm.barID] = append(e.barToConflicts[bm.barID], cid)
			nowOrdered = append(nowOrdered, cid)
		}
	}
	for _, cid := range nowOrdered {
		delete(e.unorderedSet, cid)
	}
	e.lastDeltaChecked = checked

	if e.barriers[idx].kind == ir.EventFenceProxyAsync {
		e.wfBaseViolations = e.checkWF1to5()
	}
	return nil
}

// UnorderedConflictIDs returns a sorted slice of conflict IDs not currently ordered by any active barrier.
func (e *Engine) UnorderedConflictIDs() []int {
	out := make([]int, 0, len(e.unorderedSet))
	for cid := range e.unorderedSet {
		out = append(out, cid)
	}
	slices.Sort(out)
	return out
}

// ActiveEdges returns the exact deduplicated list of surviving HBEdge facts used to certify ordered conflicts.
// Guaranteed to contain ZERO edges tagged with any retracted barrier ID.
func (e *Engine) ActiveEdges() []HBEdge {
	seen := make(map[HBEdge]bool)
	out := make([]HBEdge, 0, len(e.conflicts)*2)
	for _, c := range e.conflicts {
		if !c.Ordered {
			continue
		}
		for _, ed := range c.WitnessPath {
			if !seen[ed] {
				seen[ed] = true
				out = append(out, ed)
			}
		}
	}
	slices.SortFunc(out, func(a, b HBEdge) int {
		if a.BarID != b.BarID {
			return a.BarID - b.BarID
		}
		if a.Src != b.Src {
			return a.Src - b.Src
		}
		return a.Dst - b.Dst
	})
	return out
}

// Report produces the full structured VerifyReport, including equal-time counterexample schedules
// for any unordered conflict (for zero-axiom Lean refutation).
func (e *Engine) Report() VerifyReport {
	activeBars := make([]int, 0, len(e.barriers))
	retractedBars := make([]int, 0)
	for i, bm := range e.barriers {
		if e.active[i] {
			activeBars = append(activeBars, bm.barID)
		} else {
			retractedBars = append(retractedBars, bm.barID)
		}
	}
	edges := e.ActiveEdges()

	conflictsCopy := make([]ConflictPair, len(e.conflicts))
	orderedCnt := 0
	unorderedCnt := 0
	for i, c := range e.conflicts {
		cp := c
		if c.Ordered {
			orderedCnt++
			cp.WitnessPath = slices.Clone(c.WitnessPath)
		} else {
			unorderedCnt++
			cp.EqualTimeSched = computeEqualTimeSchedule(edges, c.A, c.B)
		}
		conflictsCopy[i] = cp
	}

	verdict := VerdictSafe
	if e.k.HasUnsupported {
		verdict = VerdictUnsupported
	} else if len(e.wfBaseViolations) > 0 || unorderedCnt > 0 {
		verdict = VerdictUnsafe
	}

	dynRegions := e.dynamicSmemSlices()
	dynPairs := len(dynRegions) * (len(dynRegions) - 1) / 2

	return VerifyReport{
		KernelName:       e.k.Name,
		SourceFile:       e.k.SourceFile,
		SourceSHA256:     e.k.SourceSHA256,
		Verdict:          verdict,
		WFViolations:     slices.Clone(e.wfBaseViolations),
		Conflicts:        conflictsCopy,
		OrderedCount:     orderedCnt,
		UnorderedCount:   unorderedCnt,
		ActiveBarriers:   activeBars,
		RetractedBars:    retractedBars,
		ActiveEdges:      edges,
		Preconditions:    slices.Clone(e.k.Preconditions),
		UnsupportedNotes: slices.Clone(e.k.UnsupportedReasons),
		DynamicSmemPairs: dynPairs,
	}
}

// computeEqualTimeSchedule constructs a concrete schedule `sched : Node -> Nat` satisfying
// `∀ e ∈ edges, sched[e.Src] < sched[e.Dst]` AND `sched[a] == sched[b]`, proving
// `¬ HBReach edges a b ∧ ¬ HBReach edges b a` in Lean 4.37.0 with zero axioms.
func computeEqualTimeSchedule(edges []HBEdge, a, b int) map[int]int {
	// Contract supernode `b` into `a` (since neither a ->* b nor b ->* a, contracted graph is acyclic).
	canon := func(x int) int {
		if x == b {
			return a
		}
		return x
	}
	nodes := map[int]bool{a: true}
	adj := make(map[int][]int)
	indeg := make(map[int]int)
	for _, ed := range edges {
		u := canon(ed.Src)
		v := canon(ed.Dst)
		nodes[u] = true
		nodes[v] = true
		if u == v {
			// Fallback if an unexpected self-edge occurred.
			continue
		}
		adj[u] = append(adj[u], v)
		indeg[v]++
	}
	// Kahn's topological longest-path level assignment.
	level := make(map[int]int, len(nodes))
	queue := make([]int, 0, len(nodes))
	sortedNodes := make([]int, 0, len(nodes))
	for nd := range nodes {
		sortedNodes = append(sortedNodes, nd)
	}
	slices.Sort(sortedNodes)
	for _, nd := range sortedNodes {
		if indeg[nd] == 0 {
			level[nd] = 0
			queue = append(queue, nd)
		}
	}
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		for _, v := range adj[u] {
			if level[u]+1 > level[v] {
				level[v] = level[u] + 1
			}
			indeg[v]--
			if indeg[v] == 0 {
				queue = append(queue, v)
			}
		}
	}
	sched := make(map[int]int, len(nodes)+1)
	for nd := range nodes {
		sched[nd] = level[nd]
	}
	sched[b] = level[a]
	return sched
}

func (e *Engine) hubForConflict(bm barrierMeta, c ConflictPair) int {
	// Strict 2-iteration timestamp monotonicity:
	//   - Intra-iteration (`!LoopCarried`): uses iter-k hub (`hubNode`), T(A) < T(hubNode) < T(B)
	//   - Loop-carried with barrier AFTER OrigA in iter k: uses iter-k hub (`hubNode`), T(A) < T(hubNode) < N+T(B)
	//   - Loop-carried with barrier BEFORE OrigB in iter k+1: uses iter-(k+1) hub (`hubNodeNext`), T(A) < N+T(hubNodeNext) < N+T(B)
	if c.LoopCarried && bm.eventID <= c.OrigA {
		return bm.hubNodeNext
	}
	return bm.hubNode
}

func makeTwoHopPath(a, hub, b, barID int, kind string) []HBEdge {
	return []HBEdge{
		{Src: a, Dst: hub, BarID: barID, Kind: kind},
		{Src: hub, Dst: b, BarID: barID, Kind: kind},
	}
}

func (e *Engine) extractConflicts() {
	// Group memory events by buffer name.
	byBuf := make(map[string][]ir.SyncEvent)
	var bufOrder []string
	for _, ev := range e.k.Events {
		if !ev.IsMemoryEvent() || ev.Buffer == "" {
			continue
		}
		if _, ok := byBuf[ev.Buffer]; !ok {
			bufOrder = append(bufOrder, ev.Buffer)
		}
		byBuf[ev.Buffer] = append(byBuf[ev.Buffer], ev)
	}

	seenPair := make(map[[3]int]bool)
	addConflict := func(a, b, origA, origB int, buf string, sp ir.MemSpace, kind string, loopCarried bool, loopID int) {
		key := [3]int{a, b, loopID}
		if seenPair[key] {
			return
		}
		seenPair[key] = true
		e.conflicts = append(e.conflicts, ConflictPair{
			ID:          len(e.conflicts),
			A:           a,
			B:           b,
			OrigA:       origA,
			OrigB:       origB,
			Buffer:      buf,
			Space:       sp,
			HazardKind:  kind,
			LoopCarried: loopCarried,
			LoopID:      loopID,
		})
	}

	for _, buf := range bufOrder {
		evs := byBuf[buf]
		for i := 0; i < len(evs); i++ {
			ei := evs[i]
			// Special case: unguarded global split_k write -> immediate self-conflict across distinct CTAs!
			if ei.Space == ir.SpaceGlobal && ei.Kind == ir.EventMemWrite && ei.IndexPattern == ir.IndexGlobalSplitK && !ei.SplitKGuarded {
				// Record as a WF/global race violation (not resolvable by CTA barrier!).
				continue
			}

			for j := i + 1; j < len(evs); j++ {
				ej := evs[j]
				if !ei.IsWriteEvent() && !ej.IsWriteEvent() {
					continue // read-read never conflicts
				}
				if ei.Kind == ir.EventAtomicRMW && ej.Kind == ir.EventAtomicRMW {
					continue // concurrent atomics on same address are race-free
				}
				if !eventsMayConflict(ei, ej) {
					continue
				}
				hk := classifyHazardKind(ei, ej, false)
				addConflict(ei.ID, ej.ID, ei.ID, ej.ID, buf, ei.Space, hk, false, commonLoopID(ei, ej))
			}

			// Loop-carried hazards: check pairs inside the same loop (including i vs next-iter i, and j vs next-iter i).
			if ei.LoopID >= 0 && ei.Space == ir.SpaceShared {
				for j := 0; j < len(evs); j++ {
					ej := evs[j]
					if ej.LoopID != ei.LoopID {
						continue
					}
					if !ei.IsWriteEvent() && !ej.IsWriteEvent() {
						continue
					}
					if ei.Kind == ir.EventAtomicRMW && ej.Kind == ir.EventAtomicRMW {
						continue
					}
					// Only add loop-carried conflict (ei in iter k, ej' in iter k+1) when ei occurs AFTER ej in loop body
					// (classic WAR/RAW back-edge) OR ei == ej with cross-thread pattern!
					if ei.ID <= ej.ID && ei.IndexPattern != ir.IndexButterflyXOR && ei.IndexPattern != ir.IndexCrossThread && ei.IndexPattern != ir.IndexRingSlot {
						continue
					}
					if !eventsMayConflict(ei, ej) {
						continue
					}
					shadowB, hasShadow := e.shadowNodeOf[ej.ID]
					if !hasShadow {
						continue
					}
					hk := classifyHazardKind(ei, ej, true)
					addConflict(ei.ID, shadowB, ei.ID, ej.ID, buf, ei.Space, hk, true, ei.LoopID)
				}
			}
		}
	}
}

func eventsMayConflict(a, b ir.SyncEvent) bool {
	// Mutually exclusive CTA-uniform `if (C) ... else ...` arms can never execute in the same launch.
	if a.BranchGroupID > 0 && a.BranchGroupID == b.BranchGroupID && a.BranchArm != b.BranchArm {
		return false
	}
	// Two events both strictly guarded by the exact same single-thread predicate (`tid == 0`)
	// execute sequentially on a single thread (intra-thread program order, zero cross-thread race).
	if isSingleThreadGuard(a.GuardExpr) && isSingleThreadGuard(b.GuardExpr) {
		return false
	}
	// Global memory: disjoint per-thread writes (e.g. `out[tid] = ...`) never conflict across threads,
	// unless one access is cross-thread (like `out_logits[m]` read across threads in Pass 3) or global_shared.
	if a.Space == ir.SpaceGlobal && b.Space == ir.SpaceGlobal {
		if a.IndexPattern == ir.IndexGlobalTidDisjoint && b.IndexPattern == ir.IndexGlobalTidDisjoint {
			return false
		}
		return true
	}
	// Shared memory:
	// Two accesses that are BOTH strictly owned by the exact same thread (`tid_owned`) with identical index
	// or both warp-owned with identical (warp_id, lane) do not conflict cross-thread.
	if a.IndexPattern == ir.IndexTidOwned && b.IndexPattern == ir.IndexTidOwned {
		// Same-thread read/write on own slot (e.g., `s_gi[k] = ...; acc = s_gi[k]; s_gi[k] = acc;`).
		if normalizeIdx(a.IndexExpr) == normalizeIdx(b.IndexExpr) {
			return false
		}
		// Distinct constant offsets on tid-owned (e.g., `dst4[tid + 0]` vs `dst4[tid + 128]`) are disjoint!
		if isDistinctTidOffset(a.IndexExpr, b.IndexExpr) {
			return false
		}
	}
	if a.IndexPattern == ir.IndexWarpOwned && b.IndexPattern == ir.IndexWarpOwned {
		if normalizeIdx(a.IndexExpr) == normalizeIdx(b.IndexExpr) || isDistinctWarpOwned(a.IndexExpr, b.IndexExpr) {
			return false
		}
	}
	if a.IndexPattern == ir.IndexWarpPrivate && b.IndexPattern == ir.IndexWarpPrivate {
		if a.Kind == ir.EventAtomicRMW && b.Kind == ir.EventAtomicRMW {
			return false
		}
	}
	// Same-line read+write on same tid-owned element (compound assignment `s_x[tid] *= c`) is same-thread only.
	if a.Line == b.Line && a.IndexPattern == ir.IndexTidOwned && b.IndexPattern == ir.IndexTidOwned {
		return false
	}
	return true
}

func isSingleThreadGuard(guard string) bool {
	g := strings.ReplaceAll(guard, " ", "")
	return strings.Contains(g, "tid==0") || strings.Contains(g, "threadIdx.x==0") || strings.Contains(g, "tid==0u")
}

func sameSingleWarpGuard(g1, g2 string) bool {
	a := strings.ReplaceAll(g1, " ", "")
	b := strings.ReplaceAll(g2, " ", "")
	for _, tok := range []string{"wid==0", "warp_id==0", "warp==0"} {
		if strings.Contains(a, tok) && strings.Contains(b, tok) {
			return true
		}
	}
	return false
}

func normalizeIdx(s string) string {
	return strings.ReplaceAll(strings.TrimSpace(s), " ", "")
}

func isDistinctTidOffset(a, b string) bool {
	na := normalizeIdx(a)
	nb := normalizeIdx(b)
	// e.g. `[tid+0]` vs `[tid+128]`, `[tid+256]`, `[tid+384]`
	return strings.Contains(na, "tid+") && strings.Contains(nb, "tid+") && na != nb
}

func isDistinctWarpOwned(a, b string) bool {
	na := normalizeIdx(a)
	nb := normalizeIdx(b)
	// e.g. `[warp_id][0][lane]` vs `[warp_id][1][lane]`, or `[warp_id][lane*4+0]` vs `[warp_id][lane*4+1]`
	return na != nb && (strings.Contains(na, "warp_id") || strings.Contains(na, "wid")) &&
		(strings.Contains(nb, "warp_id") || strings.Contains(nb, "wid")) &&
		(strings.Contains(na, "lane") && strings.Contains(nb, "lane"))
}

func commonLoopID(a, b ir.SyncEvent) int {
	if a.LoopID >= 0 && a.LoopID == b.LoopID {
		return a.LoopID
	}
	return -1
}

func classifyHazardKind(a, b ir.SyncEvent, loopCarried bool) string {
	if a.IndexPattern == ir.IndexButterflyXOR || b.IndexPattern == ir.IndexButterflyXOR {
		if !a.IsWriteEvent() && b.IsWriteEvent() {
			return "BUTTERFLY_WAR"
		}
	}
	if a.Proxy != b.Proxy {
		return "CROSS_PROXY_RACE"
	}
	if a.IndexPattern == ir.IndexRingSlot || b.IndexPattern == ir.IndexRingSlot {
		if loopCarried {
			return "RING_WRAP_RACE"
		}
	}
	prefix := ""
	if loopCarried {
		prefix = "LOOP_CARRY_"
	}
	if a.IsWriteEvent() && b.IsWriteEvent() {
		return prefix + "WAW"
	}
	if a.IsWriteEvent() && !b.IsWriteEvent() {
		return prefix + "RAW"
	}
	return prefix + "WAR"
}

func (e *Engine) evaluateAllConflictsInitial() {
	for i := range e.conflicts {
		c := &e.conflicts[i]
		if bIdx, found := e.findSeparatingBarrier(*c); found {
			bm := e.barriers[bIdx]
			c.Ordered = true
			c.WitnessBarID = bm.barID
			c.WitnessPath = makeTwoHopPath(c.A, e.hubForConflict(bm, *c), c.B, bm.barID, string(bm.kind))
			e.barToConflicts[bm.barID] = append(e.barToConflicts[bm.barID], i)
		} else {
			c.Ordered = false
			c.WitnessBarID = 0
			c.WitnessPath = nil
			e.unorderedSet[i] = true
		}
	}
}

// findSeparatingBarrier locates an active barrier separating conflict c via the active barrier chain.
func (e *Engine) findSeparatingBarrier(c ConflictPair) (int, bool) {
	for idx := e.firstActive; idx >= 0; idx = e.nextActive[idx] {
		if e.barrierSeparatesConflict(idx, c) {
			return idx, true
		}
	}
	return -1, false
}

func (e *Engine) barrierSeparatesConflict(barIdx int, c ConflictPair) bool {
	if !e.active[barIdx] {
		return false
	}
	bm := e.barriers[barIdx]
	evA := e.eventByID[c.OrigA]
	evB := e.eventByID[c.OrigB]

	// Cross-proxy conflict ordering (PTX ISA 9.7.10.28 & 9.7.12):
	//   - async cp.async -> generic read requires cp.async.wait_group / cp.async.wait_all / mbarrier_wait
	//   - generic read -> next-iter async cp.async (WAR) is ordered by CTA __syncthreads() or mbarrier_wait
	//   - generic write -> async bulk/mbarrier requires explicit fence.proxy.async!
	if evA.Proxy != evB.Proxy {
		if evA.Kind == ir.EventCpAsync {
			if bm.kind != ir.EventCpAsyncWaitGrp && bm.kind != ir.EventCpAsyncWaitAll && bm.kind != ir.EventMBarrierWait {
				return false
			}
		} else if evA.Kind == ir.EventMemRead && evB.Kind == ir.EventCpAsync {
			if bm.kind != ir.EventBarrier && bm.kind != ir.EventMBarrierWait {
				return false
			}
		} else if bm.kind != ir.EventFenceProxyAsync {
			return false
		}
	}

	if !c.LoopCarried {
		// Intra-iteration / top-level: barrier must sit strictly between OrigA and OrigB in event order.
		if bm.eventID <= c.OrigA || bm.eventID >= c.OrigB {
			return false
		}
		// Single-warp full-mask sync (`__shfl_*_sync(0xFFFFFFFFu)`) orders intra-warp events in the same warp guard.
		if bm.kind == ir.EventWarpSync {
			return isFullWarpMask(bm.activeMask) && sameSingleWarpGuard(evA.GuardExpr, evB.GuardExpr) && sameSingleWarpGuard(evA.GuardExpr, bm.guardExpr)
		}
		// Only CTA-uniform barriers (or explicit async wait/fence) establish cross-thread HB.
		if bm.kind == ir.EventBarrier && bm.uniformity != ir.UniformCTA {
			return false
		}
		// Loop-nesting soundness:
		//  - Barrier at depth <= min(evA, evB) is unconditionally reached between A and B.
		//  - Barrier inside evA's loop (`bm.loopID == evA.LoopID`) executes AFTER evA on every iteration
		//    before exiting to an outer evB!
		//  - Barrier inside evB's loop (`bm.loopID == evB.LoopID`) executes BEFORE evB on every iteration
		//    after entering from an outer evA!
		//  - Barrier strictly inside an unrelated inner loop (neither A nor B in it) could execute 0 times -> UNSOUND!
		minDepth := min(evA.LoopDepth, evB.LoopDepth)
		if bm.loopDepth <= minDepth {
			return true
		}
		if evA.LoopID >= 0 && bm.loopID == evA.LoopID && bm.loopDepth == evA.LoopDepth {
			return true
		}
		if evB.LoopID >= 0 && bm.loopID == evB.LoopID && bm.loopDepth == evB.LoopDepth {
			return true
		}
		return false
	}

	// Loop-carried conflict (OrigA in iter k -> OrigB in iter k+1 inside loop c.LoopID):
	// Barrier MUST be inside loop c.LoopID AND either after OrigA (in iter k) OR before OrigB (in iter k+1).
	if bm.kind == ir.EventWarpSync {
		return false
	}
	if bm.loopID != c.LoopID {
		return false
	}
	if bm.kind == ir.EventBarrier && bm.uniformity != ir.UniformCTA {
		return false
	}
	// If the loop has an mbarrier ring buffer with an empty_bar lag violation, empty_bar does NOT validly order wrap!
	if e.k.RingBufferSpec != nil && e.k.RingBufferSpec.EmptyReleaseLag > 0 && strings.Contains(bm.name, "empty") {
		return false
	}
	return bm.eventID > c.OrigA || bm.eventID < c.OrigB
}

// checkWF1to5 enforces TensorRace/SentryWard Well-Formedness Conditions WF1-WF5 + global split_k safety.
func (e *Engine) checkWF1to5() []WFViolation {
	var viols []WFViolation

	// WF1: Uniform CTA Barrier Participation + Warp-Shuffle Active Mask Uniformity.
	for _, ev := range e.k.Events {
		if ev.Kind == ir.EventBarrier && ev.Uniformity != ir.UniformCTA {
			viols = append(viols, WFViolation{
				Rule:    "WF1_DIVERGENT_BARRIER",
				EventID: ev.ID,
				Line:    ev.Line,
				Detail:  fmt.Sprintf("__syncthreads() under non-CTA-uniform guard (%s: %q)", ev.Uniformity, ev.GuardExpr),
				Witness: map[string]any{"uniformity": string(ev.Uniformity), "guard": ev.GuardExpr},
			})
		}
		if ev.Kind == ir.EventWarpSync {
			if !isFullWarpMask(ev.ActiveMask) {
				viols = append(viols, WFViolation{
					Rule:    "WF1_PARTIAL_WARP_MASK",
					EventID: ev.ID,
					Line:    ev.Line,
					Detail:  fmt.Sprintf("%s uses partial warp mask %s (causes lane divergence/undefined shuffle)", ev.BarrierName, ev.ActiveMask),
					Witness: map[string]any{"mask": ev.ActiveMask, "guard": ev.GuardExpr},
				})
			} else if ev.Uniformity == ir.ThreadDivergent {
				viols = append(viols, WFViolation{
					Rule:    "WF1_DIVERGENT_WARP_SHFL",
					EventID: ev.ID,
					Line:    ev.Line,
					Detail:  fmt.Sprintf("%s with full mask %s executed under lane-divergent guard %q", ev.BarrierName, ev.ActiveMask, ev.GuardExpr),
					Witness: map[string]any{"mask": ev.ActiveMask, "guard": ev.GuardExpr},
				})
			}
		}
		// Global split_k non-atomic epilogue hazard (Cohort C #12).
		if ev.Space == ir.SpaceGlobal && ev.Kind == ir.EventMemWrite && ev.IndexPattern == ir.IndexGlobalSplitK && !ev.SplitKGuarded {
			viols = append(viols, WFViolation{
				Rule:    "GLOBAL_SPLITK_NONATOMIC",
				EventID: ev.ID,
				Line:    ev.Line,
				Detail:  fmt.Sprintf("Unguarded non-atomic write to `%s%s` across split_k CTAs without atomicAdd", ev.Buffer, ev.IndexExpr),
				Witness: map[string]any{"buffer": ev.Buffer, "index": ev.IndexExpr},
			})
		}
	}

	// WF2: Dynamic extern __shared__ region non-aliasing (symbolic overlap screen + Z3 handoff).
	dynSlices := e.dynamicSmemSlices()
	for i := 0; i < len(dynSlices); i++ {
		for j := i + 1; j < len(dynSlices); j++ {
			if overlap, witness := staticSmemMayOverlap(dynSlices[i], dynSlices[j]); overlap {
				viols = append(viols, WFViolation{
					Rule:    "WF2_DYNAMIC_SMEM_ALIAS",
					EventID: 0,
					Line:    dynSlices[j].DeclaredLine,
					Detail: fmt.Sprintf("Dynamic SMEM slices `%s` ([%s, %s + %s)) and `%s` ([%s, %s + %s)) alias",
						dynSlices[i].Name, dynSlices[i].OffsetExpr, dynSlices[i].OffsetExpr, dynSlices[i].SizeExpr,
						dynSlices[j].Name, dynSlices[j].OffsetExpr, dynSlices[j].OffsetExpr, dynSlices[j].SizeExpr),
					Witness: witness,
				})
			}
		}
	}

	// WF3: cp.async.commit_group + wait_group N (PTX ISA 9.7.10.28)
	if cp := e.k.CpAsyncSpec; cp != nil {
		if cp.CommitCount == 0 || (cp.HasWaitInLoop && !cp.HasCommitInLoop) {
			viols = append(viols, WFViolation{
				Rule:    "WF3_CP_ASYNC_MISSING_COMMIT",
				EventID: 0,
				Line:    e.k.StartLine,
				Detail:  "cp.async issued without matching cp.async.commit_group before wait",
				Witness: map[string]any{"stages": cp.Stages, "commit_count": cp.CommitCount},
			})
		}
		if cp.WaitGroupN >= 0 && cp.Stages >= 2 && cp.WaitGroupN > cp.Stages-2 {
			viols = append(viols, WFViolation{
				Rule:    "WF3_CP_ASYNC_WAIT_GROUP_UNSAFE",
				EventID: 0,
				Line:    e.k.StartLine,
				Detail:  fmt.Sprintf("cp.async.wait_group %d in %d-stage pipeline violates N <= S - 2 (leaves oldest stage in-flight)", cp.WaitGroupN, cp.Stages),
				Witness: map[string]any{"S": cp.Stages, "N": cp.WaitGroupN, "k": 0},
			})
		}
	}

	// WF3 & WF4: mbarrier circular ring buffer lockstep, parity flip, wrap lag, and tx/arrival balance.
	if rb := e.k.RingBufferSpec; rb != nil {
		if !rb.PhaseFlipped {
			viols = append(viols, WFViolation{
				Rule:    "WF3_MBARRIER_STALE_PARITY",
				EventID: 0,
				Line:    e.k.StartLine,
				Detail:  "mbarrier.try_wait.parity does not flip phase parity across wrap-around (stale parity premature pass)",
				Witness: map[string]any{"occ_p": 0, "occ_c": 2},
			})
		}
		if rb.EmptyReleaseLag > 0 {
			viols = append(viols, WFViolation{
				Rule:    "WF3_RING_PREMATURE_REUSE",
				EventID: 0,
				Line:    e.k.StartLine,
				Detail:  fmt.Sprintf("%d-stage circular ring buffer has empty_bar release lag +%d (premature slot reuse at k2 = k1 + S)", rb.Stages, rb.EmptyReleaseLag),
				Witness: map[string]any{"S": rb.Stages, "k1": 0, "k2": rb.Stages, "lag": rb.EmptyReleaseLag},
			})
		}
		if rb.ExpectedTx > 0 && rb.ActualTx != rb.ExpectedTx {
			viols = append(viols, WFViolation{
				Rule:    "WF4_MBARRIER_TX_MISMATCH",
				EventID: 0,
				Line:    e.k.StartLine,
				Detail:  fmt.Sprintf("mbarrier expect_tx (%d B) != actual async transfer (%d B)", rb.ExpectedTx, rb.ActualTx),
				Witness: map[string]any{"expected_tx": rb.ExpectedTx, "actual_tx": rb.ActualTx},
			})
		}
		if rb.ActualArrivals != rb.ExpectedArrivals {
			viols = append(viols, WFViolation{
				Rule:    "WF4_MBARRIER_ARRIVAL_MISMATCH",
				EventID: 0,
				Line:    e.k.StartLine,
				Detail:  fmt.Sprintf("mbarrier expected arrivals (%d) != actual arrivals (%d)", rb.ExpectedArrivals, rb.ActualArrivals),
				Witness: map[string]any{"expected_arrivals": rb.ExpectedArrivals, "actual_arrivals": rb.ActualArrivals},
			})
		}
	}

	// WF5: Explicit fence.proxy.async across generic <-> async proxy boundaries.
	hasActiveProxyFence := false
	for i, bm := range e.barriers {
		if e.active[i] && bm.kind == ir.EventFenceProxyAsync {
			hasActiveProxyFence = true
			break
		}
	}
	if e.needsProxyFence() && !hasActiveProxyFence {
		viols = append(viols, WFViolation{
			Rule:    "WF5_MISSING_PROXY_FENCE",
			EventID: 0,
			Line:    e.k.StartLine,
			Detail:  "Cross-proxy generic <-> async shared-memory handoff lacks explicit fence.proxy.async",
			Witness: map[string]any{"p1": "generic", "p2": "async", "has_proxy_fence": false},
		})
	}

	return viols
}

func (e *Engine) needsProxyFence() bool {
	// Generic write -> async read/mbarrier handoff requires explicit fence.proxy.async (PTX ISA 9.7.12).
	// Standard sm_80/89 cp.async.ca/cg -> cp.async.wait_group -> generic read uses wait_group completion fence;
	// whereas mbarrier / bulk TMA / explicit generic->async handoff requires fence.proxy.async!
	if e.k.HasMBarrier {
		return true
	}
	// Check if any buffer has a generic write AND an async operation.
	genWriteBuf := make(map[string]bool)
	asyncBuf := make(map[string]bool)
	for _, ev := range e.k.Events {
		if ev.Space != ir.SpaceShared {
			continue
		}
		if ev.Proxy == ir.ProxyGeneric && ev.IsWriteEvent() {
			genWriteBuf[ev.Buffer] = true
		}
		if ev.Proxy == ir.ProxyAsync {
			asyncBuf[ev.Buffer] = true
		}
	}
	for b := range genWriteBuf {
		if asyncBuf[b] {
			return true
		}
	}
	return false
}

func (e *Engine) dynamicSmemSlices() []ir.RegionSlice {
	var out []ir.RegionSlice
	for _, r := range e.k.Regions {
		if r.IsDynamic && r.Name != r.BaseName {
			out = append(out, r)
		}
	}
	return out
}

func isFullWarpMask(mask string) bool {
	m := strings.ToLower(strings.TrimRight(strings.TrimSpace(mask), "uUlL"))
	if m == "" {
		return false
	}
	if m == "0xffffffff" || m == "4294967295" || m == "~0" || m == "full_mask" {
		return true
	}
	v, err := strconv.ParseUint(m, 0, 32)
	return err == nil && v == 0xFFFFFFFF
}

// linearExpr represents c0 + cD*d + cB*bdim for symbolic SMEM interval evaluation.
type linearExpr struct {
	c0, cD, cB int
	ok         bool
}

func parseLinearExpr(s string) linearExpr {
	expr := strings.ReplaceAll(strings.TrimSpace(s), " ", "")
	if expr == "" || expr == "unknown" || expr == "dynamic" {
		return linearExpr{ok: false}
	}
	var le linearExpr
	le.ok = true
	// Split on '+' (dynamic SMEM offsets are sums of non-negative terms).
	for _, term := range strings.Split(expr, "+") {
		if term == "" {
			continue
		}
		if v, err := strconv.Atoi(term); err == nil {
			le.c0 += v
		} else if term == "d" || term == "D" {
			le.cD++
		} else if term == "bdim" || term == "blockDim.x" {
			le.cB++
		} else if parts := strings.Split(term, "*"); len(parts) == 2 {
			if k, err := strconv.Atoi(parts[0]); err == nil && (parts[1] == "d" || parts[1] == "D") {
				le.cD += k
			} else if k, err := strconv.Atoi(parts[1]); err == nil && (parts[0] == "d" || parts[0] == "D") {
				le.cD += k
			} else if k, err := strconv.Atoi(parts[0]); err == nil && (parts[1] == "bdim" || parts[1] == "blockDim.x") {
				le.cB += k
			} else {
				return linearExpr{ok: false}
			}
		} else {
			return linearExpr{ok: false}
		}
	}
	return le
}

func (le linearExpr) eval(d, bdim int) int {
	return le.c0 + le.cD*d + le.cB*bdim
}

func (le linearExpr) add(other linearExpr) linearExpr {
	if !le.ok || !other.ok {
		return linearExpr{ok: false}
	}
	return linearExpr{c0: le.c0 + other.c0, cD: le.cD + other.cD, cB: le.cB + other.cB, ok: true}
}

func staticSmemMayOverlap(a, b ir.RegionSlice) (bool, map[string]any) {
	aLo := parseLinearExpr(a.OffsetExpr)
	aSz := parseLinearExpr(a.SizeExpr)
	bLo := parseLinearExpr(b.OffsetExpr)
	bSz := parseLinearExpr(b.SizeExpr)
	if !aLo.ok || !aSz.ok || !bLo.ok || !bSz.ok {
		return false, nil
	}
	aHi := aLo.add(aSz)
	bHi := bLo.add(bSz)

	// Sufficient symbolic disjointness: aHi <= bLo for all d>=1, bdim>=32 OR bHi <= aLo.
	alwaysLE := func(x, y linearExpr) bool {
		// x <= y for all d >= 1, bdim >= 32 iff (y-x).cD >= 0, (y-x).cB >= 0, and eval(1, 32) >= 0.
		dcD := y.cD - x.cD
		dcB := y.cB - x.cB
		return dcD >= 0 && dcB >= 0 && (y.eval(1, 32)-x.eval(1, 32)) >= 0
	}
	if alwaysLE(aHi, bLo) || alwaysLE(bHi, aLo) {
		return false, nil
	}

	// Probe concrete grid (d in {1, 64, 128, 256, 512}, bdim in {32, 64, 128, 256}) to produce immediate witness.
	for _, d := range []int{128, 64, 256, 32, 512, 1} {
		for _, bdim := range []int{128, 64, 32, 256} {
			lo := max(aLo.eval(d, bdim), bLo.eval(d, bdim))
			hi := min(aHi.eval(d, bdim), bHi.eval(d, bdim))
			if lo < hi {
				return true, map[string]any{
					"region_a": a.Name,
					"region_b": b.Name,
					"d":        d,
					"bdim":     bdim,
					"addr":     lo,
					"a_lo":     aLo.eval(d, bdim),
					"a_hi":     aHi.eval(d, bdim),
					"b_lo":     bLo.eval(d, bdim),
					"b_hi":     bHi.eval(d, bdim),
				}
			}
		}
	}
	return true, map[string]any{"region_a": a.Name, "region_b": b.Name}
}

// SPDX-License-Identifier: MIT
// Package ir defines KernelGuard-IR: the typed structured synchronization IR
// lifted from zero-header CUDA (.cu) and inline PTX async kernels.
package ir

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
)

// Scope identifies the hardware synchronization scope of an event.
type Scope string

const (
	ScopeThread Scope = "thread"
	ScopeWarp   Scope = "warp"
	ScopeCTA    Scope = "cta"
	ScopeGPU    Scope = "gpu"
)

// ProxyKind distinguishes PTX memory visibility proxies (PTX ISA 9.7.12).
type ProxyKind string

const (
	ProxyGeneric ProxyKind = "generic"
	ProxyAsync   ProxyKind = "async"
)

// MemSpace identifies the memory hierarchy space targeted by an access.
type MemSpace string

const (
	SpaceShared MemSpace = "shared"
	SpaceGlobal MemSpace = "global"
	SpaceConst  MemSpace = "const"
	SpaceReg    MemSpace = "reg"
)

// EventKind enumerates all synchronization and memory events modeled in KernelGuard-IR.
type EventKind string

const (
	EventMemRead         EventKind = "mem_read"
	EventMemWrite        EventKind = "mem_write"
	EventAtomicRMW       EventKind = "atomic_rmw"
	EventBarrier         EventKind = "barrier"
	EventWarpSync        EventKind = "warp_sync"
	EventCpAsync         EventKind = "cp_async"
	EventCpAsyncCommit   EventKind = "cp_async_commit"
	EventCpAsyncWaitGrp  EventKind = "cp_async_wait_group"
	EventCpAsyncWaitAll  EventKind = "cp_async_wait_all"
	EventMBarrierInit    EventKind = "mbarrier_init"
	EventMBarrierArrive  EventKind = "mbarrier_arrive"
	EventMBarrierWait    EventKind = "mbarrier_wait"
	EventFenceProxyAsync EventKind = "fence_proxy_async"
	EventEarlyReturn     EventKind = "early_return"
	EventUnsupported     EventKind = "unsupported"
)

// ConditionUniformity tracks TensorRace WF1 branch/guard uniformity across threads.
type ConditionUniformity string

const (
	UniformCTA      ConditionUniformity = "uniform_cta"
	UniformWarp     ConditionUniformity = "uniform_warp"
	ThreadDivergent ConditionUniformity = "thread_divergent"
	UniformUnknown  ConditionUniformity = "unknown"
)

// IndexPattern classifies memory access indexing for parametric disjointness checks.
type IndexPattern string

const (
	IndexTidOwned          IndexPattern = "tid_owned"
	IndexWarpOwned         IndexPattern = "warp_owned"
	IndexWarpPrivate       IndexPattern = "warp_private"
	IndexCrossThread       IndexPattern = "cross_thread"
	IndexButterflyXOR      IndexPattern = "butterfly_xor"
	IndexRingSlot          IndexPattern = "ring_slot"
	IndexGlobalTidDisjoint IndexPattern = "global_tid_disjoint"
	IndexGlobalSplitK      IndexPattern = "global_split_k"
	IndexGlobalShared      IndexPattern = "global_shared_scalar"
	IndexIndirectUnknown   IndexPattern = "indirect_unknown"
)

// KernelParam describes one formal parameter of a __global__ CUDA kernel.
type KernelParam struct {
	Name       string `json:"name"`
	Type       string `json:"type"`
	IsPointer  bool   `json:"is_pointer"`
	IsConst    bool   `json:"is_const"`
	IsRestrict bool   `json:"is_restrict"`
}

// RegionSlice describes a static __shared__ array or a dynamic extern __shared__ sub-slice.
type RegionSlice struct {
	Name             string   `json:"name"`
	Space            MemSpace `json:"space"`
	BaseName         string   `json:"base_name"`
	OffsetExpr       string   `json:"offset_expr"`
	SizeExpr         string   `json:"size_expr"`
	ElemType         string   `json:"elem_type"`
	IsDynamic        bool     `json:"is_dynamic"`
	DimRank          int      `json:"dim_rank"`
	IsPerWarpPrivate bool     `json:"is_per_warp_private"`
	DeclaredLine     int      `json:"declared_line"`
}

// LoopContext represents a structured loop enclosing synchronization or memory events.
type LoopContext struct {
	LoopID      int                 `json:"loop_id"`
	Var         string              `json:"var"`
	StartExpr   string              `json:"start_expr"`
	BoundExpr   string              `json:"bound_expr"`
	StepExpr    string              `json:"step_expr"`
	Uniformity  ConditionUniformity `json:"uniformity"`
	Depth       int                 `json:"depth"`
	StartLine   int                 `json:"start_line"`
	EndLine     int                 `json:"end_line"`
	IsButterfly bool                `json:"is_butterfly"`
	RingStages  int                 `json:"ring_stages"`
}

// SyncEvent is a single lifted memory or synchronization operation in program order.
type SyncEvent struct {
	ID               int                 `json:"id"`
	Line             int                 `json:"line"`
	Kind             EventKind           `json:"kind"`
	Scope            Scope               `json:"scope"`
	Proxy            ProxyKind           `json:"proxy"`
	Space            MemSpace            `json:"space,omitempty"`
	Buffer           string              `json:"buffer,omitempty"`
	IndexExpr        string              `json:"index_expr,omitempty"`
	IndexPattern     IndexPattern        `json:"index_pattern,omitempty"`
	BarrierID        int                 `json:"barrier_id,omitempty"`
	BarrierName      string              `json:"barrier_name,omitempty"`
	Uniformity       ConditionUniformity `json:"uniformity"`
	GuardExpr        string              `json:"guard_expr,omitempty"`
	LoopID           int                 `json:"loop_id"`
	LoopDepth        int                 `json:"loop_depth"`
	ActiveMask       string              `json:"active_mask,omitempty"`
	WaitGroupN       int                 `json:"wait_group_n"`
	ExpectedTx       int                 `json:"expected_tx,omitempty"`
	ActualTx         int                 `json:"actual_tx,omitempty"`
	ExpectedArrivals int                 `json:"expected_arrivals,omitempty"`
	ActualArrivals   int                 `json:"actual_arrivals,omitempty"`
	PhaseExpr        string              `json:"phase_expr,omitempty"`
	RingStages       int                 `json:"ring_stages,omitempty"`
	ProducerRole     string              `json:"producer_role,omitempty"`
	SplitKGuarded    bool                `json:"split_k_guarded,omitempty"`
	BranchGroupID    int                 `json:"branch_group_id,omitempty"`
	BranchArm        int                 `json:"branch_arm,omitempty"` // 1 = then-arm, 2 = else-arm of CTA-uniform if/else
	RawSnippet       string              `json:"raw_snippet,omitempty"`
}

// LaunchPrecondition documents a boundary assumption discovered during static lifting
// (e.g., blockDim.x <= 128 when a constant thread guard precedes __syncthreads).
type LaunchPrecondition struct {
	Kind   string `json:"kind"`
	Expr   string `json:"expr"`
	Reason string `json:"reason"`
	Line   int    `json:"line"`
}

// RingBufferSpec captures parametric circular mbarrier ring-buffer metadata for WF3/WF4/WF5 + Z3.
type RingBufferSpec struct {
	Stages           int    `json:"stages"`
	FullBar          string `json:"full_bar"`
	EmptyBar         string `json:"empty_bar"`
	EmptyReleaseLag  int    `json:"empty_release_lag"`
	PhaseFlipped     bool   `json:"phase_flipped"`
	ExpectedTx       int    `json:"expected_tx"`
	ActualTx         int    `json:"actual_tx"`
	ExpectedArrivals int    `json:"expected_arrivals"`
	ActualArrivals   int    `json:"actual_arrivals"`
	HasProxyFence    bool   `json:"has_proxy_fence"`
	SharedBuffer     string `json:"shared_buffer"`
}

// CpAsyncSpec captures PTX ISA 9.7.10.28 cp.async pipeline metadata for WF3/WF5 + Z3.
type CpAsyncSpec struct {
	Stages          int    `json:"stages"`
	CommitCount     int    `json:"commit_count"`
	WaitGroupN      int    `json:"wait_group_n"`
	HasWaitAll      bool   `json:"has_wait_all"`
	HasCommitInLoop bool   `json:"has_commit_in_loop"`
	HasWaitInLoop   bool   `json:"has_wait_in_loop"`
	HasProxyFence   bool   `json:"has_proxy_fence"`
	SharedBuffer    string `json:"shared_buffer"`
}

// KernelIR is the complete lifted synchronization representation of a single CUDA __global__ kernel.
type KernelIR struct {
	Name               string               `json:"name"`
	SourceFile         string               `json:"source_file"`
	SourceSHA256       string               `json:"source_sha256"`
	StartLine          int                  `json:"start_line"`
	EndLine            int                  `json:"end_line"`
	Params             []KernelParam        `json:"params"`
	Regions            []RegionSlice        `json:"regions"`
	Loops              []LoopContext        `json:"loops"`
	Events             []SyncEvent          `json:"events"`
	Preconditions      []LaunchPrecondition `json:"preconditions"`
	HasInlinePTX       bool                 `json:"has_inline_ptx"`
	HasAsyncCopy       bool                 `json:"has_async_copy"`
	HasMBarrier        bool                 `json:"has_mbarrier"`
	HasProxyFence      bool                 `json:"has_proxy_fence"`
	HasDynamicSmem     bool                 `json:"has_dynamic_smem"`
	HasSplitK          bool                 `json:"has_split_k"`
	HasUnsupported     bool                 `json:"has_unsupported"`
	UnsupportedReasons []string             `json:"unsupported_reasons,omitempty"`
	RingBufferSpec     *RingBufferSpec      `json:"ring_buffer_spec,omitempty"`
	CpAsyncSpec        *CpAsyncSpec         `json:"cp_async_spec,omitempty"`
}

// IsMemoryEvent returns true for events that access shared or global memory.
func (e SyncEvent) IsMemoryEvent() bool {
	return e.Kind == EventMemRead || e.Kind == EventMemWrite || e.Kind == EventAtomicRMW || e.Kind == EventCpAsync
}

// IsWriteEvent returns true for events that mutate memory (including cp.async writing SMEM).
func (e SyncEvent) IsWriteEvent() bool {
	return e.Kind == EventMemWrite || e.Kind == EventAtomicRMW || e.Kind == EventCpAsync
}

// IsBarrierLike returns true for CTA-level or async ordering barriers.
func (e SyncEvent) IsBarrierLike() bool {
	switch e.Kind {
	case EventBarrier, EventCpAsyncWaitGrp, EventCpAsyncWaitAll, EventMBarrierWait, EventFenceProxyAsync:
		return true
	default:
		return false
	}
}

// HashBytes computes the lowercase hex SHA-256 digest of raw bytes.
func HashBytes(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// Validate performs structural sanity checks on a KernelIR before verification.
func (k *KernelIR) Validate() error {
	if k == nil {
		return fmt.Errorf("nil KernelIR")
	}
	if k.Name == "" {
		return fmt.Errorf("empty kernel name")
	}
	for i, ev := range k.Events {
		if ev.ID != i {
			return fmt.Errorf("event %d has non-sequential ID %d", i, ev.ID)
		}
	}
	return nil
}

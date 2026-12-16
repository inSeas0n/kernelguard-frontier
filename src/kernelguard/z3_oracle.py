# SPDX-License-Identifier: MIT
"""Parametric Z3 SMT race, deadlock, async-pipeline, and SMEM-aliasing oracle (0 B GPU)."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import z3

# Enforce Wall H1 (strictly 0 B GPU) at import time as well as subprocess boundaries.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")


@dataclass
class Z3CheckResult:
    """Result of a single parametric SMT check."""

    check_name: str
    passed: bool
    status: str  # "unsat" (safe), "sat" (counterexample found), "unknown" (fail-closed)
    detail: str
    witness: dict[str, Any] = field(default_factory=dict)


@dataclass
class Z3KernelVerdict:
    """Aggregated parametric SMT verdict for one lifted kernel."""

    kernel_name: str
    verdict: str  # "SAFE", "UNSAFE", "UNSUPPORTED_FAIL_CLOSED"
    go_verdict: str
    go_z3_parity: bool
    z3_ms: float
    checks: list[Z3CheckResult]
    primary_witness: dict[str, Any] = field(default_factory=dict)
    failed_rules: list[str] = field(default_factory=list)


def _model_int(model: z3.ModelRef, sym: z3.ArithRef | z3.BitVecRef) -> int:
    val = model.eval(sym, model_completion=True)
    if z3.is_bv_value(val):
        return int(val.as_long())
    if z3.is_int_value(val):
        return int(val.as_long())
    return int(str(val))


def _parse_linear_z3(expr: str, d_sym: z3.ArithRef, bdim_sym: z3.ArithRef) -> z3.ArithRef | None:
    cleaned = expr.replace(" ", "").strip()
    if not cleaned or cleaned in {"unknown", "dynamic"}:
        return None
    acc: z3.ArithRef = z3.IntVal(0)
    for term in cleaned.split("+"):
        if not term:
            continue
        if re.fullmatch(r"\d+", term):
            acc = acc + z3.IntVal(int(term))
        elif term in {"d", "D"}:
            acc = acc + d_sym
        elif term in {"bdim", "blockDim.x"}:
            acc = acc + bdim_sym
        elif "*" in term:
            parts = term.split("*")
            if len(parts) != 2:
                return None
            p0, p1 = parts
            if re.fullmatch(r"\d+", p0) and p1 in {"d", "D"}:
                acc = acc + z3.IntVal(int(p0)) * d_sym
            elif re.fullmatch(r"\d+", p1) and p0 in {"d", "D"}:
                acc = acc + z3.IntVal(int(p1)) * d_sym
            elif re.fullmatch(r"\d+", p0) and p1 in {"bdim", "blockDim.x"}:
                acc = acc + z3.IntVal(int(p0)) * bdim_sym
            elif re.fullmatch(r"\d+", p1) and p0 in {"bdim", "blockDim.x"}:
                acc = acc + z3.IntVal(int(p1)) * bdim_sym
            else:
                return None
        else:
            return None
    return acc


def _is_full_warp_mask(mask_str: str) -> tuple[bool, int]:
    cleaned = mask_str.strip().rstrip("uUlL").lower()
    if not cleaned:
        return False, 0
    if cleaned in {"0xffffffff", "4294967295", "~0", "full_mask"}:
        return True, 0xFFFFFFFF
    try:
        val = int(cleaned, 0) & 0xFFFFFFFF
        return val == 0xFFFFFFFF, val
    except ValueError:
        return False, 0


def check_wf1_uniform_barrier(ir_dict: dict[str, Any]) -> list[Z3CheckResult]:
    """Parametric Z3 check for WF1 uniform CTA barriers and full-mask warp shuffles."""
    results: list[Z3CheckResult] = []
    events: list[dict[str, Any]] = ir_dict.get("events") or []

    for ev in events:
        kind = ev.get("kind", "")
        unif = ev.get("uniformity", "uniform_cta")
        guard = ev.get("guard_expr", "")

        if kind == "barrier":
            t1, t2, m_sym, bid, bdim = z3.Ints("t1 t2 M bid bdim")
            s = z3.Solver()
            s.add(bdim == 256, m_sym >= 1, bid >= 0, 0 <= t1, t1 < bdim, 0 <= t2, t2 < bdim)
            if unif == "uniform_cta":
                # CTA-uniform guard independent of threadIdx -> identical for t1, t2.
                s.add((bid * 8 < m_sym) != (bid * 8 < m_sym))
            elif unif == "uniform_warp":
                # Warp-dependent guard (e.g. `bid * 8 + tid / 32 < M`) splits warps in the same CTA!
                s.add((bid * 8 + t1 / 32 < m_sym) != (bid * 8 + t2 / 32 < m_sym))
            else:
                # Thread-divergent guard (`tid < M`) splits threads in the same CTA!
                s.add((t1 < m_sym) != (t2 < m_sym))

            res = s.check()
            if res == z3.unsat:
                results.append(
                    Z3CheckResult(
                        check_name=f"wf1_barrier_ev{ev['id']}",
                        passed=True,
                        status="unsat",
                        detail=f"CTA-uniform barrier at line {ev.get('line', 0)}",
                    )
                )
            elif res == z3.sat:
                mdl = s.model()
                results.append(
                    Z3CheckResult(
                        check_name=f"wf1_barrier_ev{ev['id']}",
                        passed=False,
                        status="sat",
                        detail=f"WF1 divergent barrier deadlock ({unif}: {guard!r})",
                        witness={
                            "bdim": _model_int(mdl, bdim),
                            "bid": _model_int(mdl, bid),
                            "M": _model_int(mdl, m_sym),
                            "t1": _model_int(mdl, t1),
                            "t2": _model_int(mdl, t2),
                            "guard": guard,
                        },
                    )
                )
            else:
                results.append(
                    Z3CheckResult(
                        check_name=f"wf1_barrier_ev{ev['id']}",
                        passed=False,
                        status="unknown",
                        detail="Z3 returned unknown on WF1 barrier query (fail-closed)",
                    )
                )

        elif kind == "warp_sync":
            mask_str = ev.get("active_mask", "0xFFFFFFFFu")
            is_full, mask_val = _is_full_warp_mask(mask_str)
            if not is_full:
                lane = z3.BitVec("lane", 32)
                s_mask = z3.Solver()
                s_mask.add(z3.UGE(lane, 0), z3.ULT(lane, 32))
                s_mask.add((z3.BitVecVal(mask_val, 32) & (z3.BitVecVal(1, 32) << lane)) == 0)
                res = s_mask.check()
                if res == z3.sat:
                    mdl = s_mask.model()
                    results.append(
                        Z3CheckResult(
                            check_name=f"wf1_warp_mask_ev{ev['id']}",
                            passed=False,
                            status="sat",
                            detail=f"Partial warp-shuffle mask {mask_str} excludes active lanes",
                            witness={
                                "mask": mask_val,
                                "missing_lane": _model_int(mdl, lane),
                                "guard": guard,
                            },
                        )
                    )
                else:
                    results.append(
                        Z3CheckResult(
                            check_name=f"wf1_warp_mask_ev{ev['id']}",
                            passed=False,
                            status="unknown",
                            detail="Z3 unknown on partial warp mask (fail-closed)",
                        )
                    )
            elif unif == "thread_divergent":
                l1, l2 = z3.Ints("l1 l2")
                s_div = z3.Solver()
                s_div.add(0 <= l1, l1 < 32, 0 <= l2, l2 < 32, (l1 < 16) != (l2 < 16))
                res = s_div.check()
                if res == z3.sat:
                    mdl = s_div.model()
                    results.append(
                        Z3CheckResult(
                            check_name=f"wf1_warp_div_ev{ev['id']}",
                            passed=False,
                            status="sat",
                            detail=f"Full-mask warp sync under lane-divergent guard {guard!r}",
                            witness={
                                "mask": mask_val,
                                "t1": _model_int(mdl, l1),
                                "t2": _model_int(mdl, l2),
                                "guard": guard,
                            },
                        )
                    )
                else:
                    results.append(
                        Z3CheckResult(
                            check_name=f"wf1_warp_div_ev{ev['id']}",
                            passed=False,
                            status="unknown",
                            detail="Z3 unknown on divergent warp sync (fail-closed)",
                        )
                    )
            else:
                results.append(
                    Z3CheckResult(
                        check_name=f"wf1_warp_ev{ev['id']}",
                        passed=True,
                        status="unsat",
                        detail=f"Full-mask warp sync ({mask_str}) uniform across warp",
                    )
                )

    return results


def check_wf2_smem_aliasing(ir_dict: dict[str, Any]) -> list[Z3CheckResult]:
    """Parametric Z3 check for pairwise disjointness of dynamic extern __shared__ sub-slices."""
    regions = [
        r
        for r in (ir_dict.get("regions") or [])
        if r.get("is_dynamic") and r.get("name") != r.get("base_name")
    ]
    if len(regions) < 2:
        return []

    results: list[Z3CheckResult] = []
    d_sym, bdim_sym, addr = z3.Ints("d bdim addr")
    for i in range(len(regions)):
        for j in range(i + 1, len(regions)):
            ra, rb = regions[i], regions[j]
            a_lo = _parse_linear_z3(ra.get("offset_expr", ""), d_sym, bdim_sym)
            a_sz = _parse_linear_z3(ra.get("size_expr", ""), d_sym, bdim_sym)
            b_lo = _parse_linear_z3(rb.get("offset_expr", ""), d_sym, bdim_sym)
            b_sz = _parse_linear_z3(rb.get("size_expr", ""), d_sym, bdim_sym)
            if a_lo is None or a_sz is None or b_lo is None or b_sz is None:
                continue
            a_hi = a_lo + a_sz
            b_hi = b_lo + b_sz
            s = z3.Solver()
            s.add(d_sym >= 1, bdim_sym >= 32)
            s.add(a_lo <= addr, addr < a_hi, b_lo <= addr, addr < b_hi)
            res = s.check()
            pair_name = f"wf2_smem_{ra['name']}_vs_{rb['name']}"
            if res == z3.unsat:
                results.append(
                    Z3CheckResult(
                        check_name=pair_name,
                        passed=True,
                        status="unsat",
                        detail=f"Parametrically disjoint for all d >= 1, bdim >= 32: {ra['name']} vs {rb['name']}",
                    )
                )
            elif res == z3.sat:
                # Re-solve preferring canonical d >= 128, bdim >= 128 if satisfiable for readable witness.
                s_pref = z3.Solver()
                s_pref.add(
                    d_sym == 128, bdim_sym == 128, a_lo <= addr, addr < a_hi, b_lo <= addr, addr < b_hi
                )
                mdl = s_pref.model() if s_pref.check() == z3.sat else s.model()
                results.append(
                    Z3CheckResult(
                        check_name=pair_name,
                        passed=False,
                        status="sat",
                        detail=f"WF2 dynamic SMEM aliasing between {ra['name']} and {rb['name']}",
                        witness={
                            "region_a": ra["name"],
                            "region_b": rb["name"],
                            "d": _model_int(mdl, d_sym),
                            "bdim": _model_int(mdl, bdim_sym),
                            "addr": _model_int(mdl, addr),
                            "a_lo": _model_int(mdl, a_lo),
                            "a_hi": _model_int(mdl, a_hi),
                            "b_lo": _model_int(mdl, b_lo),
                            "b_hi": _model_int(mdl, b_hi),
                        },
                    )
                )
            else:
                results.append(
                    Z3CheckResult(
                        check_name=pair_name,
                        passed=False,
                        status="unknown",
                        detail="Z3 unknown on dynamic SMEM aliasing query (fail-closed)",
                    )
                )
    return results


def check_wf3_cp_async(ir_dict: dict[str, Any]) -> list[Z3CheckResult]:
    """Parametric Z3 check for PTX ISA 9.7.10.28 cp.async commit_group and wait_group N."""
    cp = ir_dict.get("cp_async_spec")
    if not cp:
        return []
    results: list[Z3CheckResult] = []
    stages = int(cp.get("stages", 2))
    commits = int(cp.get("commit_count", 0))
    wait_n = int(cp.get("wait_group_n", -1))
    has_wait_all = bool(cp.get("has_wait_all", False))
    has_commit_lp = bool(cp.get("has_commit_in_loop", False))
    has_wait_lp = bool(cp.get("has_wait_in_loop", False))

    # Check 1: commit_group present before wait
    c_sym = z3.Int("commits")
    s_commit = z3.Solver()
    s_commit.add(c_sym == (commits if (not has_wait_lp or has_commit_lp) else 0), c_sym <= 0)
    if s_commit.check() == z3.sat:
        results.append(
            Z3CheckResult(
                check_name="wf3_cp_async_commit",
                passed=False,
                status="sat",
                detail="WF3 cp.async missing commit_group before wait",
                witness={"S": stages, "commit_count": commits},
            )
        )
    else:
        results.append(
            Z3CheckResult(
                check_name="wf3_cp_async_commit",
                passed=True,
                status="unsat",
                detail="cp.async commit_group properly encloses async copy group",
            )
        )

    # Check 2: wait_group N soundness across all iterations k >= 0 (even if post-loop wait_all drain exists!)
    eff_n = wait_n if wait_n >= 0 else (0 if has_wait_all else -1)
    if eff_n >= 0 and stages >= 2:
        k_sym, s_sym, n_sym = z3.Ints("k S N")
        s_wg = z3.Solver()
        s_wg.add(s_sym == stages, n_sym == eff_n, k_sym >= 0)
        s_wg.add(z3.Not(k_sym + n_sym < k_sym + (s_sym - 1)))
        res = s_wg.check()
        if res == z3.unsat:
            results.append(
                Z3CheckResult(
                    check_name="wf3_cp_async_wait_group",
                    passed=True,
                    status="unsat",
                    detail=f"cp.async.wait_group {eff_n} universally completes oldest stage in {stages}-stage pipeline",
                )
            )
        elif res == z3.sat:
            mdl = s_wg.model()
            results.append(
                Z3CheckResult(
                    check_name="wf3_cp_async_wait_group",
                    passed=False,
                    status="sat",
                    detail=f"WF3 cp.async.wait_group {eff_n} violates N <= S - 2 for S = {stages}",
                    witness={
                        "S": _model_int(mdl, s_sym),
                        "N": _model_int(mdl, n_sym),
                        "k": _model_int(mdl, k_sym),
                    },
                )
            )
        else:
            results.append(
                Z3CheckResult(
                    check_name="wf3_cp_async_wait_group",
                    passed=False,
                    status="unknown",
                    detail="Z3 unknown on cp.async wait_group query (fail-closed)",
                )
            )
    return results


def check_wf3_wf4_mbarrier_ring(ir_dict: dict[str, Any]) -> list[Z3CheckResult]:
    """Parametric Z3 check for mbarrier occurrence-parity lockstep, S-stage ring wrap, and tx/arrival balance."""
    rb = ir_dict.get("ring_buffer_spec")
    if not rb:
        return []
    results: list[Z3CheckResult] = []
    stages = int(rb.get("stages", 2))
    lag = int(rb.get("empty_release_lag", 0))
    phase_flipped = bool(rb.get("phase_flipped", False))
    exp_tx = int(rb.get("expected_tx", 0))
    act_tx = int(rb.get("actual_tx", 0))
    exp_arr = int(rb.get("expected_arrivals", 1))
    act_arr = int(rb.get("actual_arrivals", 1))

    # 1. Occurrence-parity lockstep vs stale parity bug (Z3-1)
    op, oc = z3.Ints("occ_p occ_c")
    s_par = z3.Solver()
    if phase_flipped:
        s_par.add(op >= 0, oc >= 0, oc <= op, op <= oc + 1, (op % 2 == oc % 2) != (op == oc))
    else:
        s_par.add(op >= 0, oc >= 1, op < oc, op % 2 == oc % 2)
    res_par = s_par.check()
    if res_par == z3.unsat:
        results.append(
            Z3CheckResult(
                check_name="wf3_mbarrier_parity",
                passed=True,
                status="unsat",
                detail="1-bit mbarrier phase parity faithfully tracks unbounded occurrence equality",
            )
        )
    elif res_par == z3.sat:
        mdl = s_par.model()
        results.append(
            Z3CheckResult(
                check_name="wf3_mbarrier_parity",
                passed=False,
                status="sat",
                detail="WF3 stale mbarrier phase parity permits premature consumer pass across wrap",
                witness={"occ_p": _model_int(mdl, op), "occ_c": _model_int(mdl, oc)},
            )
        )
    else:
        results.append(
            Z3CheckResult(
                check_name="wf3_mbarrier_parity",
                passed=False,
                status="unknown",
                detail="Z3 unknown on mbarrier parity query (fail-closed)",
            )
        )

    # 2. S-stage circular ring buffer wrap DRF (Z3-2)
    s_sym, k1, k2 = z3.Ints("S k1 k2")
    s_ring = z3.Solver()
    s_ring.add(s_sym == stages, k1 >= 0, k2 >= 0, k1 % s_sym == k2 % s_sym)
    s_ring.add(z3.Not(z3.Or(k2 <= k1, k2 >= k1 + s_sym + lag)))
    res_ring = s_ring.check()
    if res_ring == z3.unsat:
        results.append(
            Z3CheckResult(
                check_name="wf3_circular_ring",
                passed=True,
                status="unsat",
                detail=f"{stages}-stage circular ring buffer totally orders all same-slot iterations",
            )
        )
    elif res_ring == z3.sat:
        mdl = s_ring.model()
        results.append(
            Z3CheckResult(
                check_name="wf3_circular_ring",
                passed=False,
                status="sat",
                detail=f"WF3 {stages}-stage circular ring buffer premature reuse (lag=+{lag})",
                witness={
                    "S": _model_int(mdl, s_sym),
                    "k1": _model_int(mdl, k1),
                    "k2": _model_int(mdl, k2),
                    "lag": lag,
                },
            )
        )
    else:
        results.append(
            Z3CheckResult(
                check_name="wf3_circular_ring",
                passed=False,
                status="unknown",
                detail="Z3 unknown on circular ring query (fail-closed)",
            )
        )

    # 3. WF4 exact expect_tx & arrival balance
    tx_e, tx_a, ar_e, ar_a = z3.Ints("tx_e tx_a ar_e ar_a")
    s_wf4 = z3.Solver()
    s_wf4.add(tx_e == exp_tx, tx_a == act_tx, ar_e == exp_arr, ar_a == act_arr)
    s_wf4.add(z3.Or(z3.And(tx_e > 0, tx_a != tx_e), ar_a != ar_e))
    res_wf4 = s_wf4.check()
    if res_wf4 == z3.unsat:
        results.append(
            Z3CheckResult(
                check_name="wf4_tx_arrival_balance",
                passed=True,
                status="unsat",
                detail=f"Exact mbarrier balance (arrivals={act_arr}/{exp_arr}, tx={act_tx}/{exp_tx} B)",
            )
        )
    elif res_wf4 == z3.sat:
        results.append(
            Z3CheckResult(
                check_name="wf4_tx_arrival_balance",
                passed=False,
                status="sat",
                detail=f"WF4 mbarrier mismatch (arrivals={act_arr}/{exp_arr}, tx={act_tx}/{exp_tx} B)",
                witness={
                    "expected_tx": exp_tx,
                    "actual_tx": act_tx,
                    "expected_arrivals": exp_arr,
                    "actual_arrivals": act_arr,
                },
            )
        )
    else:
        results.append(
            Z3CheckResult(
                check_name="wf4_tx_arrival_balance",
                passed=False,
                status="unknown",
                detail="Z3 unknown on WF4 query (fail-closed)",
            )
        )

    return results


def check_wf5_proxy_fence(ir_dict: dict[str, Any], go_report: dict[str, Any]) -> list[Z3CheckResult]:
    """Parametric Z3 check for WF5 cross-proxy generic <-> async fence visibility."""
    has_mbar = bool(ir_dict.get("has_mbarrier", False))
    events: list[dict[str, Any]] = ir_dict.get("events") or []
    gen_write_bufs = {
        ev.get("buffer", "")
        for ev in events
        if ev.get("space") == "shared"
        and ev.get("proxy") == "generic"
        and ev.get("kind") in {"mem_write", "atomic_rmw"}
    }
    async_bufs = {
        ev.get("buffer", "") for ev in events if ev.get("space") == "shared" and ev.get("proxy") == "async"
    }
    needs_fence = has_mbar or bool(gen_write_bufs & async_bufs)
    if not needs_fence:
        return []

    active_bars = set(go_report.get("active_barriers") or [])
    has_active_fence = any(
        ev.get("kind") == "fence_proxy_async" and ev.get("barrier_id", 0) in active_bars for ev in events
    )
    has_fence_sym = z3.Bool("has_proxy_fence")
    s = z3.Solver()
    s.add(has_fence_sym == has_active_fence, z3.Not(has_fence_sym))
    if s.check() == z3.sat:
        return [
            Z3CheckResult(
                check_name="wf5_proxy_fence",
                passed=False,
                status="sat",
                detail="WF5 missing fence.proxy.async across generic <-> async shared-memory handoff",
                witness={"p1": "generic", "p2": "async", "has_proxy_fence": False},
            )
        ]
    return [
        Z3CheckResult(
            check_name="wf5_proxy_fence",
            passed=True,
            status="unsat",
            detail="Explicit fence.proxy.async establishes cross-proxy generic <-> async visibility",
        )
    ]


def check_global_splitk(ir_dict: dict[str, Any]) -> list[Z3CheckResult]:
    """Parametric Z3 check for unsynchronized split_k > 1 cross-CTA global epilogue writes."""
    results: list[Z3CheckResult] = []
    for ev in ir_dict.get("events") or []:
        if (
            ev.get("space") == "global"
            and ev.get("kind") == "mem_write"
            and ev.get("index_pattern") == "global_split_k"
            and not ev.get("split_k_guarded", False)
        ):
            sk1, sk2, split_k, row = z3.Ints("sk1 sk2 split_k row")
            s = z3.Solver()
            s.add(split_k >= 2, 0 <= sk1, sk1 < split_k, 0 <= sk2, sk2 < split_k, sk1 != sk2, row >= 0)
            if s.check() == z3.sat:
                mdl = s.model()
                results.append(
                    Z3CheckResult(
                        check_name=f"global_splitk_ev{ev['id']}",
                        passed=False,
                        status="sat",
                        detail=f"Cross-CTA non-atomic write to {ev.get('buffer', '')} under split_k > 1",
                        witness={
                            "split_k": _model_int(mdl, split_k),
                            "sk1": _model_int(mdl, sk1),
                            "sk2": _model_int(mdl, sk2),
                            "row": _model_int(mdl, row),
                            "buffer": ev.get("buffer", ""),
                        },
                    )
                )
    return results


def check_hb_schedule_and_conflicts(
    ir_dict: dict[str, Any], go_report: dict[str, Any]
) -> list[Z3CheckResult]:
    """Encode Go's surviving active HB edges into Z3 and verify schedule order vs concurrent race witnesses."""
    results: list[Z3CheckResult] = []
    edges: list[dict[str, Any]] = go_report.get("active_edges") or []
    conflicts: list[dict[str, Any]] = go_report.get("conflicts") or []
    if not conflicts:
        return results

    # Collect all node IDs participating in active edges or conflicts.
    node_ids: set[int] = set()
    for ed in edges:
        node_ids.add(int(ed["src"]))
        node_ids.add(int(ed["dst"]))
    for c in conflicts:
        node_ids.add(int(c["a"]))
        node_ids.add(int(c["b"]))

    sched_vars = {nid: z3.Int(f"sched_{nid}") for nid in sorted(node_ids)}
    base_constraints = [v >= 0 for v in sched_vars.values()]
    for ed in edges:
        base_constraints.append(sched_vars[int(ed["src"])] < sched_vars[int(ed["dst"])])

    # First verify active HB graph is strictly acyclic (exists valid execution schedule).
    s_acyc = z3.Solver()
    s_acyc.add(base_constraints)
    if s_acyc.check() != z3.sat:
        return [
            Z3CheckResult(
                check_name="hb_dag_acyclic",
                passed=False,
                status="unknown",
                detail="Active HB edge set is cyclic or solver returned unknown (fail-closed)",
            )
        ]

    # Check every conflict pair against the surviving HB constraints!
    for c in conflicts:
        cid = int(c["id"])
        a_id = int(c["a"])
        b_id = int(c["b"])
        hkind = str(c.get("hazard_kind", "RAW"))
        s_conf = z3.Solver()
        s_conf.add(base_constraints)
        s_conf.add(sched_vars[a_id] == sched_vars[b_id])
        res = s_conf.check()
        if res == z3.unsat:
            results.append(
                Z3CheckResult(
                    check_name=f"hb_conflict_{cid}",
                    passed=True,
                    status="unsat",
                    detail=f"Conflict {cid} ({hkind} on {c.get('buffer', '')}) strictly HB-ordered",
                )
            )
        elif res == z3.sat:
            mdl = s_conf.model()
            witness: dict[str, Any] = {
                "conflict_id": cid,
                "a": a_id,
                "b": b_id,
                "buffer": c.get("buffer", ""),
                "hazard_kind": hkind,
                "concurrent_time": _model_int(mdl, sched_vars[a_id]),
            }
            # Enrich with concrete thread-pair collision witness (BitVec XOR for butterfly, Int pair otherwise).
            if hkind == "BUTTERFLY_WAR":
                bv1, bv2 = z3.BitVecs("bv1 bv2", 7)
                s_bf = z3.Solver()
                s_bf.add(bv1 != bv2, (bv1 ^ z3.BitVecVal(1, 7)) == bv2)
                if s_bf.check() == z3.sat:
                    mb = s_bf.model()
                    witness["t1"] = _model_int(mb, bv1)
                    witness["t2"] = _model_int(mb, bv2)
            else:
                t1, t2 = z3.Ints("t1 t2")
                s_th = z3.Solver()
                s_th.add(0 <= t1, t1 < 128, 0 <= t2, t2 < 128, t1 != t2)
                if s_th.check() == z3.sat:
                    mt = s_th.model()
                    witness["t1"] = _model_int(mt, t1)
                    witness["t2"] = _model_int(mt, t2)
            results.append(
                Z3CheckResult(
                    check_name=f"hb_conflict_{cid}",
                    passed=False,
                    status="sat",
                    detail=f"Unordered {hkind} data race on {c.get('buffer', '')} (events {a_id}, {b_id})",
                    witness=witness,
                )
            )
        else:
            results.append(
                Z3CheckResult(
                    check_name=f"hb_conflict_{cid}",
                    passed=False,
                    status="unknown",
                    detail=f"Z3 unknown on conflict {cid} (fail-closed)",
                )
            )
    return results


def verify_kernel_parametric(ir_dict: dict[str, Any], go_report: dict[str, Any]) -> Z3KernelVerdict:
    """Run all parametric Z3 SMT queries for one kernel and check 100% parity with Go DRed-HB."""
    t0 = time.perf_counter()
    kernel_name = str(ir_dict.get("name", go_report.get("kernel_name", "unknown")))
    go_verdict = str(go_report.get("verdict", "UNSUPPORTED_FAIL_CLOSED"))

    if ir_dict.get("has_unsupported", False) or go_verdict == "UNSUPPORTED_FAIL_CLOSED":
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return Z3KernelVerdict(
            kernel_name=kernel_name,
            verdict="UNSUPPORTED_FAIL_CLOSED",
            go_verdict=go_verdict,
            go_z3_parity=(go_verdict == "UNSUPPORTED_FAIL_CLOSED"),
            z3_ms=elapsed_ms,
            checks=[
                Z3CheckResult(
                    check_name="fail_closed_unsupported",
                    passed=False,
                    status="unknown",
                    detail=f"Unmodeled CUDA/PTX construct: {ir_dict.get('unsupported_reasons', [])}",
                )
            ],
            failed_rules=["UNSUPPORTED_FAIL_CLOSED"],
        )

    checks: list[Z3CheckResult] = []
    checks.extend(check_wf1_uniform_barrier(ir_dict))
    checks.extend(check_wf2_smem_aliasing(ir_dict))
    checks.extend(check_wf3_cp_async(ir_dict))
    checks.extend(check_wf3_wf4_mbarrier_ring(ir_dict))
    checks.extend(check_wf5_proxy_fence(ir_dict, go_report))
    checks.extend(check_global_splitk(ir_dict))
    checks.extend(check_hb_schedule_and_conflicts(ir_dict, go_report))

    has_unknown = any(c.status == "unknown" for c in checks)
    failed = [c for c in checks if not c.passed]

    if has_unknown:
        verdict = "UNSUPPORTED_FAIL_CLOSED"
    elif failed:
        verdict = "UNSAFE"
    else:
        verdict = "SAFE"

    primary_witness: dict[str, Any] = {}
    for c in failed:
        if c.witness:
            primary_witness = dict(c.witness)
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return Z3KernelVerdict(
        kernel_name=kernel_name,
        verdict=verdict,
        go_verdict=go_verdict,
        go_z3_parity=(verdict == go_verdict),
        z3_ms=elapsed_ms,
        checks=checks,
        primary_witness=primary_witness,
        failed_rules=[c.check_name for c in failed],
    )

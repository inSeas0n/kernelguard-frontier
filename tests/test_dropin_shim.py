# SPDX-License-Identifier: MIT
"""Tests for the KernelGuard Drop-In Python/NVRTC Shim & CLI (0 B GPU, Fail-Closed)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kernelguard import (
    KernelGuardViolationError,
    clear_verify_cache,
    discover_cuda_kernels,
    guard_cuda_source,
    verify_cuda_source,
    verify_file,
)
from kernelguard.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parent.parent
COHORT_B_SAFE = REPO_ROOT / "bench" / "templates" / "cohort_b" / "b1_cp_async_s2_gemm.cu"
COHORT_C_BUG = REPO_ROOT / "bench" / "templates" / "cohort_c" / "c01_missing_raw_syncthreads.cu"
COHORT_C_UNSUP = REPO_ROOT / "bench" / "templates" / "cohort_c" / "c14_unsupported_fail_closed.cu"


def test_discover_cuda_kernels() -> None:
    src = COHORT_B_SAFE.read_text(encoding="utf-8")
    names = discover_cuda_kernels(src)
    assert len(names) >= 1


def test_guard_cuda_source_safe_and_cache() -> None:
    clear_verify_cache()
    src = COHORT_B_SAFE.read_text(encoding="utf-8")
    out = guard_cuda_source(src, cache=True)
    assert out == src
    # Second call hits SHA-256 cache cleanly
    receipts = verify_cuda_source(src, cache=True)
    assert len(receipts) == 1
    assert receipts[0].final_verdict == "SAFE"
    assert receipts[0].go_z3_parity is True


def test_guard_cuda_source_blocks_bug_and_unsupported() -> None:
    clear_verify_cache()
    bug_src = COHORT_C_BUG.read_text(encoding="utf-8")
    with pytest.raises(KernelGuardViolationError) as exc_info:
        guard_cuda_source(bug_src, cache=False)
    assert any(r.final_verdict == "UNSAFE" for r in exc_info.value.receipts)

    unsup_src = COHORT_C_UNSUP.read_text(encoding="utf-8")
    with pytest.raises(KernelGuardViolationError) as exc_unsup:
        guard_cuda_source(unsup_src, cache=False)
    assert any(r.final_verdict == "UNSUPPORTED_FAIL_CLOSED" for r in exc_unsup.value.receipts)


def test_verify_file_emits_zero_axiom_lean_cert(tmp_path: Path) -> None:
    receipts = verify_file(COHORT_B_SAFE, emit_lean_dir=tmp_path, cache=False)
    assert len(receipts) == 1
    r = receipts[0]
    assert r.final_verdict == "SAFE"
    assert r.lean_verified is True
    assert r.lean_zero_axioms is True
    assert Path(r.lean_cert_path).exists()


def test_cli_verify_exit_codes_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc_safe = cli_main(["verify", str(COHORT_B_SAFE), "--json"])
    assert rc_safe == 0
    data = json.loads(capsys.readouterr().out)
    assert data["receipts"][0]["final_verdict"] == "SAFE"

    rc_unsafe = cli_main(["verify", str(COHORT_C_BUG), "--json"])
    assert rc_unsafe == 1
    data_u = json.loads(capsys.readouterr().out)
    assert data_u["receipts"][0]["final_verdict"] == "UNSAFE"

    rc_unsup = cli_main(["verify", str(COHORT_C_UNSUP), "--json"])
    assert rc_unsup == 2
    _ = capsys.readouterr()

    rc_sum = cli_main(["audit-summary", "--json"])
    assert rc_sum == 0
    s_data = json.loads(capsys.readouterr().out)
    assert s_data["confusion_matrix_abc"]["catch_rate"] == 1.0

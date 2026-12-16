# SPDX-License-Identifier: MIT
"""Sealed SHA-256 manifests, confusion matrix, and paired bootstrap 95% CIs (n_boot = 5,000)."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kernelguard.cohorts import REPO_ROOT, KernelAuditTarget


def _portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


@dataclass(frozen=True)
class SealedFileEntry:
    """SHA-256 provenance entry for one sealed input .cu file."""

    path: str
    sha256: str
    size_bytes: int
    cohorts: list[str]
    kernels: list[str]


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate and 95% bootstrap confidence interval."""

    point: float
    ci95_low: float
    ci95_high: float
    n_samples: int
    n_boot: int


@dataclass(frozen=True)
class ConfusionMatrix:
    """Exact binary classification confusion matrix (Positive = UNSAFE / bug present)."""

    tp: int
    fp: int
    tn: int
    fn: int
    total: int
    catch_rate: float
    false_negative_rate: float
    false_positive_rate: float
    precision: float
    accuracy: float


def sha256_file(path: Path) -> tuple[str, int]:
    """Compute lowercase SHA-256 hex digest and byte length of a file (read-only)."""
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def build_sealed_manifest(
    targets: Sequence[KernelAuditTarget],
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Seal SHA-256 hashes of all target .cu files BEFORE running timed verification (Wall H5)."""
    by_path: dict[str, dict[str, Any]] = {}
    for t in targets:
        resolved = t.file_path.resolve()
        rel_key = _portable_path(resolved)
        if rel_key not in by_path:
            digest, nbytes = sha256_file(resolved)
            by_path[rel_key] = {
                "path": rel_key,
                "sha256": digest,
                "size_bytes": nbytes,
                "cohorts": [],
                "kernels": [],
            }
        entry = by_path[rel_key]
        if t.cohort not in entry["cohorts"]:
            entry["cohorts"].append(t.cohort)
        if t.kernel_name not in entry["kernels"]:
            entry["kernels"].append(t.kernel_name)

    entries = [
        asdict(
            SealedFileEntry(
                path=v["path"],
                sha256=v["sha256"],
                size_bytes=v["size_bytes"],
                cohorts=sorted(v["cohorts"]),
                kernels=list(v["kernels"]),
            )
        )
        for _, v in sorted(by_path.items(), key=lambda kv: str(kv[0]))
    ]
    manifest_body = json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    manifest_sha256 = hashlib.sha256(manifest_body).hexdigest()

    manifest: dict[str, Any] = {
        "schema_version": "kernelguard-manifest-v1",
        "sealed_utc": datetime.now(UTC).isoformat(),
        "manifest_sha256": manifest_sha256,
        "file_count": len(entries),
        "kernel_count": len(targets),
        "files": entries,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def verify_sealed_manifest(manifest: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify every file in a sealed manifest matches its pinned SHA-256 digest (0 byte drift)."""
    mismatches: list[str] = []
    for entry in manifest.get("files", []):
        raw_p = Path(entry["path"])
        p = raw_p if raw_p.is_absolute() else (REPO_ROOT / raw_p)
        if not p.exists():
            mismatches.append(f"MISSING: {p}")
            continue
        actual_sha, actual_size = sha256_file(p)
        if actual_sha != entry["sha256"] or actual_size != entry["size_bytes"]:
            mismatches.append(
                f"DRIFT: {p} expected {entry['sha256']} ({entry['size_bytes']} B), "
                f"got {actual_sha} ({actual_size} B)"
            )
    return len(mismatches) == 0, mismatches


def compute_confusion_matrix(pairs: Sequence[tuple[str, str]]) -> ConfusionMatrix:
    """Compute exact TP/FP/TN/FN over (expected_verdict, actual_verdict) pairs where Positive='UNSAFE'."""
    tp = fp = tn = fn = 0
    for expected, actual in pairs:
        if expected == "UNSAFE" and actual == "UNSAFE":
            tp += 1
        elif expected == "SAFE" and actual == "UNSAFE":
            fp += 1
        elif expected == "SAFE" and actual == "SAFE":
            tn += 1
        elif expected == "UNSAFE" and actual != "UNSAFE":
            fn += 1
        else:
            # e.g. SAFE predicted UNSUPPORTED_FAIL_CLOSED counts conservatively as FP
            fp += 1
    total = tp + fp + tn + fn
    catch_rate = (tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    fnr = (fn / (tp + fn)) if (tp + fn) > 0 else 0.0
    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 1.0
    accuracy = ((tp + tn) / total) if total > 0 else 1.0
    return ConfusionMatrix(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        total=total,
        catch_rate=catch_rate,
        false_negative_rate=fnr,
        false_positive_rate=fpr,
        precision=precision,
        accuracy=accuracy,
    )


def quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile over finite values (`0.0 <= q <= 1.0`)."""
    if not values:
        raise ValueError("quantile requires non-empty values")
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    pos = q * (len(xs) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def bootstrap_stat_ci(
    values: Sequence[float],
    stat_fn_name: str,
    *,
    n_boot: int = 5000,
    seed: int = 20261215,
) -> BootstrapCI:
    """Deterministic percentile bootstrap 95% CI for p50, p95, or mean."""
    xs = [float(v) for v in values]
    n = len(xs)
    if n == 0:
        raise ValueError("bootstrap requires non-empty values")

    def _eval(sample: list[float]) -> float:
        if stat_fn_name == "p50":
            return quantile(sample, 0.50)
        if stat_fn_name == "p95":
            return quantile(sample, 0.95)
        if stat_fn_name == "mean":
            return sum(sample) / len(sample)
        raise ValueError(f"unsupported stat_fn_name: {stat_fn_name}")

    point = _eval(xs)
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        draw = [xs[rng.randrange(n)] for _ in range(n)]
        boots.append(_eval(draw))
    boots.sort()
    return BootstrapCI(
        point=point,
        ci95_low=quantile(boots, 0.025),
        ci95_high=quantile(boots, 0.975),
        n_samples=n,
        n_boot=n_boot,
    )


def paired_bootstrap_speedup(
    dred_ns: Sequence[float],
    rebuild_ns: Sequence[float],
    *,
    n_boot: int = 5000,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Compute paired bootstrap 95% CIs for DRed-HB vs From-Scratch Rebuild latency and speedup."""
    n = len(dred_ns)
    if n == 0 or len(rebuild_ns) != n:
        raise ValueError("dred_ns and rebuild_ns must be non-empty and equal length")

    ratios = [r / max(d, 1.0) for d, r in zip(dred_ns, rebuild_ns, strict=True)]
    dred_p50 = bootstrap_stat_ci(dred_ns, "p50", n_boot=n_boot, seed=seed)
    dred_p95 = bootstrap_stat_ci(dred_ns, "p95", n_boot=n_boot, seed=seed + 1)
    reb_p50 = bootstrap_stat_ci(rebuild_ns, "p50", n_boot=n_boot, seed=seed + 2)
    reb_p95 = bootstrap_stat_ci(rebuild_ns, "p95", n_boot=n_boot, seed=seed + 3)

    # Paired bootstrap on identical trajectory index resamples for ratio of medians & median of ratios.
    rng = random.Random(seed + 4)
    boot_med_ratio: list[float] = []
    boot_p95_ratio: list[float] = []
    boot_ratio_of_medians: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        d_draw = [float(dred_ns[i]) for i in idxs]
        r_draw = [float(rebuild_ns[i]) for i in idxs]
        rat_draw = [ratios[i] for i in idxs]
        boot_med_ratio.append(quantile(rat_draw, 0.50))
        boot_p95_ratio.append(quantile(rat_draw, 0.95))
        boot_ratio_of_medians.append(quantile(r_draw, 0.50) / max(quantile(d_draw, 0.50), 1.0))

    return {
        "n_trajectories": n,
        "n_boot": n_boot,
        "seed": seed,
        "dred_per_edit_ns": {
            "p50": asdict(dred_p50),
            "p95": asdict(dred_p95),
        },
        "rebuild_per_edit_ns": {
            "p50": asdict(reb_p50),
            "p95": asdict(reb_p95),
        },
        "paired_speedup_ratio": {
            "p50": asdict(
                BootstrapCI(
                    point=quantile(ratios, 0.50),
                    ci95_low=quantile(boot_med_ratio, 0.025),
                    ci95_high=quantile(boot_med_ratio, 0.975),
                    n_samples=n,
                    n_boot=n_boot,
                )
            ),
            "p95": asdict(
                BootstrapCI(
                    point=quantile(ratios, 0.95),
                    ci95_low=quantile(boot_p95_ratio, 0.025),
                    ci95_high=quantile(boot_p95_ratio, 0.975),
                    n_samples=n,
                    n_boot=n_boot,
                )
            ),
            "ratio_of_p50s": asdict(
                BootstrapCI(
                    point=reb_p50.point / max(dred_p50.point, 1.0),
                    ci95_low=quantile(boot_ratio_of_medians, 0.025),
                    ci95_high=quantile(boot_ratio_of_medians, 0.975),
                    n_samples=n,
                    n_boot=n_boot,
                )
            ),
        },
    }

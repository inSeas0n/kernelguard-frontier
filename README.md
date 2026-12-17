<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="KernelGuard v1.0.0: Proof-Carrying Warp-Specialized and Async GPU Kernel Verifier" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/inSeas0n/kernelguard-frontier/releases/tag/v1.1.0"><img src="https://img.shields.io/github/v/release/inSeas0n/kernelguard-frontier?style=flat-square&color=1a73e8&label=Release" alt="Release v1.1.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25271728"><img src="https://img.shields.io/badge/v1.0.0_DOI-10.5281%2Fzenodo.25271728-1a73e8?style=flat-square" alt="v1.0.0 DOI"></a>
  <a href="https://github.com/inSeas0n/kernelguard-frontier/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/kernelguard-frontier/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT_%2F_CC0--1.0-188038?style=flat-square" alt="Licenses: MIT and CC0-1.0"></a>
  <a href="https://jordanendres.com/systems"><img src="https://img.shields.io/badge/Hub-jordanendres.com-7472fe?style=flat-square" alt="Systems Hub"></a>
  <a href="llms.txt"><img src="https://img.shields.io/badge/Agent_Index-llms.txt-0f9d58?style=flat-square" alt="Agent Index"></a>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar III · Formal Verification & Silicon](https://jordanendres.com/systems) · Related: [`dred-egglog`](https://github.com/inSeas0n/dred-egglog) · [`SphereLUT`](https://github.com/inSeas0n/SphereLUT) · [`Cone-RaBitQ`](https://github.com/inSeas0n/Cone-RaBitQ) · [`relu-cone-packing`](https://github.com/inSeas0n/relu-cone-packing) · [Agent Index](llms.txt) · [All Repos](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

# KernelGuard (`v1.1.0`): Proof-Carrying Warp-Specialized & Async GPU Kernel Verifier

**3-Stage Zero-TCB Formal Verifier for CUDA & Async PTX Kernels (`CGO_ENABLED=0` Go `DRed-HB` + Parametric `Z3` + Pure-`Init` Lean 4.37.0, Strictly `0 B` GPU)**

Author: **Jordan D. Endres** (`Independent Researcher`, ORCID [0009-0007-1081-324X](https://orcid.org/0009-0007-1081-324X), [jordanendres.com](https://jordanendres.com)) · **Technical Monograph (v1.0.0):** [PDF Preprint](https://github.com/inSeas0n/kernelguard-frontier/releases/download/v1.0.0/kernelguard-frontier-v1.0.0.pdf) · [LaTeX Source](paper/main.tex)

> **Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.

---

## Why KernelGuard?

Modern warp-specialized GPU kernels rely on `cp.async.wait_group N`, `mbarrier.{init, arrive.expect_tx, try_wait.parity}` ring buffers, `fence.proxy.async.shared::cta`, `extern __shared__` pointer-offset slicing, and `__shfl_*_sync` butterflies. Existing verifiers either trust uncertified per-kernel SMT solver outputs, unroll concrete shapes, or rebuild happens-before graphs from scratch on every edit.

**KernelGuard** closes all three walls on CPU (`0 B` GPU VRAM):
1. **Zero-Dep Go `DRed-HB` Engine (`go/`):** `CGO_ENABLED=0` CUDA/PTX lifter + incremental decremental happens-before (`DRed-HB`) + 5 Well-Formedness checks (`WF1`–`WF5`, fail-closed on unsupported constructs).
2. **Parametric Z3 SMT Oracle (`src/kernelguard/z3_oracle.py`):** Discharges quantified `(tid1, tid2, k1, k2, M, K, d, S)` race, deadlock, and SMEM-aliasing queries with concrete `SAT` counterexamples.
3. **Zero-Axiom Pure-`Init` Lean 4.37.0 Certificates (`lean/` + `go/internal/leanemit/`):** Emits standalone per-kernel Lean 4.37.0 proof objects with **zero Mathlib, zero `sorryAx`, zero `native_decide`, and literally empty `#print axioms`**, removing both Go and Z3 from the Trusted Computing Base.

---

## 1-Line Drop-In Quickstart (CLI & Python / NVRTC / PyTorch / CuPy)

### Install (Zero GPU Required)
```bash
uv sync --extra dev
```

### Drop-In CLI (Exit `0` = `SAFE`, `1` = `UNSAFE`, `2` = `UNSUPPORTED_FAIL_CLOSED`)
```bash
# Fast 2-stage Go DRed-HB + Z3 check (~15 ms p50)
uv run --no-sync kernelguard verify bench/templates/cohort_b/b1_cp_async_s2_gemm.cu

# Full 3-stage verification + standalone zero-axiom Lean 4.37.0 certificate emission
uv run --no-sync kernelguard verify bench/templates/cohort_b/b1_cp_async_s2_gemm.cu --emit-lean out_certs/

# JSON output for CI pipelines & sealed Phase-1 summary
uv run --no-sync kernelguard verify path/to/kernel.cu --json
uv run --no-sync kernelguard audit-summary
```

### 1-Line Drop-In NVRTC / PyTorch `load_inline` / CuPy Compile Gate
```python
from kernelguard import guard_cuda_source, verify_file

# Blocks compilation with KernelGuardViolationError + Z3 witness on UNSAFE or unsupported constructs;
# caches verified source hashes in-process (< 1 ms on repeat calls).
safe_cuda = guard_cuda_source(raw_cuda_source)

# Or emit a standalone zero-axiom Lean 4.37.0 proof certificate on disk:
receipts = verify_file("my_kernel.cu", emit_lean_dir="certs/")
```

---

## Sealed Phase-0 & Phase-1 Verification Results (`0 B` GPU)

All results below are pinned by SHA-256 in `bench/sealed_manifest.json` (`ba11767cde2a447a2b7dea9d2db10acb8c093947ff36828ef08b590634d9c7dd`, `manifest_verified_zero_drift: true`) over self-contained repo-relative snapshots (`bench/cohort_a_snapshots/`, `bench/templates/`) and recorded in `bench/phase1_audit_results.json` and `bench/dred_retract_bench.json`:

| Verification Axis | Measured Outcome |
| :--- | :--- |
| **Phase-0 Lean 4.37.0 Meta-Theory (`T1`–`T4`)** | **`32 / 32`** audited theorems (`11` literally empty-axiom, `21` strictly `<= {propext, Classical.choice, Quot.sound}`, `0` Mathlib, `0` `sorryAx`) + **`9 / 9`** failing negative controls (`rc = 1`) |
| **Cohort A (`23` real `sm_89` kernels)** | **`22` `SAFE`** (including explicit parametric precondition `blockDim.x <= 128` on `SphereLUT/build_lut_generic_f32_kernel`) + **`1` genuine real-world WAR race caught & Lean-refuted** (`relu-cone-packing/asym_cone_grad_tile_sm89`) |
| **Cohort B (`6` canonical `sm_80..100` async templates)** | **`6 / 6` `SAFE`** (`cp.async.wait_group (S-2)`, `mbarrier` ring, `fence.proxy.async`, `__shfl_xor_sync` butterfly) |
| **Cohort C (`13` adversarial bug classes + `1` fail-closed probe)** | **`13 / 13` `UNSAFE` (`100.0%` catch rate, `0` FN)** + **`1 / 1` `UNSUPPORTED_FAIL_CLOSED`** |
| **Combined Confusion Matrix (`A+B+C`, `42` kernels)** | **`TP = 14, FP = 0, TN = 28, FN = 0`** (`100.0%` precision, `100.0%` catch, `100.0%` Go-Z3 parity, **`42 / 42` zero-axiom Lean 4.37.0 certs verified**) |
| **Per-Kernel Latency (`p50` / `p95`)** | Go `DRed-HB`: **`1.57 ms`** / `8.25 ms` · Z3 SMT: **`14.89 ms`** / `49.97 ms` · Standalone Lean 4.37.0 cert: **`450.3 ms`** / `542.4 ms` (`max 594.8 ms`) |
| **`DRed-HB` Incremental Retraction (`100` traj × `20` edits, `n_boot = 5,000`)** | **`217.3 ns`** vs. `7,060.7 ns` rebuild (`p50`) -> **`35.4x` paired `p50` speedup** (`95% CI [31.5x, 38.3x]`), **`258.0x` `p95` speedup**, **`0` ghost HB edges**, `100%` exact parity |

---

## v1.1.0 Go `DRed-HB` Performance (Wave G5-FrontierVNext)

`v1.1.0` upgrades `DRed-HB` with flat `noscan` bitset workspaces, zero-allocation steady-state retraction, and optional `GOEXPERIMENT=simd` AVX-512 kernels (10-round ABBA vs. `v1.0.0`, Ryzen 7 9800X3D, `0` external Go deps, 100% Lean/Z3 parity):

| Benchmark | `v1.0.0` (`v1`) | `v1.1.0` (`v1`) | `v1.1.0` (`v4+simd`) | Allocs (`v1.0.0 -> v1.1.0`) |
| :--- | :---: | :---: | :---: | :---: |
| `DRedRetractRestore16StageLoop` | `67.37 us` | **`1.00 us` (`67.3x`)** | **`0.96 us` (`70.0x`, `p=1.83e-4`)** | **`403 -> 0`** (`29.3 KB -> 0 B`) |
| `DRedRetractRestore24StageLoop` | `973.2 us` | **`18.60 us` (`52.3x`)** | **`18.11 us` (`53.7x`, `p=1.83e-4`)** | **`10,274 -> 0`** (`985 KB -> 0 B`) |

```bash
# Opt-in AVX-512 build (Go 1.27+, strictly CGO_ENABLED=0, kernel32.dll-only on Windows)
CGO_ENABLED=0 GOAMD64=v4 GOEXPERIMENT=simd go -C go build -trimpath -o ../build/kernelguard ./cmd/kernelguard
```

---

## Reproducing All Checks Locally (`0 B` GPU)

```bash
# 1. Go zero-dep engine & randomized barrier-retraction fuzz/unit tests
CGO_ENABLED=0 go -C go test -v ./...

# 2. Lean 4.37.0 Pure-Init T1-T4 meta-theory & axiom audit
lake -d lean build
lake -d lean env lean -D warningAsError=true -D warn.sorry=true lean/VerifyAxioms.lean

# 3. Full Python test suite (Phase-0 Lean+Z3, Phase-1 3-cohort pipeline, Drop-In Shim & CLI)
uv run --no-sync python -m pytest -v
```

---

## Licensing & Acknowledgments

- **Code (`go/`, `src/`, `bench/*.py`, `tests/`):** `MIT` (verbatim SPDX in [LICENSE](LICENSE)).
- **Formal Proofs, Certificates & Sealed Audit Data (`lean/`, `bench/certs/`, `bench/*.json`):** `CC0-1.0` (verbatim SPDX in [LICENSE-DATA-CC0](LICENSE-DATA-CC0)).
- **Technical Monograph & Paper Sources (`paper/`):** `CC-BY-4.0` (verbatim SPDX in [LICENSE-DOCS-CC-BY-4.0](LICENSE-DOCS-CC-BY-4.0)).
- **AI Assistance Disclosure:** Developed with AI assistance from **Gemini 4 Neon xHigh**; all mathematical theorems, SMT witnesses, emitted Lean 4.37.0 proof objects, and Go/Python verification tests were machine-checked independently on CPU.

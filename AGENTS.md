# KernelGuard Agent Invariants

- **Strict `0 B` GPU Wall (`H1`):** Run all Go, Z3, Python, and Lean 4.37.0 verification strictly on CPU (`CUDA_VISIBLE_DEVICES="-1"`).
- **Zero-TCB Pure-`Init` Lean 4.37.0 (`H2`):** Every `.lean` proof and emitted certificate must compile standalone under `lean -D warningAsError=true -D warn.sorry=true` with `0` Mathlib, `0` `sorryAx`, `0` `native_decide`; emitted per-kernel certs must report empty `#print axioms`.
- **Fail-Closed Soundness (`H3`):** Never return `SAFE` unless `WF1`–`WF5` pass and Go `DRed-HB` + Z3 agree `SAFE`; unsupported constructs must return `UNSUPPORTED_FAIL_CLOSED`.
- **Zero-Dep Go (`H4`):** Keep `go/go.mod` strictly stdlib-only and build with `CGO_ENABLED=0`.
- **Self-Contained Benchmarks:** Cohort A `.cu` snapshots live under `bench/cohort_a_snapshots/` with portable repo-relative POSIX paths in `bench/sealed_manifest.json` (zero hardcoded workstation paths).
- **Verify:** `CGO_ENABLED=0 go -C go test ./...`, `lake -d lean build`, `uv run --no-sync ruff check src tests bench`, `uv run --no-sync python -m pytest -v`.

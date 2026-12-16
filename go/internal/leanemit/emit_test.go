// SPDX-License-Identifier: MIT
package leanemit

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inSeas0n/kernelguard-frontier/go/internal/dredhb"
	"github.com/inSeas0n/kernelguard-frontier/go/internal/lifter"
)

func verifyStandaloneLeanZeroAxiom(t *testing.T, leanSrc, expectedThm string) {
	t.Helper()
	leanBin, err := exec.LookPath("lean")
	if err != nil {
		t.Fatalf("lean binary not found on PATH: %v", err)
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "cert.lean")
	if err := os.WriteFile(path, []byte(leanSrc), 0o644); err != nil {
		t.Fatalf("write cert.lean: %v", err)
	}
	cmd := exec.Command(leanBin, "-D", "warningAsError=true", "-D", "warn.sorry=true", path)
	cmd.Env = append(os.Environ(), "CUDA_VISIBLE_DEVICES=-1")
	outBytes, err := cmd.CombinedOutput()
	out := string(outBytes)
	if err != nil {
		t.Fatalf("lean failed (%v):\n--- SOURCE ---\n%s\n--- OUTPUT ---\n%s", err, leanSrc, out)
	}
	wantAxiomLine := "'" + expectedThm + "' does not depend on any axioms"
	if !strings.Contains(out, wantAxiomLine) {
		t.Fatalf("emitted certificate is NOT empty-axiom! want %q in:\n%s\n--- SOURCE ---\n%s",
			wantAxiomLine, out, leanSrc)
	}
	if strings.Contains(out, "sorryAx") || strings.Contains(out, "Lean.ofReduceBool") || strings.Contains(out, "Lean.trustCompiler") {
		t.Fatalf("disallowed axiom in Lean output:\n%s", out)
	}
}

func TestEmitAndLeanVerifySafeCohortACerts(t *testing.T) {
	cases := []struct {
		file   string
		kernel string
	}{
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_kernels.cu"), "int4_dequant_gemv_sm89"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_kernels.cu"), "fused_silu_fwht_k4lut_pass1_sm89"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "Cone-RaBitQ", "cone_golay_sm89.cu"), "k_cone_g24_050b_scan"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "ez-lattice", "ez_lattice_sm89.cu"), "k_ez_kv_fused_attn_decode"},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "relu-cone-packing", "relu_cone_sm89.cu"), "fused_jumprelu_encode_sm89"},
	}

	for _, tc := range cases {
		if _, err := os.Stat(tc.file); err != nil {
			t.Skipf("sibling file absent: %s", tc.file)
		}
		k, err := lifter.LiftKernelFromFile(tc.file, tc.kernel)
		if err != nil {
			t.Fatalf("lift %s: %v", tc.kernel, err)
		}
		eng, err := dredhb.NewEngine(k)
		if err != nil {
			t.Fatalf("engine %s: %v", tc.kernel, err)
		}
		rep := eng.Report()
		if rep.Verdict != dredhb.VerdictSafe {
			t.Fatalf("%s unexpectedly %s", tc.kernel, rep.Verdict)
		}
		src, thm, err := EmitKernelLean(k, rep, EmitOptions{})
		if err != nil {
			t.Fatalf("EmitKernelLean(%s): %v", tc.kernel, err)
		}
		verifyStandaloneLeanZeroAxiom(t, src, thm)
	}
}

func TestEmitAndLeanVerifyRetractedUnsafeRefutation(t *testing.T) {
	// Lift real int4_dequant_gemv_sm89, retract barrier 1 (RAW barrier), emit Lean schedule refutation!
	path := filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_kernels.cu")
	if _, err := os.Stat(path); err != nil {
		t.Skipf("sibling file absent: %s", path)
	}
	k, err := lifter.LiftKernelFromFile(path, "int4_dequant_gemv_sm89")
	if err != nil {
		t.Fatalf("lift: %v", err)
	}
	eng, err := dredhb.NewEngine(k)
	if err != nil {
		t.Fatalf("engine: %v", err)
	}
	if err := eng.RetractBarrier(1); err != nil {
		t.Fatalf("retract: %v", err)
	}
	rep := eng.Report()
	if rep.Verdict != dredhb.VerdictUnsafe {
		t.Fatalf("expected UNSAFE after retracting barrier 1, got %s", rep.Verdict)
	}
	src, thm, err := EmitKernelLean(k, rep, EmitOptions{})
	if err != nil {
		t.Fatalf("EmitKernelLean: %v", err)
	}
	verifyStandaloneLeanZeroAxiom(t, src, thm)
}

func TestEmitAndLeanVerifyRealAsymConeWarRefutation(t *testing.T) {
	path := filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "relu-cone-packing", "relu_cone_sm89.cu")
	if _, err := os.Stat(path); err != nil {
		t.Skipf("sibling file absent: %s", path)
	}
	k, err := lifter.LiftKernelFromFile(path, "asym_cone_grad_tile_sm89")
	if err != nil {
		t.Fatalf("lift: %v", err)
	}
	eng, err := dredhb.NewEngine(k)
	if err != nil {
		t.Fatalf("engine: %v", err)
	}
	rep := eng.Report()
	if rep.Verdict != dredhb.VerdictUnsafe {
		t.Fatalf("expected UNSAFE on real s_warp_red WAR race, got %s", rep.Verdict)
	}
	src, thm, err := EmitKernelLean(k, rep, EmitOptions{})
	if err != nil {
		t.Fatalf("EmitKernelLean: %v", err)
	}
	verifyStandaloneLeanZeroAxiom(t, src, thm)
}

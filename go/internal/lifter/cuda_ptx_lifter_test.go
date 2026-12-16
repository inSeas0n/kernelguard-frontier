// SPDX-License-Identifier: MIT
package lifter

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/inSeas0n/kernelguard-frontier/go/internal/ir"
)

func TestLiftRealCohortAKernelsReadOnly(t *testing.T) {
	cases := []struct {
		path       string
		kernelName string
		minBar     int
		wantDyn    bool
	}{
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_kernels.cu"), "int4_dequant_gemv_sm89", 2, false},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_kernels.cu"), "spherelut_2b_warpshfl_wide_sm89", 1, false},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_kernels.cu"), "nr16_kstage_smem128_i8_sm89", 3, false},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_kernels.cu"), "fused_silu_fwht_k4lut_pass1_sm89", 4, false},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_kernels.cu"), "mips_05b_lmhead_stage1_sm89", 2, true},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_decode.cu"), "rmsnorm_f32_kernel", 2, false},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "SphereLUT", "spherelut_sm89_decode.cu"), "build_lut_generic_f32_kernel", 1, false},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "Cone-RaBitQ", "cone_golay_sm89.cu"), "k_lop3_g24_parity_32x", 0, false},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "Cone-RaBitQ", "cone_golay_sm89.cu"), "k_cone_g24_050b_scan", 1, false},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "relu-cone-packing", "relu_cone_sm89.cu"), "asym_cone_grad_tile_sm89", 9, true},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "ez-lattice", "ez_lattice_sm89.cu"), "k_ez_score_byte_lut16", 1, true},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "ez-lattice", "ez_lattice_sm89.cu"), "k_ez_compact_survivors", 0, false},
		{filepath.Join("..", "..", "..", "bench", "cohort_a_snapshots", "ez-lattice", "ez_lattice_sm89.cu"), "k_ez_kv_fused_attn_decode", 3, false},
	}

	for _, tc := range cases {
		if _, err := os.Stat(tc.path); err != nil {
			t.Skipf("sibling repo file not present: %s", tc.path)
		}
		k, err := LiftKernelFromFile(tc.path, tc.kernelName)
		if err != nil {
			t.Fatalf("LiftKernelFromFile(%s, %s) failed: %v", filepath.Base(tc.path), tc.kernelName, err)
		}
		if k.HasUnsupported {
			t.Fatalf("real kernel %s unexpectedly marked unsupported: %v", tc.kernelName, k.UnsupportedReasons)
		}
		if k.HasDynamicSmem != tc.wantDyn {
			t.Errorf("%s: HasDynamicSmem=%v, want %v", tc.kernelName, k.HasDynamicSmem, tc.wantDyn)
		}
		barCount := 0
		for _, ev := range k.Events {
			if ev.Kind == ir.EventBarrier {
				barCount++
			}
		}
		if barCount < tc.minBar {
			t.Errorf("%s: got %d barriers, want >= %d", tc.kernelName, barCount, tc.minBar)
		}
		if tc.kernelName == "asym_cone_grad_tile_sm89" {
			if len(k.Regions) != 4 {
				t.Errorf("asym_cone_grad_tile_sm89: got %d dynamic SMEM regions (%+v), want 4", len(k.Regions), k.Regions)
			}
		}
		if tc.kernelName == "build_lut_generic_f32_kernel" {
			if len(k.Preconditions) == 0 {
				t.Errorf("build_lut_generic_f32_kernel: expected discovered blockDim.x <= 128 launch precondition")
			}
		}
	}
}

func TestLiftFailClosedUnsupported(t *testing.T) {
	src := `
extern "C" __global__ void bad_unsupported(int* out, const int* idx) {
    __shared__ int s[128];
    s[idx[threadIdx.x]] = threadIdx.x;
    cooperative_groups::this_grid().sync();
    out[threadIdx.x] = s[threadIdx.x];
}
`
	ks, err := LiftSource(src, "synthetic.cu", "")
	if err != nil {
		t.Fatalf("LiftSource failed: %v", err)
	}
	if len(ks) != 1 || !ks[0].HasUnsupported {
		t.Fatalf("expected fail-closed HasUnsupported=true, got %+v", ks)
	}
}

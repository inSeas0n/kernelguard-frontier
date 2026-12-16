// SPDX-License-Identifier: MIT
// Package lifter implements a zero-dependency, fail-closed CUDA (.cu) and inline PTX
// synchronization lifter into KernelGuard-IR.
package lifter

import (
	"fmt"
	"os"
	"regexp"
	"strconv"
	"strings"

	"github.com/inSeas0n/kernelguard-frontier/go/internal/ir"
)

// HelperSummary captures synchronization and pointer access behavior of a __device__ helper.
type HelperSummary struct {
	Name              string
	Params            []string
	HasWarpSync       bool
	WarpSyncMasks     []string
	HasInlinePTX      bool
	HasUnsupported    bool
	UnsupportedReason string
	ReadsParamIdx     map[int]bool
	WritesParamIdx    map[int]bool
}

// LiftFile reads a CUDA .cu file (read-only) and lifts every __global__ kernel in it.
func LiftFile(path string) ([]*ir.KernelIR, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", path, err)
	}
	return LiftSource(string(data), path, ir.HashBytes(data))
}

// LiftKernelFromFile reads a CUDA .cu file and lifts a single named __global__ kernel.
func LiftKernelFromFile(path, kernelName string) (*ir.KernelIR, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", path, err)
	}
	sha256Hex := ir.HashBytes(data)
	cleaned := stripCommentsPreserveLines(string(data))
	expanded := expandLocalMacros(cleaned)
	helpers := scanDeviceHelpers(expanded)
	globals := findGlobalKernels(expanded)
	names := make([]string, 0, len(globals))
	for _, g := range globals {
		names = append(names, g.name)
		if g.name == kernelName {
			return liftSingleKernel(g, helpers, path, sha256Hex)
		}
	}
	return nil, fmt.Errorf("kernel %q not found in %s (found: %v)", kernelName, path, names)
}

// LiftSource lifts all __global__ kernels from raw CUDA source text.
func LiftSource(rawSrc, sourceFile, sha256Hex string) ([]*ir.KernelIR, error) {
	if sha256Hex == "" {
		sha256Hex = ir.HashBytes([]byte(rawSrc))
	}
	cleaned := stripCommentsPreserveLines(rawSrc)
	expanded := expandLocalMacros(cleaned)
	helpers := scanDeviceHelpers(expanded)

	globals := findGlobalKernels(expanded)
	if len(globals) == 0 {
		return nil, fmt.Errorf("no __global__ kernels found in %s", sourceFile)
	}
	out := make([]*ir.KernelIR, 0, len(globals))
	for _, g := range globals {
		k, err := liftSingleKernel(g, helpers, sourceFile, sha256Hex)
		if err != nil {
			return nil, fmt.Errorf("lift %s: %w", g.name, err)
		}
		out = append(out, k)
	}
	return out, nil
}

// stripCommentsPreserveLines removes // and /* */ comments while keeping string literals
// intact and preserving exact newline counts so 1-based line numbers remain accurate.
func stripCommentsPreserveLines(src string) string {
	var b strings.Builder
	b.Grow(len(src))
	n := len(src)
	inStr := false
	inChar := false
	inLine := false
	inBlock := false
	for i := 0; i < n; i++ {
		c := src[i]
		if inLine {
			if c == '\n' {
				inLine = false
				b.WriteByte('\n')
			} else {
				b.WriteByte(' ')
			}
			continue
		}
		if inBlock {
			if c == '*' && i+1 < n && src[i+1] == '/' {
				inBlock = false
				b.WriteString("  ")
				i++
			} else if c == '\n' {
				b.WriteByte('\n')
			} else {
				b.WriteByte(' ')
			}
			continue
		}
		if inStr {
			b.WriteByte(c)
			if c == '\\' && i+1 < n {
				i++
				b.WriteByte(src[i])
			} else if c == '"' {
				inStr = false
			}
			continue
		}
		if inChar {
			b.WriteByte(c)
			if c == '\\' && i+1 < n {
				i++
				b.WriteByte(src[i])
			} else if c == '\'' {
				inChar = false
			}
			continue
		}
		if c == '"' {
			inStr = true
			b.WriteByte(c)
			continue
		}
		if c == '\'' {
			inChar = true
			b.WriteByte(c)
			continue
		}
		if c == '/' && i+1 < n {
			if src[i+1] == '/' {
				inLine = true
				b.WriteString("  ")
				i++
				continue
			}
			if src[i+1] == '*' {
				inBlock = true
				b.WriteString("  ")
				i++
				continue
			}
		}
		b.WriteByte(c)
	}
	return b.String()
}

type macroDef struct {
	name   string
	params []string
	isFunc bool
	body   string
}

var (
	reDefineFunc = regexp.MustCompile(`^\s*#\s*define\s+([A-Za-z_]\w*)\(([^)]*)\)\s*(.*)$`)
	reDefineObj  = regexp.MustCompile(`^\s*#\s*define\s+([A-Za-z_]\w*)\s+(.*)$`)
	reUndef      = regexp.MustCompile(`^\s*#\s*undef\s+([A-Za-z_]\w*)`)
)

// expandLocalMacros performs single-pass in-file #define/#undef expansion so macro-wrapped
// SMEM accesses (e.g. INT4_U32_STEP, PROCESS_PAIR, NR16_ACCUM_W) are visible to the lifter.
func expandLocalMacros(src string) string {
	lines := strings.Split(src, "\n")
	macros := make(map[string]macroDef)
	var out []string

	for i := 0; i < len(lines); i++ {
		line := lines[i]
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "#") {
			// Join backslash-continued preprocessor lines while preserving line count.
			joined := line
			extraLines := 0
			for strings.HasSuffix(strings.TrimRight(joined, " \t\r"), "\\") && i+1 < len(lines) {
				joined = strings.TrimSuffix(strings.TrimRight(joined, " \t\r"), "\\") + " " + lines[i+1]
				i++
				extraLines++
			}
			if m := reUndef.FindStringSubmatch(joined); m != nil {
				delete(macros, m[1])
			} else if m := reDefineFunc.FindStringSubmatch(joined); m != nil {
				var params []string
				for _, p := range strings.Split(m[2], ",") {
					p = strings.TrimSpace(p)
					if p != "" {
						params = append(params, p)
					}
				}
				macros[m[1]] = macroDef{name: m[1], params: params, isFunc: true, body: strings.TrimSpace(m[3])}
			} else if m := reDefineObj.FindStringSubmatch(joined); m != nil {
				macros[m[1]] = macroDef{name: m[1], isFunc: false, body: strings.TrimSpace(m[2])}
			}
			out = append(out, "")
			for k := 0; k < extraLines; k++ {
				out = append(out, "")
			}
			continue
		}
		expanded := applyMacrosToLine(line, macros)
		out = append(out, expanded)
	}
	return strings.Join(out, "\n")
}

func applyMacrosToLine(line string, macros map[string]macroDef) string {
	if len(macros) == 0 {
		return line
	}
	res := line
	// Bounded 2-pass expansion prevents infinite self-recursion.
	for pass := 0; pass < 2; pass++ {
		changed := false
		for name, md := range macros {
			if !strings.Contains(res, name) {
				continue
			}
			if md.isFunc {
				next, did := expandFuncMacro(res, md)
				if did {
					res = next
					changed = true
				}
			} else {
				re := regexp.MustCompile(`\b` + regexp.QuoteMeta(name) + `\b`)
				next := re.ReplaceAllString(res, md.body)
				if next != res {
					res = next
					changed = true
				}
			}
		}
		if !changed {
			break
		}
	}
	return res
}

func expandFuncMacro(s string, md macroDef) (string, bool) {
	var b strings.Builder
	changed := false
	i := 0
	for i < len(s) {
		idx := strings.Index(s[i:], md.name)
		if idx < 0 {
			b.WriteString(s[i:])
			break
		}
		pos := i + idx
		// Ensure word boundary before name.
		if pos > 0 && isIdentChar(s[pos-1]) {
			b.WriteString(s[i : pos+len(md.name)])
			i = pos + len(md.name)
			continue
		}
		after := pos + len(md.name)
		for after < len(s) && (s[after] == ' ' || s[after] == '\t') {
			after++
		}
		if after >= len(s) || s[after] != '(' {
			b.WriteString(s[i : pos+len(md.name)])
			i = pos + len(md.name)
			continue
		}
		// Parse balanced arguments.
		depth := 0
		endParen := -1
		var args []string
		argStart := after + 1
		for j := after; j < len(s); j++ {
			switch s[j] {
			case '(':
				depth++
			case ')':
				depth--
				if depth == 0 {
					args = append(args, strings.TrimSpace(s[argStart:j]))
					endParen = j
				}
			case ',':
				if depth == 1 {
					args = append(args, strings.TrimSpace(s[argStart:j]))
					argStart = j + 1
				}
			}
			if endParen >= 0 {
				break
			}
		}
		if endParen < 0 || (len(md.params) > 0 && len(args) != len(md.params)) {
			b.WriteString(s[i : pos+len(md.name)])
			i = pos + len(md.name)
			continue
		}
		b.WriteString(s[i:pos])
		body := md.body
		for pi, pname := range md.params {
			re := regexp.MustCompile(`\b` + regexp.QuoteMeta(pname) + `\b`)
			body = re.ReplaceAllString(body, args[pi])
		}
		b.WriteString(body)
		i = endParen + 1
		changed = true
	}
	return b.String(), changed
}

func isIdentChar(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'
}

type rawFunc struct {
	name      string
	paramsRaw string
	body      string
	startLine int
	endLine   int
	bodyLine  int
}

var (
	reGlobalDecl = regexp.MustCompile(`__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?void\s+([A-Za-z_]\w*)\s*\(`)
	reDeviceDecl = regexp.MustCompile(`__device__\s+(?:__forceinline__\s+|inline\s+)?[A-Za-z_][\w\s\*&:<>]*?\s+([A-Za-z_]\w*)\s*\(`)
)

func lineOfOffset(src string, off int) int {
	if off < 0 {
		return 1
	}
	if off > len(src) {
		off = len(src)
	}
	return strings.Count(src[:off], "\n") + 1
}

func findBalancedDelim(src string, openPos int, openCh, closeCh byte) int {
	if openPos < 0 || openPos >= len(src) || src[openPos] != openCh {
		return -1
	}
	depth := 0
	inStr := false
	inChar := false
	for i := openPos; i < len(src); i++ {
		c := src[i]
		if inStr {
			if c == '\\' {
				i++
			} else if c == '"' {
				inStr = false
			}
			continue
		}
		if inChar {
			if c == '\\' {
				i++
			} else if c == '\'' {
				inChar = false
			}
			continue
		}
		if c == '"' {
			inStr = true
			continue
		}
		if c == '\'' {
			inChar = true
			continue
		}
		if c == openCh {
			depth++
		} else if c == closeCh {
			depth--
			if depth == 0 {
				return i
			}
		}
	}
	return -1
}

func findGlobalKernels(src string) []rawFunc {
	matches := reGlobalDecl.FindAllStringSubmatchIndex(src, -1)
	var out []rawFunc
	for _, m := range matches {
		name := src[m[2]:m[3]]
		openParen := m[1] - 1
		closeParen := findBalancedDelim(src, openParen, '(', ')')
		if closeParen < 0 {
			continue
		}
		paramsRaw := src[openParen+1 : closeParen]
		bracePos := closeParen + 1
		for bracePos < len(src) && (src[bracePos] == ' ' || src[bracePos] == '\t' || src[bracePos] == '\r' || src[bracePos] == '\n') {
			bracePos++
		}
		if bracePos >= len(src) || src[bracePos] != '{' {
			continue // forward declaration only
		}
		closeBrace := findBalancedDelim(src, bracePos, '{', '}')
		if closeBrace < 0 {
			continue
		}
		out = append(out, rawFunc{
			name:      name,
			paramsRaw: paramsRaw,
			body:      src[bracePos+1 : closeBrace],
			startLine: lineOfOffset(src, m[0]),
			endLine:   lineOfOffset(src, closeBrace),
			bodyLine:  lineOfOffset(src, bracePos),
		})
	}
	return out
}

var (
	reWarpShflCall = regexp.MustCompile(`\b(__shfl(?:_down|_up|_xor)?_sync|__ballot_sync|__syncwarp)\s*\(([^;)]*)\)`)
	reAsmBlock     = regexp.MustCompile(`\basm(?:\s+volatile)?\s*\(`)
)

func scanDeviceHelpers(src string) map[string]*HelperSummary {
	helpers := make(map[string]*HelperSummary)
	matches := reDeviceDecl.FindAllStringSubmatchIndex(src, -1)
	for _, m := range matches {
		name := src[m[2]:m[3]]
		openParen := m[1] - 1
		closeParen := findBalancedDelim(src, openParen, '(', ')')
		if closeParen < 0 {
			continue
		}
		paramsRaw := src[openParen+1 : closeParen]
		bracePos := closeParen + 1
		for bracePos < len(src) && (src[bracePos] == ' ' || src[bracePos] == '\t' || src[bracePos] == '\r' || src[bracePos] == '\n') {
			bracePos++
		}
		if bracePos >= len(src) || src[bracePos] != '{' {
			continue
		}
		closeBrace := findBalancedDelim(src, bracePos, '{', '}')
		if closeBrace < 0 {
			continue
		}
		body := src[bracePos+1 : closeBrace]
		params := parseKernelParams(paramsRaw)
		hs := &HelperSummary{
			Name:           name,
			Params:         make([]string, len(params)),
			ReadsParamIdx:  make(map[int]bool),
			WritesParamIdx: make(map[int]bool),
		}
		for i, p := range params {
			hs.Params[i] = p.Name
			if p.IsPointer && p.Name != "" {
				reRead := regexp.MustCompile(`\b` + regexp.QuoteMeta(p.Name) + `\s*\[`)
				reWrite := regexp.MustCompile(`\b` + regexp.QuoteMeta(p.Name) + `\s*\[[^\]]*\]\s*(?:\+|-|\*|\/)?=`)
				if reWrite.MatchString(body) {
					hs.WritesParamIdx[i] = true
				}
				if reRead.MatchString(body) {
					hs.ReadsParamIdx[i] = true
				}
			}
		}
		for _, sm := range reWarpShflCall.FindAllStringSubmatch(body, -1) {
			hs.HasWarpSync = true
			args := splitTopLevelCommas(sm[2])
			if len(args) > 0 {
				hs.WarpSyncMasks = append(hs.WarpSyncMasks, strings.TrimSpace(args[0]))
			}
		}
		if reAsmBlock.MatchString(body) {
			hs.HasInlinePTX = true
		}
		helpers[name] = hs
	}
	// Propagate transitive helper reads/shuffles (one level covers accum_u4_d8 -> signed_lut_lookup, etc.).
	for pass := 0; pass < 2; pass++ {
		for _, m := range matches {
			name := src[m[2]:m[3]]
			hs := helpers[name]
			if hs == nil {
				continue
			}
			openParen := m[1] - 1
			closeParen := findBalancedDelim(src, openParen, '(', ')')
			if closeParen < 0 {
				continue
			}
			bracePos := closeParen + 1
			for bracePos < len(src) && (src[bracePos] == ' ' || src[bracePos] == '\t' || src[bracePos] == '\r' || src[bracePos] == '\n') {
				bracePos++
			}
			if bracePos >= len(src) || src[bracePos] != '{' {
				continue
			}
			closeBrace := findBalancedDelim(src, bracePos, '{', '}')
			if closeBrace < 0 {
				continue
			}
			body := src[bracePos+1 : closeBrace]
			for calleeName, callee := range helpers {
				if calleeName == name || !strings.Contains(body, calleeName+"(") {
					continue
				}
				if callee.HasWarpSync {
					hs.HasWarpSync = true
					hs.WarpSyncMasks = append(hs.WarpSyncMasks, callee.WarpSyncMasks...)
				}
				if callee.HasInlinePTX {
					hs.HasInlinePTX = true
				}
				for pi, pname := range hs.Params {
					if pname == "" {
						continue
					}
					if strings.Contains(body, pname) {
						if len(callee.ReadsParamIdx) > 0 {
							hs.ReadsParamIdx[pi] = true
						}
						if len(callee.WritesParamIdx) > 0 {
							hs.WritesParamIdx[pi] = true
						}
					}
				}
			}
		}
	}
	return helpers
}

func parseKernelParams(raw string) []ir.KernelParam {
	parts := splitTopLevelCommas(raw)
	out := make([]ir.KernelParam, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" || p == "void" {
			continue
		}
		isConst := strings.Contains(p, "const ")
		isRestrict := strings.Contains(p, "__restrict__")
		isPtr := strings.Contains(p, "*") || strings.Contains(p, "[")
		cleaned := strings.ReplaceAll(p, "__restrict__", " ")
		// Strip trailing array dims like `w[12]`
		if idx := strings.Index(cleaned, "["); idx >= 0 {
			cleaned = cleaned[:idx]
		}
		toks := strings.Fields(cleaned)
		if len(toks) == 0 {
			continue
		}
		name := strings.TrimLeft(toks[len(toks)-1], "*&")
		typ := strings.TrimSpace(strings.TrimSuffix(cleaned, name))
		out = append(out, ir.KernelParam{
			Name:       name,
			Type:       typ,
			IsPointer:  isPtr,
			IsConst:    isConst,
			IsRestrict: isRestrict,
		})
	}
	return out
}

func splitTopLevelCommas(s string) []string {
	var out []string
	depth := 0
	start := 0
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '(', '[', '{', '<':
			depth++
		case ')', ']', '}', '>':
			if depth > 0 {
				depth--
			}
		case ',':
			if depth == 0 {
				out = append(out, s[start:i])
				start = i + 1
			}
		}
	}
	out = append(out, s[start:])
	return out
}

// scopeFrame tracks nested lexical control-flow blocks ({ ... }) during lifting.
type scopeFrame struct {
	kind             string // "root", "if", "else", "for", "while", "block"
	guardExpr        string
	guardUniformity  ir.ConditionUniformity
	loopID           int
	isSplitKOneGuard bool
	isProducerBranch bool
	isConsumerBranch bool
	branchGroupID    int
	branchArm        int
}

type smemAlias struct {
	regionName       string
	baseName         string
	offsetExpr       string
	isDynamicSlice   bool
	isPerWarpPrivate bool
}

type kernelLifter struct {
	k                *ir.KernelIR
	helpers          map[string]*HelperSummary
	constInts        map[string]int
	tidVars          map[string]bool
	laneVars         map[string]bool
	warpVars         map[string]bool
	ctaVars          map[string]bool
	smemRegions      map[string]*ir.RegionSlice
	smemAliases      map[string]smemAlias
	globalWriteBufs  map[string]bool
	globalReadBufs   map[string]bool
	paramNames       map[string]ir.KernelParam
	frames           []scopeFrame
	earlyReturnGuard string
	earlyReturnUnif  ir.ConditionUniformity
	earlyReturnPre   *ir.LaunchPrecondition
	nextBarrierID    int
	nextLoopID       int
	nextBranchGroup  int
	lastIfBranchGrp  int
	lastIfUniform    ir.ConditionUniformity
	seenProxies      map[string]map[ir.ProxyKind]bool
	mbarInitArrivals map[string]int
	mbarExpectTx     map[string]int
	mbarActualTx     map[string]int
	mbarArrivals     map[string]int
	mbarPhaseFlipped bool
	mbarHasWait      bool
	mbarHasArrive    bool
	mbarNames        map[string]bool
	mbarEmptyLag     int
	mbarStages       int
	cpAsyncStages    int
	cpAsyncCommits   int
	cpAsyncWaitN     int
	cpAsyncWaitAll   bool
	cpAsyncCommitLp  bool
	cpAsyncWaitLp    bool
	cpAsyncBuf       string
	ringBuf          string
	butterflyPairVar string
}

var (
	reExternShared  = regexp.MustCompile(`\bextern\s+__shared__\s+([A-Za-z_][\w\s]*?)\s+([A-Za-z_]\w*)\s*\[\s*\]`)
	reStaticShared  = regexp.MustCompile(`\b__shared__\s+([A-Za-z_][\w\s]*?)\s+([A-Za-z_]\w*)\s*((?:\[[^\]]+\])+)`)
	reIntConstDecl  = regexp.MustCompile(`(?:constexpr|const)?\s*(?:unsigned\s+)?(?:int|uint32_t|int32_t|size_t)\s+([A-Za-z_]\w*)\s*=\s*([0-9]+)[uUlL]*\s*;`)
	reVarAssign     = regexp.MustCompile(`(?:const\s+)?(?:unsigned\s+)?(?:int|uint32_t|int32_t|long\s+long|size_t|bool)\s+([A-Za-z_]\w*)\s*=\s*([^;]+);`)
	rePtrAlias      = regexp.MustCompile(`(?:const\s+)?[A-Za-z_][\w\s]*\*\s*([A-Za-z_]\w*)\s*=\s*([^;]+);`)
	reForHeader     = regexp.MustCompile(`^for\s*\(([^;]*);([^;]*);([^)]*)\)`)
	reIfHeader      = regexp.MustCompile(`^if\s*(?:constexpr\s*)?\((.*)\)`)
	reAtomicCall    = regexp.MustCompile(`\b(atomicAdd|atomicMax|atomicMin|atomicExch|atomicCAS|atomicOr|atomicAnd)\s*\(\s*&?\s*([A-Za-z_]\w*)(?:\s*\[([^\]]*)\])?`)
	reSyncThreads   = regexp.MustCompile(`\b__syncthreads\s*\(\s*\)`)
	reIndirectWrite = regexp.MustCompile(`\b([A-Za-z_]\w*)\s*\[[^\]]*\[[^\]]*\][^\]]*\]\s*(?:\+|-|\*|\/|\^|\||&)?=([^=])`)
	reArrayWrite    = regexp.MustCompile(`\b([A-Za-z_]\w*)\s*((?:\[[^\]]+\])+)\s*(?:\+|-|\*|\/|\^|\||&)?=([^=])`)
	reArrayRead     = regexp.MustCompile(`\b([A-Za-z_]\w*)\s*((?:\[[^\]]+\])+)`)
	reUnsupported   = []struct {
		re     *regexp.Regexp
		reason string
	}{
		{regexp.MustCompile(`\bcooperative_groups\b|\bthis_grid\s*\(`), "unmodeled grid-wide cooperative_groups synchronization"},
		{regexp.MustCompile(`\b__threadfence_system\b`), "unmodeled system-scope __threadfence_system memory ordering"},
		{regexp.MustCompile(`\b__match_any_sync\b|\b__match_all_sync\b`), "unmodeled warp __match_*_sync vote side effects"},
		{regexp.MustCompile(`\b__nanosleep\b|\b__trap\b`), "unmodeled spin-wait / trap synchronization primitive"},
		{regexp.MustCompile(`\bvolatile\s+[A-Za-z_]\w*\s*\*`), "unmodeled volatile lock-free spin-polling pointer"},
	}
)

func liftSingleKernel(rf rawFunc, helpers map[string]*HelperSummary, sourceFile, sha256Hex string) (*ir.KernelIR, error) {
	params := parseKernelParams(rf.paramsRaw)
	k := &ir.KernelIR{
		Name:          rf.name,
		SourceFile:    sourceFile,
		SourceSHA256:  sha256Hex,
		StartLine:     rf.startLine,
		EndLine:       rf.endLine,
		Params:        params,
		Regions:       []ir.RegionSlice{},
		Loops:         []ir.LoopContext{},
		Events:        []ir.SyncEvent{},
		Preconditions: []ir.LaunchPrecondition{},
	}

	kl := &kernelLifter{
		k:                k,
		helpers:          helpers,
		constInts:        make(map[string]int),
		tidVars:          map[string]bool{"threadIdx.x": true, "threadIdx.y": true, "threadIdx.z": true},
		laneVars:         make(map[string]bool),
		warpVars:         make(map[string]bool),
		ctaVars:          map[string]bool{"blockIdx.x": true, "blockIdx.y": true, "blockIdx.z": true, "blockDim.x": true, "gridDim.x": true},
		smemRegions:      make(map[string]*ir.RegionSlice),
		smemAliases:      make(map[string]smemAlias),
		globalWriteBufs:  make(map[string]bool),
		globalReadBufs:   make(map[string]bool),
		paramNames:       make(map[string]ir.KernelParam),
		frames:           []scopeFrame{{kind: "root", guardUniformity: ir.UniformCTA, loopID: -1}},
		earlyReturnUnif:  ir.UniformCTA,
		seenProxies:      make(map[string]map[ir.ProxyKind]bool),
		mbarInitArrivals: make(map[string]int),
		mbarExpectTx:     make(map[string]int),
		mbarActualTx:     make(map[string]int),
		mbarArrivals:     make(map[string]int),
		mbarNames:        make(map[string]bool),
		cpAsyncWaitN:     -1,
	}

	for _, p := range params {
		kl.paramNames[p.Name] = p
		if p.Name == "split_k" {
			k.HasSplitK = true
		}
		if p.IsPointer {
			if p.IsConst {
				kl.globalReadBufs[p.Name] = true
			} else {
				kl.globalWriteBufs[p.Name] = true
			}
		} else {
			kl.ctaVars[p.Name] = true
		}
	}

	// Pre-scan body for explicit stage constants, split_k via blockIdx.y, and butterfly pattern.
	if strings.Contains(rf.body, "blockIdx.y") && strings.Contains(rf.body, "split_k") {
		k.HasSplitK = true
	}

	// Tokenize kernel body into structured statements / block delimiters with accurate line numbers.
	kl.walkBody(rf.body, rf.bodyLine)
	kl.finalizeSpecs()

	if err := k.Validate(); err != nil {
		return nil, err
	}
	return k, nil
}

func (kl *kernelLifter) currentLoop() (int, int) {
	loopID := -1
	depth := 0
	for _, f := range kl.frames {
		if f.kind == "for" || f.kind == "while" {
			loopID = f.loopID
			depth++
		}
	}
	return loopID, depth
}

func (kl *kernelLifter) currentUniformityAndGuard() (ir.ConditionUniformity, string) {
	unif := kl.earlyReturnUnif
	var guards []string
	if kl.earlyReturnGuard != "" {
		guards = append(guards, "!("+kl.earlyReturnGuard+")")
	}
	for _, f := range kl.frames {
		if f.guardExpr != "" {
			guards = append(guards, f.guardExpr)
			unif = combineUniformity(unif, f.guardUniformity)
		}
	}
	return unif, strings.Join(guards, " && ")
}

func (kl *kernelLifter) inSplitKOneGuard() bool {
	for _, f := range kl.frames {
		if f.isSplitKOneGuard {
			return true
		}
	}
	return false
}

func (kl *kernelLifter) currentProducerRole() string {
	for i := len(kl.frames) - 1; i >= 0; i-- {
		if kl.frames[i].isProducerBranch {
			return "producer"
		}
		if kl.frames[i].isConsumerBranch {
			return "consumer"
		}
	}
	return "all"
}

func combineUniformity(a, b ir.ConditionUniformity) ir.ConditionUniformity {
	rank := func(u ir.ConditionUniformity) int {
		switch u {
		case ir.UniformCTA:
			return 0
		case ir.UniformWarp:
			return 1
		case ir.ThreadDivergent:
			return 2
		default:
			return 3
		}
	}
	if rank(b) > rank(a) {
		return b
	}
	return a
}

func (kl *kernelLifter) classifyExprUniformity(expr string) (ir.ConditionUniformity, *ir.LaunchPrecondition) {
	e := strings.TrimSpace(expr)
	if e == "" {
		return ir.UniformCTA, nil
	}
	hasThread := false
	hasWarp := false

	// Direct CUDA threadIdx references:
	if strings.Contains(e, "threadIdx.") {
		// Check if it's purely warp_id = threadIdx.x >> 5 or threadIdx.x / 32 without lane
		stripped := regexp.MustCompile(`threadIdx\.x\s*(?:>>\s*5|/\s*32)`).ReplaceAllString(e, "")
		if strings.Contains(stripped, "threadIdx.") {
			hasThread = true
		} else {
			hasWarp = true
		}
	}

	// Check identifiers against tracked tid/lane/warp maps.
	reIdent := regexp.MustCompile(`\b[A-Za-z_]\w*\b`)
	for _, id := range reIdent.FindAllString(e, -1) {
		if kl.tidVars[id] || kl.laneVars[id] {
			hasThread = true
		} else if kl.warpVars[id] {
			hasWarp = true
		}
	}

	if hasThread {
		// Check if the ONLY thread-dependent clause is a constant upper bound `tid >= CONST`
		// (like `build_lut_generic_f32_kernel`: `blk >= n_blocks || tok >= n_tok || k >= 128`).
		if pre := kl.tryExtractBlockDimPrecondition(e); pre != nil {
			return ir.UniformCTA, pre
		}
		return ir.ThreadDivergent, nil
	}
	if hasWarp {
		return ir.UniformWarp, nil
	}
	return ir.UniformCTA, nil
}

var reConstTidGuard = regexp.MustCompile(`^\s*([A-Za-z_]\w*)\s*>=\s*(\d+)\s*$`)

func (kl *kernelLifter) tryExtractBlockDimPrecondition(cond string) *ir.LaunchPrecondition {
	// Only applies to top-level early-return OR-clauses where every thread-dependent disjunct is `<tidVar> >= <const>`.
	clauses := strings.Split(cond, "||")
	var found *ir.LaunchPrecondition
	for _, cl := range clauses {
		cl = strings.TrimSpace(cl)
		hasTid := strings.Contains(cl, "threadIdx.")
		reIdent := regexp.MustCompile(`\b[A-Za-z_]\w*\b`)
		for _, id := range reIdent.FindAllString(cl, -1) {
			if kl.tidVars[id] || kl.laneVars[id] || kl.warpVars[id] {
				hasTid = true
			}
		}
		if !hasTid {
			continue
		}
		m := reConstTidGuard.FindStringSubmatch(cl)
		if m == nil {
			return nil // non-constant thread condition (e.g. `tid >= n` or `row >= M`) -> truly divergent!
		}
		vname := m[1]
		if !kl.tidVars[vname] {
			return nil
		}
		bound, err := strconv.Atoi(m[2])
		if err != nil || bound < 32 {
			return nil
		}
		found = &ir.LaunchPrecondition{
			Kind:   "blockDim_upper_bound",
			Expr:   fmt.Sprintf("blockDim.x <= %d", bound),
			Reason: fmt.Sprintf("Early-return guard `%s` is CTA-uniform iff blockDim.x <= %d", cl, bound),
		}
	}
	return found
}

func (kl *kernelLifter) currentBranchTag() (int, int) {
	for i := len(kl.frames) - 1; i >= 0; i-- {
		if kl.frames[i].branchGroupID > 0 {
			return kl.frames[i].branchGroupID, kl.frames[i].branchArm
		}
	}
	return 0, 0
}

func (kl *kernelLifter) addEvent(ev ir.SyncEvent) int {
	ev.ID = len(kl.k.Events)
	if ev.Uniformity == "" {
		u, g := kl.currentUniformityAndGuard()
		ev.Uniformity = u
		if ev.GuardExpr == "" {
			ev.GuardExpr = g
		}
	}
	if ev.LoopID == 0 && len(kl.frames) > 0 {
		lid, ldep := kl.currentLoop()
		ev.LoopID = lid
		ev.LoopDepth = ldep
	}
	if ev.ProducerRole == "" {
		ev.ProducerRole = kl.currentProducerRole()
	}
	if ev.BranchGroupID == 0 {
		ev.BranchGroupID, ev.BranchArm = kl.currentBranchTag()
	}
	if ev.Kind != ir.EventCpAsyncWaitGrp && ev.Kind != ir.EventCpAsyncWaitAll && ev.WaitGroupN == 0 {
		ev.WaitGroupN = -1
	}
	kl.k.Events = append(kl.k.Events, ev)
	return ev.ID
}

func (kl *kernelLifter) recordProxy(buf string, proxy ir.ProxyKind) {
	if buf == "" {
		return
	}
	if kl.seenProxies[buf] == nil {
		kl.seenProxies[buf] = make(map[ir.ProxyKind]bool)
	}
	kl.seenProxies[buf][proxy] = true
}

// walkBody walks statements and brace blocks inside the kernel body while preserving exact line numbers.
func (kl *kernelLifter) walkBody(body string, startLine int) {
	n := len(body)
	line := startLine
	stmtStart := 0
	pendingFrame := (*scopeFrame)(nil)
	inStr := false
	inChar := false
	parenDepth := 0

	flushStmt := func(raw string, stmtLine int) {
		s := strings.TrimSpace(raw)
		if s == "" {
			return
		}
		kl.processStatement(s, stmtLine)
	}

	stmtLine := startLine
	for i := 0; i < n; i++ {
		c := body[i]
		if c == '\n' {
			line++
		}
		if inStr {
			if c == '\\' && i+1 < n {
				i++
				if body[i] == '\n' {
					line++
				}
			} else if c == '"' {
				inStr = false
			}
			continue
		}
		if inChar {
			if c == '\\' && i+1 < n {
				i++
			} else if c == '\'' {
				inChar = false
			}
			continue
		}
		if c == '"' {
			inStr = true
			continue
		}
		if c == '\'' {
			inChar = true
			continue
		}
		if c == '(' {
			parenDepth++
			continue
		}
		if c == ')' {
			if parenDepth > 0 {
				parenDepth--
			}
			continue
		}
		if parenDepth > 0 {
			continue
		}
		if c == ';' {
			stmt := strings.TrimSpace(body[stmtStart : i+1])
			if stmt != "" {
				// Handle single-statement control flow: `if (...) stmt;` or `for (...) stmt;`
				kl.processMaybeControlStmt(stmt, stmtLine)
			}
			stmtStart = i + 1
			stmtLine = line
			pendingFrame = nil
			continue
		}
		if c == '{' {
			header := strings.TrimSpace(body[stmtStart:i])
			frame := kl.parseBlockHeader(header, stmtLine)
			if pendingFrame != nil && header == "" {
				frame = *pendingFrame
			}
			kl.frames = append(kl.frames, frame)
			stmtStart = i + 1
			stmtLine = line
			pendingFrame = nil
			continue
		}
		if c == '}' {
			rem := strings.TrimSpace(body[stmtStart:i])
			if rem != "" {
				flushStmt(rem, stmtLine)
			}
			if len(kl.frames) > 1 {
				popped := kl.frames[len(kl.frames)-1]
				kl.frames = kl.frames[:len(kl.frames)-1]
				if popped.kind == "for" || popped.kind == "while" {
					for idx := range kl.k.Loops {
						if kl.k.Loops[idx].LoopID == popped.loopID {
							kl.k.Loops[idx].EndLine = line
						}
					}
				}
			}
			stmtStart = i + 1
			stmtLine = line
			pendingFrame = nil
			continue
		}
	}
	if rem := strings.TrimSpace(body[stmtStart:]); rem != "" {
		flushStmt(rem, stmtLine)
	}
}

func (kl *kernelLifter) parseBlockHeader(header string, line int) scopeFrame {
	h := strings.TrimSpace(header)
	if h == "" {
		return scopeFrame{kind: "block", guardUniformity: ir.UniformCTA, loopID: -1}
	}
	// Strip leading `else` in `else if (...)`
	isElse := false
	if strings.HasPrefix(h, "else") {
		isElse = true
		rest := strings.TrimSpace(strings.TrimPrefix(h, "else"))
		if rest == "" {
			bgID := 0
			arm := 0
			if kl.lastIfBranchGrp > 0 && kl.lastIfUniform == ir.UniformCTA {
				bgID = kl.lastIfBranchGrp
				arm = 2
			}
			return scopeFrame{kind: "else", guardUniformity: ir.UniformCTA, loopID: -1, branchGroupID: bgID, branchArm: arm}
		}
		h = rest
	}
	if m := reForHeader.FindStringSubmatch(h); m != nil {
		initPart := strings.TrimSpace(m[1])
		condPart := strings.TrimSpace(m[2])
		stepPart := strings.TrimSpace(m[3])
		loopVar := extractForLoopVar(initPart)
		unif, _ := kl.classifyExprUniformity(condPart)
		// Also check init/step for thread-strided loops like `for (int i = tid; i < N; i += bdim)`:
		// If loop var starts at tid, that loop is thread-strided (non-uniform iteration count),
		// UNLESS the body contains NO __syncthreads (which is normal for SMEM load loops!).
		initUnif, _ := kl.classifyExprUniformity(initPart)
		loopUnif := combineUniformity(unif, initUnif)
		// Note: loop variable itself should be classified according to initPart!
		if loopVar != "" {
			if initUnif == ir.ThreadDivergent {
				kl.tidVars[loopVar] = true
			} else if initUnif == ir.UniformWarp {
				kl.warpVars[loopVar] = true
			} else {
				kl.ctaVars[loopVar] = true
			}
		}
		// Detect SMEM butterfly loop: `stride <<= 1` or `stride *= 2`
		isButterfly := strings.Contains(stepPart, "<<=") || strings.Contains(stepPart, "*= 2")
		lid := kl.nextLoopID
		kl.nextLoopID++
		_, depth := kl.currentLoop()
		kl.k.Loops = append(kl.k.Loops, ir.LoopContext{
			LoopID:      lid,
			Var:         loopVar,
			StartExpr:   initPart,
			BoundExpr:   condPart,
			StepExpr:    stepPart,
			Uniformity:  loopUnif,
			Depth:       depth + 1,
			StartLine:   line,
			EndLine:     line,
			IsButterfly: isButterfly,
		})
		return scopeFrame{
			kind:            "for",
			guardExpr:       condPart,
			guardUniformity: loopUnif,
			loopID:          lid,
		}
	}
	if m := reIfHeader.FindStringSubmatch(h); m != nil {
		cond := strings.TrimSpace(m[1])
		unif, _ := kl.classifyExprUniformity(cond)
		isSplitK1 := strings.Contains(cond, "split_k == 1") || strings.Contains(cond, "1 == split_k")
		isProd := strings.Contains(cond, "is_producer") || strings.Contains(cond, "warp_id == 0") && strings.Contains(h, "prod")
		isCons := strings.Contains(cond, "is_consumer") || (isElse && strings.Contains(cond, "consumer"))
		bgID := 0
		arm := 0
		if unif == ir.UniformCTA {
			kl.nextBranchGroup++
			bgID = kl.nextBranchGroup
			arm = 1
			kl.lastIfBranchGrp = bgID
			kl.lastIfUniform = unif
		} else {
			kl.lastIfBranchGrp = 0
			kl.lastIfUniform = unif
		}
		return scopeFrame{
			kind:             "if",
			guardExpr:        cond,
			guardUniformity:  unif,
			loopID:           -1,
			isSplitKOneGuard: isSplitK1,
			isProducerBranch: isProd,
			isConsumerBranch: isCons,
			branchGroupID:    bgID,
			branchArm:        arm,
		}
	}
	if strings.HasPrefix(h, "while") {
		lid := kl.nextLoopID
		kl.nextLoopID++
		_, depth := kl.currentLoop()
		kl.k.Loops = append(kl.k.Loops, ir.LoopContext{
			LoopID:     lid,
			Uniformity: ir.UniformCTA,
			Depth:      depth + 1,
			StartLine:  line,
			EndLine:    line,
		})
		return scopeFrame{kind: "while", guardUniformity: ir.UniformCTA, loopID: lid}
	}
	return scopeFrame{kind: "block", guardUniformity: ir.UniformCTA, loopID: -1}
}

func extractForLoopVar(initPart string) string {
	re := regexp.MustCompile(`(?:unsigned\s+)?(?:int|uint32_t|int32_t|size_t)?\s*([A-Za-z_]\w*)\s*=`)
	if m := re.FindStringSubmatch(initPart); m != nil {
		return m[1]
	}
	return ""
}

// processMaybeControlStmt splits single-line `if (cond) body;` or `for (...) body;` statements
// so early returns and guarded accesses/syncs get accurate guard uniformity!
func (kl *kernelLifter) processMaybeControlStmt(stmt string, line int) {
	s := strings.TrimSpace(stmt)
	// Handle single-line `else body;` paired with a CTA-uniform preceding `if`!
	if strings.HasPrefix(s, "else ") || strings.HasPrefix(s, "else\t") {
		rest := strings.TrimSpace(s[4:])
		if !strings.HasPrefix(rest, "if") && kl.lastIfBranchGrp > 0 && kl.lastIfUniform == ir.UniformCTA {
			frame := scopeFrame{
				kind:            "else",
				guardUniformity: ir.UniformCTA,
				loopID:          -1,
				branchGroupID:   kl.lastIfBranchGrp,
				branchArm:       2,
			}
			kl.frames = append(kl.frames, frame)
			kl.processStatement(rest, line)
			kl.frames = kl.frames[:len(kl.frames)-1]
			kl.lastIfBranchGrp = 0
			return
		}
		s = rest
	}
	if strings.HasPrefix(s, "if") && len(s) > 2 && (s[2] == ' ' || s[2] == '(' || s[2] == '\t') {
		openP := strings.IndexByte(s, '(')
		if openP >= 0 {
			closeP := findBalancedDelim(s, openP, '(', ')')
			if closeP >= 0 {
				cond := strings.TrimSpace(s[openP+1 : closeP])
				body := strings.TrimSpace(s[closeP+1:])
				if strings.HasPrefix(body, "return") {
					kl.processEarlyReturn(cond, line, s)
					return
				}
				unif, _ := kl.classifyExprUniformity(cond)
				bgID := 0
				arm := 0
				if unif == ir.UniformCTA {
					kl.nextBranchGroup++
					bgID = kl.nextBranchGroup
					arm = 1
					kl.lastIfBranchGrp = bgID
					kl.lastIfUniform = unif
				} else {
					kl.lastIfBranchGrp = 0
					kl.lastIfUniform = unif
				}
				frame := scopeFrame{
					kind:             "if",
					guardExpr:        cond,
					guardUniformity:  unif,
					loopID:           -1,
					isSplitKOneGuard: strings.Contains(cond, "split_k == 1"),
					branchGroupID:    bgID,
					branchArm:        arm,
				}
				kl.frames = append(kl.frames, frame)
				kl.processStatement(body, line)
				kl.frames = kl.frames[:len(kl.frames)-1]
				return
			}
		}
	}
	if strings.HasPrefix(s, "for") && len(s) > 3 && (s[3] == ' ' || s[3] == '(' || s[3] == '\t') {
		openP := strings.IndexByte(s, '(')
		if openP >= 0 {
			closeP := findBalancedDelim(s, openP, '(', ')')
			if closeP >= 0 {
				header := s[:closeP+1]
				body := strings.TrimSpace(s[closeP+1:])
				frame := kl.parseBlockHeader(header, line)
				kl.frames = append(kl.frames, frame)
				kl.processStatement(body, line)
				kl.frames = kl.frames[:len(kl.frames)-1]
				return
			}
		}
	}
	kl.processStatement(s, line)
}

func (kl *kernelLifter) processEarlyReturn(cond string, line int, raw string) {
	unif, pre := kl.classifyExprUniformity(cond)
	if pre != nil {
		pre.Line = line
		kl.k.Preconditions = append(kl.k.Preconditions, *pre)
		kl.earlyReturnPre = pre
	}
	// Only propagate early return to subsequent statements if we are at root/top level (not inside an if/loop).
	if len(kl.frames) == 1 {
		kl.earlyReturnUnif = combineUniformity(kl.earlyReturnUnif, unif)
		if kl.earlyReturnGuard == "" {
			kl.earlyReturnGuard = cond
		} else {
			kl.earlyReturnGuard = kl.earlyReturnGuard + " || " + cond
		}
	}
	lid, ldep := kl.currentLoop()
	kl.addEvent(ir.SyncEvent{
		Line:       line,
		Kind:       ir.EventEarlyReturn,
		Scope:      ir.ScopeCTA,
		Proxy:      ir.ProxyGeneric,
		Uniformity: unif,
		GuardExpr:  cond,
		LoopID:     lid,
		LoopDepth:  ldep,
		RawSnippet: truncateSnippet(raw),
	})
}

func (kl *kernelLifter) processStatement(stmt string, line int) {
	s := strings.TrimSpace(stmt)
	if s == "" || s == ";" {
		return
	}
	lid, ldep := kl.currentLoop()

	// 0. Check fail-closed unsupported constructs FIRST (Wall H3).
	for _, u := range reUnsupported {
		if u.re.MatchString(s) {
			kl.k.HasUnsupported = true
			kl.k.UnsupportedReasons = append(kl.k.UnsupportedReasons, fmt.Sprintf("line %d: %s", line, u.reason))
			kl.addEvent(ir.SyncEvent{
				Line:       line,
				Kind:       ir.EventUnsupported,
				Scope:      ir.ScopeGPU,
				Proxy:      ir.ProxyGeneric,
				LoopID:     lid,
				LoopDepth:  ldep,
				RawSnippet: truncateSnippet(s),
			})
			return
		}
	}

	// 1. Track integer constant declarations (`constexpr int S = 3;`, `const int TX = 4096;`).
	if m := reIntConstDecl.FindStringSubmatch(s); m != nil {
		if v, err := strconv.Atoi(m[2]); err == nil {
			kl.constInts[m[1]] = v
			kl.ctaVars[m[1]] = true
		}
	}

	// 2. Track dynamic `extern __shared__ T smem[];`.
	if m := reExternShared.FindStringSubmatch(s); m != nil {
		elemType := strings.TrimSpace(m[1])
		name := m[2]
		kl.k.HasDynamicSmem = true
		reg := &ir.RegionSlice{
			Name:         name,
			Space:        ir.SpaceShared,
			BaseName:     name,
			OffsetExpr:   "0",
			SizeExpr:     "dynamic",
			ElemType:     elemType,
			IsDynamic:    true,
			DimRank:      1,
			DeclaredLine: line,
		}
		kl.smemRegions[name] = reg
		kl.smemAliases[name] = smemAlias{regionName: name, baseName: name, offsetExpr: "0", isDynamicSlice: false}
		return
	}

	// 3. Track static `__shared__ T arr[...];` (possibly multiple comma-separated declarations on one line).
	if strings.Contains(s, "__shared__") && !strings.Contains(s, "extern") {
		kl.parseStaticSharedDecl(s, line)
		return
	}

	// 4. Track variable derivations (tid, lane, warp_id, pair = tid ^ stride, parity ^= 1, SMEM pointer slices).
	kl.trackLocalDerivations(s, line)

	// 5. Track inline PTX `asm [volatile](...);`.
	if strings.Contains(s, "asm") && reAsmBlock.MatchString(s) {
		kl.processInlinePTX(s, line)
		return
	}

	// 6. Track `__syncthreads()`.
	if reSyncThreads.MatchString(s) {
		kl.nextBarrierID++
		unif, guard := kl.currentUniformityAndGuard()
		kl.addEvent(ir.SyncEvent{
			Line:        line,
			Kind:        ir.EventBarrier,
			Scope:       ir.ScopeCTA,
			Proxy:       ir.ProxyGeneric,
			BarrierID:   kl.nextBarrierID,
			BarrierName: fmt.Sprintf("__syncthreads#%d", kl.nextBarrierID),
			Uniformity:  unif,
			GuardExpr:   guard,
			LoopID:      lid,
			LoopDepth:   ldep,
			RawSnippet:  truncateSnippet(s),
		})
		return
	}

	// 7. Track warp-level sync / shuffle / ballot intrinsics.
	for _, wm := range reWarpShflCall.FindAllStringSubmatch(s, -1) {
		fn := wm[1]
		args := splitTopLevelCommas(wm[2])
		mask := "0xFFFFFFFFu"
		if len(args) > 0 && strings.TrimSpace(args[0]) != "" {
			mask = kl.resolveMaskExpr(strings.TrimSpace(args[0]))
		}
		unif, guard := kl.currentUniformityAndGuard()
		barID := 0
		if strings.Contains(guard, "wid == 0") || strings.Contains(guard, "warp_id == 0") || strings.Contains(guard, "warp == 0") {
			kl.nextBarrierID++
			barID = kl.nextBarrierID
		}
		kl.addEvent(ir.SyncEvent{
			Line:        line,
			Kind:        ir.EventWarpSync,
			Scope:       ir.ScopeWarp,
			Proxy:       ir.ProxyGeneric,
			BarrierID:   barID,
			BarrierName: fn,
			ActiveMask:  mask,
			Uniformity:  unif,
			GuardExpr:   guard,
			LoopID:      lid,
			LoopDepth:   ldep,
			RawSnippet:  truncateSnippet(s),
		})
	}

	// 8. Track atomics (`atomicAdd`, `atomicMax`, etc.).
	if am := reAtomicCall.FindStringSubmatch(s); am != nil {
		targetVar := am[2]
		idxExpr := strings.TrimSpace(am[3])
		space := ir.SpaceGlobal
		bufName := targetVar
		pat := ir.IndexGlobalShared
		if al, ok := kl.smemAliases[targetVar]; ok {
			space = ir.SpaceShared
			bufName = al.regionName
			if al.isPerWarpPrivate {
				pat = ir.IndexWarpPrivate
			} else {
				pat = ir.IndexCrossThread
			}
			kl.recordProxy(bufName, ir.ProxyGeneric)
		}
		kl.addEvent(ir.SyncEvent{
			Line:          line,
			Kind:          ir.EventAtomicRMW,
			Scope:         scopeForSpace(space),
			Proxy:         ir.ProxyGeneric,
			Space:         space,
			Buffer:        bufName,
			IndexExpr:     idxExpr,
			IndexPattern:  pat,
			LoopID:        lid,
			LoopDepth:     ldep,
			SplitKGuarded: true,
			RawSnippet:    truncateSnippet(s),
		})
		return
	}

	// 9. Track `__device__` helper calls (warp shuffles + SMEM pointer reads/writes).
	kl.processHelperCalls(s, line)

	// 10. Track SMEM & Global array reads and writes (including indirect SMEM write fail-closed check!).
	kl.processMemoryAccesses(s, line)
}

func (kl *kernelLifter) parseStaticSharedDecl(s string, line int) {
	// Handles both `__shared__ float s_x[128];` and `__shared__ float s_wm[4], s_wl[4], s_wo[4][128];`
	idx := strings.Index(s, "__shared__")
	if idx < 0 {
		return
	}
	rest := strings.TrimSpace(s[idx+len("__shared__"):])
	rest = strings.TrimSuffix(rest, ";")
	// Extract leading type token(s) before the first identifier followed by '['.
	firstBracket := strings.IndexByte(rest, '[')
	if firstBracket < 0 {
		return
	}
	prefix := strings.TrimSpace(rest[:firstBracket])
	toks := strings.Fields(prefix)
	if len(toks) < 2 {
		return
	}
	elemType := strings.Join(toks[:len(toks)-1], " ")
	declsPart := strings.TrimSpace(rest[len(elemType):])
	for _, part := range splitTopLevelCommas(declsPart) {
		part = strings.TrimSpace(part)
		m := regexp.MustCompile(`^([A-Za-z_]\w*)\s*((?:\[[^\]]+\])+)$`).FindStringSubmatch(part)
		if m == nil {
			continue
		}
		name := m[1]
		dimsRaw := m[2]
		dims := regexp.MustCompile(`\[([^\]]+)\]`).FindAllStringSubmatch(dimsRaw, -1)
		var sizeParts []string
		for _, d := range dims {
			sizeParts = append(sizeParts, strings.TrimSpace(d[1]))
		}
		sizeExpr := strings.Join(sizeParts, "*")
		// Track mbarrier arrays declared in shared memory.
		if strings.Contains(name, "bar") || strings.Contains(name, "mbar") {
			kl.mbarNames[name] = true
			if len(sizeParts) == 1 {
				if st, ok := kl.evalConstExpr(sizeParts[0]); ok && st > 0 {
					kl.mbarStages = st
				}
			}
		}
		// Track circular SMEM pipeline buffer stages (e.g., `smem_buf[S][128]`).
		if len(dims) >= 2 {
			if st, ok := kl.evalConstExpr(sizeParts[0]); ok && st >= 2 && st <= 8 &&
				(strings.Contains(name, "stage") || strings.Contains(name, "pipe") || strings.Contains(name, "ring") || strings.Contains(name, "tile") || strings.Contains(name, "buf")) {
				if kl.cpAsyncStages == 0 {
					kl.cpAsyncStages = st
				}
				if kl.mbarStages == 0 {
					kl.mbarStages = st
				}
			}
		}
		reg := &ir.RegionSlice{
			Name:         name,
			Space:        ir.SpaceShared,
			BaseName:     name,
			OffsetExpr:   "0",
			SizeExpr:     sizeExpr,
			ElemType:     elemType,
			IsDynamic:    false,
			DimRank:      len(dims),
			DeclaredLine: line,
		}
		kl.smemRegions[name] = reg
		kl.k.Regions = append(kl.k.Regions, *reg)
		kl.smemAliases[name] = smemAlias{regionName: name, baseName: name, offsetExpr: "0"}
	}
}

func (kl *kernelLifter) trackLocalDerivations(s string, line int) {
	// Detect phase parity flip (`parity ^= 1`, `phase ^= 1`, `parity = 1 - parity`).
	if regexp.MustCompile(`\b(?:parity|phase)\s*(?:\^=\s*1|=\s*(?:parity|phase)\s*\^\s*1|=\s*1\s*-\s*(?:parity|phase))`).MatchString(s) {
		kl.mbarPhaseFlipped = true
	}
	// Detect unsigned mask local variable (e.g. `unsigned int mask = 0xffffffffu;`)
	if m := regexp.MustCompile(`\b(?:unsigned\s+int|uint32_t)\s+([A-Za-z_]\w*)\s*=\s*(0x[0-9a-fA-F]+[uU]?)`).FindStringSubmatch(s); m != nil {
		// Store hex value in constInts if small enough, or track specially.
		vStr := strings.TrimRight(m[2], "uU")
		if v, err := strconv.ParseUint(vStr, 0, 32); err == nil {
			kl.constInts[m[1]] = int(v)
		}
	}
	// Track scalar variable classifications (tid / lane / warp_id / pair = tid ^ stride).
	if m := reVarAssign.FindStringSubmatch(s); m != nil {
		vname := m[1]
		rhs := strings.TrimSpace(m[2])
		if strings.Contains(rhs, "^") && (strings.Contains(rhs, "stride") || strings.Contains(rhs, "tid")) {
			kl.butterflyPairVar = vname
			kl.tidVars[vname] = true
			return
		}
		if regexp.MustCompile(`(?:threadIdx\.x|tid)\s*&\s*(?:31|15)`).MatchString(rhs) {
			kl.laneVars[vname] = true
			return
		}
		if regexp.MustCompile(`(?:threadIdx\.x|tid)\s*(?:>>\s*5|/\s*32|>>\s*4)`).MatchString(rhs) {
			kl.warpVars[vname] = true
			return
		}
		if strings.Contains(rhs, "threadIdx.") {
			kl.tidVars[vname] = true
			return
		}
		// Propagate from RHS variables.
		unif, _ := kl.classifyExprUniformity(rhs)
		switch unif {
		case ir.ThreadDivergent:
			kl.tidVars[vname] = true
		case ir.UniformWarp:
			kl.warpVars[vname] = true
		case ir.UniformCTA:
			kl.ctaVars[vname] = true
		}
		if v, ok := kl.evalConstExpr(rhs); ok {
			kl.constInts[vname] = v
		}
		return
	}

	// Track SMEM pointer aliases & dynamic `extern __shared__` sub-slices!
	if m := rePtrAlias.FindStringSubmatch(s); m != nil {
		ptrName := m[1]
		rhs := strings.TrimSpace(m[2])

		// Case A: `reinterpret_cast<T*>(s_lut)` or `reinterpret_cast<T*>(smem_lut)`
		if rm := regexp.MustCompile(`reinterpret_cast<[^>]+>\s*\(\s*([A-Za-z_]\w*)`).FindStringSubmatch(rhs); rm != nil {
			if baseAl, ok := kl.smemAliases[rm[1]]; ok {
				kl.smemAliases[ptrName] = baseAl
				return
			}
		}

		// Case B: `float* my_hist = s_hist[warp_id];` (per-warp private SMEM slice!)
		if wm := regexp.MustCompile(`^([A-Za-z_]\w*)\s*\[\s*([A-Za-z_]\w*)\s*\]$`).FindStringSubmatch(rhs); wm != nil {
			if baseAl, ok := kl.smemAliases[wm[1]]; ok {
				isWarpPriv := kl.warpVars[wm[2]]
				kl.smemAliases[ptrName] = smemAlias{
					regionName:       baseAl.regionName,
					baseName:         baseAl.baseName,
					offsetExpr:       baseAl.offsetExpr,
					isPerWarpPrivate: isWarpPriv,
				}
				return
			}
		}

		// Case C: `float* s_ui = smem;` or `float* s_gi = smem + d;` or `float* s_warp_red = s_tile_dots + bdim;`
		if pm := regexp.MustCompile(`^([A-Za-z_]\w*)(?:\s*\+\s*(.+))?$`).FindStringSubmatch(rhs); pm != nil {
			baseVar := pm[1]
			addOff := strings.TrimSpace(pm[2])
			if baseAl, ok := kl.smemAliases[baseVar]; ok {
				baseReg := kl.smemRegions[baseAl.baseName]
				combinedOff := combineLinearOffset(baseAl.offsetExpr, addOff)
				if baseReg != nil && baseReg.IsDynamic && !strings.Contains(addOff, "warp") && !strings.Contains(addOff, "u4") {
					// This is a named dynamic `extern __shared__` region slice (like `relu_cone_sm89.cu`)!
					sliceReg := &ir.RegionSlice{
						Name:         ptrName,
						Space:        ir.SpaceShared,
						BaseName:     baseAl.baseName,
						OffsetExpr:   combinedOff,
						SizeExpr:     "unknown",
						ElemType:     baseReg.ElemType,
						IsDynamic:    true,
						DimRank:      1,
						DeclaredLine: line,
					}
					kl.smemRegions[ptrName] = sliceReg
					kl.k.Regions = append(kl.k.Regions, *sliceReg)
					kl.smemAliases[ptrName] = smemAlias{
						regionName:     ptrName,
						baseName:       baseAl.baseName,
						offsetExpr:     combinedOff,
						isDynamicSlice: true,
					}
				} else {
					// Static SMEM pointer alias (e.g., `const float* lut_cur = smem_lut + gi * 1024;`).
					kl.smemAliases[ptrName] = smemAlias{
						regionName:       baseAl.regionName,
						baseName:         baseAl.baseName,
						offsetExpr:       combinedOff,
						isPerWarpPrivate: baseAl.isPerWarpPrivate,
					}
				}
			}
		}
	}
}

func combineLinearOffset(baseOff, addOff string) string {
	b := strings.TrimSpace(baseOff)
	a := strings.TrimSpace(addOff)
	if a == "" || a == "0" {
		if b == "" {
			return "0"
		}
		return b
	}
	if b == "" || b == "0" {
		return a
	}
	return b + " + " + a
}

var (
	rePTXQuoted = regexp.MustCompile(`"([^"]*)"`)
)

func (kl *kernelLifter) processInlinePTX(stmt string, line int) {
	kl.k.HasInlinePTX = true
	// Concatenate all string literal segments inside asm(...).
	var asmText strings.Builder
	for _, qm := range rePTXQuoted.FindAllStringSubmatch(stmt, -1) {
		asmText.WriteString(qm[1])
		asmText.WriteByte(' ')
	}
	ptx := strings.TrimSpace(asmText.String())
	if ptx == "" {
		return
	}
	// Extract operand expressions after `:` in asm("..." : outputs : inputs : clobbers).
	operands := extractAsmOperands(stmt)
	lid, ldep := kl.currentLoop()
	unif, guard := kl.currentUniformityAndGuard()

	switch {
	case strings.Contains(ptx, "cp.async.commit_group"):
		kl.k.HasAsyncCopy = true
		kl.cpAsyncCommits++
		if lid >= 0 {
			kl.cpAsyncCommitLp = true
		}
		kl.addEvent(ir.SyncEvent{
			Line:        line,
			Kind:        ir.EventCpAsyncCommit,
			Scope:       ir.ScopeCTA,
			Proxy:       ir.ProxyAsync,
			BarrierName: "cp.async.commit_group",
			Uniformity:  unif,
			GuardExpr:   guard,
			LoopID:      lid,
			LoopDepth:   ldep,
			RawSnippet:  truncateSnippet(ptx),
		})

	case strings.Contains(ptx, "cp.async.wait_group"):
		kl.k.HasAsyncCopy = true
		kl.nextBarrierID++
		waitN := kl.parseCpAsyncWaitN(ptx, operands)
		kl.cpAsyncWaitN = waitN
		if lid >= 0 {
			kl.cpAsyncWaitLp = true
		}
		kl.addEvent(ir.SyncEvent{
			Line:        line,
			Kind:        ir.EventCpAsyncWaitGrp,
			Scope:       ir.ScopeCTA,
			Proxy:       ir.ProxyAsync,
			BarrierID:   kl.nextBarrierID,
			BarrierName: fmt.Sprintf("cp.async.wait_group#%d", kl.nextBarrierID),
			WaitGroupN:  waitN,
			Uniformity:  unif,
			GuardExpr:   guard,
			LoopID:      lid,
			LoopDepth:   ldep,
			RawSnippet:  truncateSnippet(ptx),
		})

	case strings.Contains(ptx, "cp.async.wait_all"):
		kl.k.HasAsyncCopy = true
		kl.nextBarrierID++
		kl.cpAsyncWaitAll = true
		if lid >= 0 {
			kl.cpAsyncWaitLp = true
		}
		kl.addEvent(ir.SyncEvent{
			Line:        line,
			Kind:        ir.EventCpAsyncWaitAll,
			Scope:       ir.ScopeCTA,
			Proxy:       ir.ProxyAsync,
			BarrierID:   kl.nextBarrierID,
			BarrierName: fmt.Sprintf("cp.async.wait_all#%d", kl.nextBarrierID),
			WaitGroupN:  0,
			Uniformity:  unif,
			GuardExpr:   guard,
			LoopID:      lid,
			LoopDepth:   ldep,
			RawSnippet:  truncateSnippet(ptx),
		})

	case strings.Contains(ptx, "cp.async."):
		kl.k.HasAsyncCopy = true
		buf := kl.inferAsyncTargetBuffer(operands)
		if buf == "" {
			buf = kl.firstNonBarrierSmem()
		}
		kl.cpAsyncBuf = buf
		kl.recordProxy(buf, ir.ProxyAsync)
		// Parse transferred bytes (e.g., `, 16;` or `, %2;`).
		txBytes := kl.parseCpAsyncBytes(ptx, operands)
		if txBytes > 0 {
			kl.mbarActualTx["full_bar"] += txBytes
		}
		kl.addEvent(ir.SyncEvent{
			Line:         line,
			Kind:         ir.EventCpAsync,
			Scope:        ir.ScopeCTA,
			Proxy:        ir.ProxyAsync,
			Space:        ir.SpaceShared,
			Buffer:       buf,
			IndexPattern: ir.IndexRingSlot,
			ActualTx:     txBytes,
			Uniformity:   unif,
			GuardExpr:    guard,
			LoopID:       lid,
			LoopDepth:    ldep,
			RawSnippet:   truncateSnippet(ptx),
		})

	case strings.Contains(ptx, "mbarrier.init"):
		kl.k.HasMBarrier = true
		barName := kl.inferBarrierName(operands, "mbar")
		arrivals := kl.parseOperandInt(operands, 1, 1)
		kl.mbarInitArrivals[barName] = arrivals
		kl.addEvent(ir.SyncEvent{
			Line:             line,
			Kind:             ir.EventMBarrierInit,
			Scope:            ir.ScopeCTA,
			Proxy:            ir.ProxyAsync,
			BarrierName:      barName,
			ExpectedArrivals: arrivals,
			Uniformity:       unif,
			GuardExpr:        guard,
			LoopID:           lid,
			LoopDepth:        ldep,
			RawSnippet:       truncateSnippet(ptx),
		})

	case strings.Contains(ptx, "mbarrier.arrive"):
		kl.k.HasMBarrier = true
		kl.mbarHasArrive = true
		barName := kl.inferBarrierName(operands, "mbar")
		kl.mbarArrivals[barName]++
		expTx := 0
		if strings.Contains(ptx, "expect_tx") {
			expTx = kl.parseOperandInt(operands, 1, 0)
			if expTx > 0 {
				kl.mbarExpectTx[barName] = expTx
			}
		}
		// Check for empty-bar lag bug (`k + S + 1` or `release_lag`).
		if strings.Contains(barName, "empty") {
			for _, op := range operands {
				if regexp.MustCompile(`\+\s*(?:S|STAGES)\s*\+\s*1\b`).MatchString(op) {
					kl.mbarEmptyLag = 1
				}
			}
		}
		kl.addEvent(ir.SyncEvent{
			Line:           line,
			Kind:           ir.EventMBarrierArrive,
			Scope:          ir.ScopeCTA,
			Proxy:          ir.ProxyAsync,
			BarrierName:    barName,
			ExpectedTx:     expTx,
			ActualArrivals: 1,
			Uniformity:     unif,
			GuardExpr:      guard,
			LoopID:         lid,
			LoopDepth:      ldep,
			RawSnippet:     truncateSnippet(ptx),
		})

	case strings.Contains(ptx, "mbarrier.try_wait") || strings.Contains(ptx, "mbarrier.wait"):
		kl.k.HasMBarrier = true
		kl.mbarHasWait = true
		kl.nextBarrierID++
		barName := kl.inferBarrierName(operands, "mbar")
		phaseExpr := ""
		if len(operands) >= 3 {
			phaseExpr = strings.TrimSpace(operands[2])
		} else if len(operands) >= 2 {
			phaseExpr = strings.TrimSpace(operands[1])
		}
		if strings.Contains(barName, "empty") {
			for _, op := range operands {
				if regexp.MustCompile(`\+\s*(?:S|STAGES)\s*\+\s*1\b`).MatchString(op) {
					kl.mbarEmptyLag = 1
				}
			}
		}
		kl.addEvent(ir.SyncEvent{
			Line:        line,
			Kind:        ir.EventMBarrierWait,
			Scope:       ir.ScopeCTA,
			Proxy:       ir.ProxyAsync,
			BarrierID:   kl.nextBarrierID,
			BarrierName: barName,
			PhaseExpr:   phaseExpr,
			Uniformity:  unif,
			GuardExpr:   guard,
			LoopID:      lid,
			LoopDepth:   ldep,
			RawSnippet:  truncateSnippet(ptx),
		})

	case strings.Contains(ptx, "fence.proxy.async"):
		kl.k.HasProxyFence = true
		kl.nextBarrierID++
		kl.addEvent(ir.SyncEvent{
			Line:        line,
			Kind:        ir.EventFenceProxyAsync,
			Scope:       ir.ScopeCTA,
			Proxy:       ir.ProxyAsync,
			BarrierID:   kl.nextBarrierID,
			BarrierName: fmt.Sprintf("fence.proxy.async#%d", kl.nextBarrierID),
			Uniformity:  unif,
			GuardExpr:   guard,
			LoopID:      lid,
			LoopDepth:   ldep,
			RawSnippet:  truncateSnippet(ptx),
		})

	case isSafeComputePTX(ptx):
		// Pure arithmetic/conversion/warp-MMA PTX (cvt, lop3, bfe, mul, fma, mma.sync.aligned): safe.
		return

	default:
		// Fail closed on any unrecognized synchronization or memory PTX instruction (Wall H3)!
		kl.k.HasUnsupported = true
		kl.k.UnsupportedReasons = append(kl.k.UnsupportedReasons,
			fmt.Sprintf("line %d: unmodeled inline PTX instruction %q", line, truncateSnippet(ptx)))
		kl.addEvent(ir.SyncEvent{
			Line:       line,
			Kind:       ir.EventUnsupported,
			Scope:      ir.ScopeGPU,
			Proxy:      ir.ProxyAsync,
			LoopID:     lid,
			LoopDepth:  ldep,
			RawSnippet: truncateSnippet(ptx),
		})
	}
}

func isSafeComputePTX(ptx string) bool {
	safePrefixes := []string{
		"cvt.", "lop3.", "bfe.", "mul.", "fma.", "add.", "sub.", "mov.",
		"mma.sync.aligned.", "shfl.sync.", "cvta.to.shared.",
	}
	for _, pref := range safePrefixes {
		if strings.Contains(ptx, pref) {
			return true
		}
	}
	return false
}

func extractAsmOperands(stmt string) []string {
	// Extract balanced parenthesized expressions inside `"constraint"(expr)` after the PTX template string.
	var out []string
	reConstraint := regexp.MustCompile(`"[^"]*"\s*\(`)
	// Skip the leading `asm [volatile](` and quoted PTX string(s) by starting after the first `:`.
	colonPos := strings.IndexByte(stmt, ':')
	if colonPos < 0 {
		return out
	}
	rest := stmt[colonPos+1:]
	idx := 0
	for idx < len(rest) {
		loc := reConstraint.FindStringIndex(rest[idx:])
		if loc == nil {
			break
		}
		openParen := idx + loc[1] - 1
		closeParen := findBalancedDelim(rest, openParen, '(', ')')
		if closeParen < 0 {
			break
		}
		out = append(out, strings.TrimSpace(rest[openParen+1:closeParen]))
		idx = closeParen + 1
	}
	return out
}

func (kl *kernelLifter) parseCpAsyncWaitN(ptx string, operands []string) int {
	if m := regexp.MustCompile(`cp\.async\.wait_group\s+(\d+)`).FindStringSubmatch(ptx); m != nil {
		if v, err := strconv.Atoi(m[1]); err == nil {
			return v
		}
	}
	if len(operands) > 0 {
		if v, ok := kl.evalConstExpr(operands[0]); ok {
			return v
		}
	}
	return -1
}

func (kl *kernelLifter) parseCpAsyncBytes(ptx string, operands []string) int {
	// Look for explicit byte size literal `, 16;` or `, 4096;` or operand `%2` (tx_bytes).
	if m := regexp.MustCompile(`,\s*(\d+)\s*;`).FindStringSubmatch(ptx); m != nil {
		if v, err := strconv.Atoi(m[1]); err == nil {
			return v
		}
	}
	if len(operands) >= 3 {
		if v, ok := kl.evalConstExpr(operands[2]); ok {
			return v
		}
	}
	return 0
}

func (kl *kernelLifter) parseOperandInt(operands []string, idx, fallback int) int {
	if idx < len(operands) {
		if v, ok := kl.evalConstExpr(operands[idx]); ok {
			return v
		}
	}
	return fallback
}

func (kl *kernelLifter) inferAsyncTargetBuffer(operands []string) string {
	for _, op := range operands {
		for aliasName, al := range kl.smemAliases {
			if strings.Contains(op, aliasName) && !kl.mbarNames[al.regionName] {
				return al.regionName
			}
		}
	}
	return ""
}

func (kl *kernelLifter) inferBarrierName(operands []string, fallback string) string {
	for _, op := range operands {
		if strings.Contains(op, "full_bar") {
			return "full_bar"
		}
		if strings.Contains(op, "empty_bar") {
			return "empty_bar"
		}
		for bname := range kl.mbarNames {
			if strings.Contains(op, bname) {
				return bname
			}
		}
	}
	return fallback
}

func (kl *kernelLifter) firstNonBarrierSmem() string {
	for _, r := range kl.k.Regions {
		if r.Space == ir.SpaceShared && !kl.mbarNames[r.Name] {
			return r.Name
		}
	}
	return "smem"
}

func (kl *kernelLifter) resolveMaskExpr(expr string) string {
	e := strings.TrimSpace(expr)
	if v, ok := kl.constInts[e]; ok {
		return fmt.Sprintf("0x%08Xu", uint32(v))
	}
	return e
}

func (kl *kernelLifter) evalConstExpr(expr string) (int, bool) {
	e := strings.TrimSpace(expr)
	e = strings.TrimRight(e, "uUlL")
	if v, err := strconv.Atoi(e); err == nil {
		return v, true
	}
	if v, ok := kl.constInts[e]; ok {
		return v, true
	}
	// Simple `A - B` or `A + B` or `A * B`
	for _, op := range []string{" - ", " + ", " * "} {
		if parts := strings.SplitN(e, op, 2); len(parts) == 2 {
			a, okA := kl.evalConstExpr(parts[0])
			b, okB := kl.evalConstExpr(parts[1])
			if okA && okB {
				switch op {
				case " - ":
					return a - b, true
				case " + ":
					return a + b, true
				case " * ":
					return a * b, true
				}
			}
		}
	}
	return 0, false
}

func (kl *kernelLifter) processHelperCalls(s string, line int) {
	lid, ldep := kl.currentLoop()
	unif, guard := kl.currentUniformityAndGuard()
	for hname, hs := range kl.helpers {
		if !strings.Contains(s, hname+"(") {
			continue
		}
		if hs.HasInlinePTX {
			kl.k.HasInlinePTX = true
		}
		if hs.HasWarpSync {
			mask := "0xFFFFFFFFu"
			if len(hs.WarpSyncMasks) > 0 {
				mask = kl.resolveMaskExpr(hs.WarpSyncMasks[0])
			}
			barID := 0
			if strings.Contains(guard, "wid == 0") || strings.Contains(guard, "warp_id == 0") || strings.Contains(guard, "warp == 0") {
				kl.nextBarrierID++
				barID = kl.nextBarrierID
			}
			kl.addEvent(ir.SyncEvent{
				Line:        line,
				Kind:        ir.EventWarpSync,
				Scope:       ir.ScopeWarp,
				Proxy:       ir.ProxyGeneric,
				BarrierID:   barID,
				BarrierName: hname,
				ActiveMask:  mask,
				Uniformity:  unif,
				GuardExpr:   guard,
				LoopID:      lid,
				LoopDepth:   ldep,
				RawSnippet:  truncateSnippet(s),
			})
		}
		// Check if any call argument references a known SMEM buffer/alias.
		reCall := regexp.MustCompile(`\b` + regexp.QuoteMeta(hname) + `\s*\(([^)]*)\)`)
		for _, cm := range reCall.FindAllStringSubmatch(s, -1) {
			args := splitTopLevelCommas(cm[1])
			for ai, arg := range args {
				for aliasName, al := range kl.smemAliases {
					if regexp.MustCompile(`\b` + regexp.QuoteMeta(aliasName) + `\b`).MatchString(arg) {
						if hs.ReadsParamIdx[ai] {
							kl.recordProxy(al.regionName, ir.ProxyGeneric)
							kl.addEvent(ir.SyncEvent{
								Line:         line,
								Kind:         ir.EventMemRead,
								Scope:        ir.ScopeCTA,
								Proxy:        ir.ProxyGeneric,
								Space:        ir.SpaceShared,
								Buffer:       al.regionName,
								IndexExpr:    strings.TrimSpace(arg),
								IndexPattern: ir.IndexCrossThread,
								LoopID:       lid,
								LoopDepth:    ldep,
								RawSnippet:   truncateSnippet(s),
							})
						}
						if hs.WritesParamIdx[ai] {
							kl.recordProxy(al.regionName, ir.ProxyGeneric)
							kl.addEvent(ir.SyncEvent{
								Line:         line,
								Kind:         ir.EventMemWrite,
								Scope:        ir.ScopeCTA,
								Proxy:        ir.ProxyGeneric,
								Space:        ir.SpaceShared,
								Buffer:       al.regionName,
								IndexExpr:    strings.TrimSpace(arg),
								IndexPattern: ir.IndexCrossThread,
								LoopID:       lid,
								LoopDepth:    ldep,
								RawSnippet:   truncateSnippet(s),
							})
						}
					}
				}
			}
		}
	}
}

func (kl *kernelLifter) processMemoryAccesses(s string, line int) {
	lid, ldep := kl.currentLoop()

	// Track which buffer writes occur on the LHS so we don't double-count the same LHS as a read.
	writtenOffsets := make(map[int]bool)

	// Explicit data-dependent indirect write check (`s[idx[tid]] = ...`) -> FAIL CLOSED (Wall H3)!
	for _, im := range reIndirectWrite.FindAllStringSubmatchIndex(s, -1) {
		varName := s[im[2]:im[3]]
		if _, isSmem := kl.smemAliases[varName]; isSmem || kl.globalWriteBufs[varName] {
			writtenOffsets[im[0]] = true
			kl.k.HasUnsupported = true
			kl.k.UnsupportedReasons = append(kl.k.UnsupportedReasons,
				fmt.Sprintf("line %d: unmodeled data-dependent indirect write `%s`", line, truncateSnippet(s[im[0]:im[1]])))
			kl.addEvent(ir.SyncEvent{
				Line:         line,
				Kind:         ir.EventUnsupported,
				Scope:        ir.ScopeCTA,
				Proxy:        ir.ProxyGeneric,
				Buffer:       varName,
				IndexExpr:    truncateSnippet(s[im[0]:im[1]]),
				IndexPattern: ir.IndexIndirectUnknown,
				LoopID:       lid,
				LoopDepth:    ldep,
				RawSnippet:   truncateSnippet(s),
			})
		}
	}

	for _, wm := range reArrayWrite.FindAllStringSubmatchIndex(s, -1) {
		varName := s[wm[2]:wm[3]]
		idxRaw := s[wm[4]:wm[5]]
		writtenOffsets[wm[0]] = true

		// Case 1: SMEM write
		if al, ok := kl.smemAliases[varName]; ok {
			if kl.mbarNames[al.regionName] {
				continue
			}
			kl.inferDynamicSliceSize(al.regionName, idxRaw)
			pat := kl.classifySmemIndex(al, idxRaw, true)
			kl.recordProxy(al.regionName, ir.ProxyGeneric)
			// Check if compound assignment (`*=`, `+=`) also reads the same slot.
			opSeg := s[wm[5]:wm[1]]
			if strings.ContainsAny(opSeg, "+-*/^|&") {
				kl.addEvent(ir.SyncEvent{
					Line:         line,
					Kind:         ir.EventMemRead,
					Scope:        ir.ScopeCTA,
					Proxy:        ir.ProxyGeneric,
					Space:        ir.SpaceShared,
					Buffer:       al.regionName,
					IndexExpr:    idxRaw,
					IndexPattern: pat,
					LoopID:       lid,
					LoopDepth:    ldep,
					RawSnippet:   truncateSnippet(s),
				})
			}
			kl.addEvent(ir.SyncEvent{
				Line:         line,
				Kind:         ir.EventMemWrite,
				Scope:        ir.ScopeCTA,
				Proxy:        ir.ProxyGeneric,
				Space:        ir.SpaceShared,
				Buffer:       al.regionName,
				IndexExpr:    idxRaw,
				IndexPattern: pat,
				LoopID:       lid,
				LoopDepth:    ldep,
				RawSnippet:   truncateSnippet(s),
			})
			continue
		}

		// Case 2: Global non-const write
		if kl.globalWriteBufs[varName] {
			pat := kl.classifyGlobalIndex(varName, idxRaw, true)
			kl.addEvent(ir.SyncEvent{
				Line:          line,
				Kind:          ir.EventMemWrite,
				Scope:         ir.ScopeGPU,
				Proxy:         ir.ProxyGeneric,
				Space:         ir.SpaceGlobal,
				Buffer:        varName,
				IndexExpr:     idxRaw,
				IndexPattern:  pat,
				LoopID:        lid,
				LoopDepth:     ldep,
				SplitKGuarded: kl.inSplitKOneGuard(),
				RawSnippet:    truncateSnippet(s),
			})
		}
	}

	// Scan reads on SMEM and non-const global buffers (like `out_logits[m]`).
	for _, rm := range reArrayRead.FindAllStringSubmatchIndex(s, -1) {
		if writtenOffsets[rm[0]] {
			continue
		}
		varName := s[rm[2]:rm[3]]
		idxRaw := s[rm[4]:rm[5]]
		if al, ok := kl.smemAliases[varName]; ok {
			if kl.mbarNames[al.regionName] {
				continue
			}
			kl.inferDynamicSliceSize(al.regionName, idxRaw)
			pat := kl.classifySmemIndex(al, idxRaw, false)
			kl.recordProxy(al.regionName, ir.ProxyGeneric)
			kl.addEvent(ir.SyncEvent{
				Line:         line,
				Kind:         ir.EventMemRead,
				Scope:        ir.ScopeCTA,
				Proxy:        ir.ProxyGeneric,
				Space:        ir.SpaceShared,
				Buffer:       al.regionName,
				IndexExpr:    idxRaw,
				IndexPattern: pat,
				LoopID:       lid,
				LoopDepth:    ldep,
				RawSnippet:   truncateSnippet(s),
			})
			continue
		}
		if kl.globalWriteBufs[varName] {
			pat := kl.classifyGlobalIndex(varName, idxRaw, false)
			kl.addEvent(ir.SyncEvent{
				Line:         line,
				Kind:         ir.EventMemRead,
				Scope:        ir.ScopeGPU,
				Proxy:        ir.ProxyGeneric,
				Space:        ir.SpaceGlobal,
				Buffer:       varName,
				IndexExpr:    idxRaw,
				IndexPattern: pat,
				LoopID:       lid,
				LoopDepth:    ldep,
				RawSnippet:   truncateSnippet(s),
			})
		}
	}
}

func (kl *kernelLifter) inferDynamicSliceSize(regionName, idxRaw string) {
	reg := kl.smemRegions[regionName]
	if reg == nil || !reg.IsDynamic || (reg.SizeExpr != "unknown" && reg.SizeExpr != "dynamic") {
		return
	}
	idx := strings.Trim(idxRaw, "[] ")
	// Look at enclosing loop bound for index variable (e.g. `for (int k = tid; k < d; k += bdim) s_ui[k]`).
	for i := len(kl.frames) - 1; i >= 0; i-- {
		f := kl.frames[i]
		if f.kind == "for" {
			for _, lp := range kl.k.Loops {
				if lp.LoopID == f.loopID && lp.Var == idx {
					if bm := regexp.MustCompile(`<\s*([A-Za-z_]\w*)`).FindStringSubmatch(lp.BoundExpr); bm != nil {
						kl.updateRegionSize(regionName, bm[1])
						return
					}
				}
			}
		}
	}
	if kl.tidVars[idx] || idx == "tid" || idx == "threadIdx.x" {
		kl.updateRegionSize(regionName, "bdim")
		return
	}
	if kl.warpVars[idx] || idx == "warp" || idx == "warp_id" || idx == "wid" {
		kl.updateRegionSize(regionName, "8")
		return
	}
}

func (kl *kernelLifter) updateRegionSize(regionName, sizeExpr string) {
	if reg, ok := kl.smemRegions[regionName]; ok {
		reg.SizeExpr = sizeExpr
	}
	for i := range kl.k.Regions {
		if kl.k.Regions[i].Name == regionName {
			kl.k.Regions[i].SizeExpr = sizeExpr
		}
	}
}

func (kl *kernelLifter) classifySmemIndex(al smemAlias, idxRaw string, isWrite bool) ir.IndexPattern {
	idx := strings.TrimSpace(idxRaw)
	// Butterfly XOR access (`s_x[pair]` where `pair = tid ^ stride` or direct `tid ^ stride`)
	if (kl.butterflyPairVar != "" && regexp.MustCompile(`\b`+regexp.QuoteMeta(kl.butterflyPairVar)+`\b`).MatchString(idx)) ||
		strings.Contains(idx, "^") {
		return ir.IndexButterflyXOR
	}
	// Ring buffer slot indexing (`[k % S]`, `[stage]`, `[prod_stage]`, `[cons_stage]`)
	if strings.Contains(idx, "%") || strings.Contains(idx, "stage") || strings.Contains(idx, "slot") {
		return ir.IndexRingSlot
	}
	if al.isPerWarpPrivate {
		return ir.IndexWarpPrivate
	}
	// Multi-dim warp-owned writes: `s_red[warp_id][lane]`, `s_red[warp_id][0][lane]`, `s_red[row_grp][k_warp][lane]`, `s_wo[warp_id][lane*4+0]`
	if isWrite && hasAnyVar(idx, kl.warpVars) && (hasAnyVar(idx, kl.laneVars) || strings.Contains(idx, "lane")) {
		return ir.IndexWarpOwned
	}
	// Thread-owned writes/reads: `s_x[tid]`, `s_ui[k]` where `k` is tid-strided, `s_warp[wid]` (under lane==0)
	if isWrite {
		if strings.Contains(idx, "threadIdx.") || hasAnyVar(idx, kl.tidVars) {
			return ir.IndexTidOwned
		}
		if hasAnyVar(idx, kl.warpVars) {
			return ir.IndexWarpOwned
		}
	} else {
		// On reads: only treat as `tid_owned` when index is strictly a single `tid` / `threadIdx.x` or tid-strided loop var
		// without offsets/cross-thread arithmetic.
		inner := strings.Trim(idx, "[] ")
		if inner == "tid" || inner == "threadIdx.x" || (kl.tidVars[inner] && inner != kl.butterflyPairVar) {
			return ir.IndexTidOwned
		}
	}
	return ir.IndexCrossThread
}

func (kl *kernelLifter) classifyGlobalIndex(_ string, idxRaw string, isWrite bool) ir.IndexPattern {
	idx := strings.TrimSpace(idxRaw)
	if isWrite && kl.k.HasSplitK {
		// If writing a global buffer inside a split_k kernel without `sp`/`sk_id`/`blockIdx.y` in the index
		// and NOT inside `if (split_k == 1)`, that is a cross-CTA split_k race!
		if !strings.Contains(idx, "sp") && !strings.Contains(idx, "sk") && !strings.Contains(idx, "blockIdx.y") &&
			!strings.Contains(idx, "split") && !strings.Contains(idx, "out_slot") {
			if !kl.inSplitKOneGuard() {
				return ir.IndexGlobalSplitK
			}
		}
	}
	// Check if index is a pure loop-over-all-elements cross-thread read (e.g. `out_logits[m]` in Pass 3 of k_ez_kv_fused_attn_decode)
	inner := strings.Trim(idx, "[] ")
	if !isWrite && kl.ctaVars[inner] && !kl.tidVars[inner] {
		return ir.IndexCrossThread
	}
	if strings.Contains(idx, "threadIdx.") || hasAnyVar(idx, kl.tidVars) || hasAnyVar(idx, kl.laneVars) ||
		strings.Contains(idx, "row") || strings.Contains(idx, "vid") || strings.Contains(idx, "sid") ||
		strings.Contains(idx, "idx") || strings.Contains(idx, "m0") || strings.Contains(idx, "m1") ||
		strings.Contains(idx, "out_slot") || strings.Contains(idx, "d") {
		return ir.IndexGlobalTidDisjoint
	}
	return ir.IndexGlobalShared
}

func hasAnyVar(expr string, vars map[string]bool) bool {
	reIdent := regexp.MustCompile(`\b[A-Za-z_]\w*\b`)
	for _, id := range reIdent.FindAllString(expr, -1) {
		if vars[id] {
			return true
		}
	}
	return false
}

func scopeForSpace(sp ir.MemSpace) ir.Scope {
	if sp == ir.SpaceShared {
		return ir.ScopeCTA
	}
	return ir.ScopeGPU
}

func truncateSnippet(s string) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) > 120 {
		return s[:117] + "..."
	}
	return s
}

func (kl *kernelLifter) finalizeSpecs() {
	// Mark butterfly loops if any event inside them is IndexButterflyXOR.
	for _, ev := range kl.k.Events {
		if ev.IndexPattern == ir.IndexButterflyXOR && ev.LoopID >= 0 {
			for i := range kl.k.Loops {
				if kl.k.Loops[i].LoopID == ev.LoopID {
					kl.k.Loops[i].IsButterfly = true
				}
			}
		}
	}

	// Infer stage constant `S` / `STAGES` if declared as constant int.
	stageConst := 0
	for _, cname := range []string{"S", "STAGES", "NUM_STAGES", "kStages"} {
		if v, ok := kl.constInts[cname]; ok && v >= 1 {
			stageConst = v
			break
		}
	}

	// Build CpAsyncSpec if cp.async instructions are present.
	if kl.k.HasAsyncCopy && !kl.k.HasMBarrier {
		stages := kl.cpAsyncStages
		if stageConst > 0 {
			stages = stageConst
		}
		if stages == 0 {
			stages = 2
		}
		kl.k.CpAsyncSpec = &ir.CpAsyncSpec{
			Stages:          stages,
			CommitCount:     kl.cpAsyncCommits,
			WaitGroupN:      kl.cpAsyncWaitN,
			HasWaitAll:      kl.cpAsyncWaitAll,
			HasCommitInLoop: kl.cpAsyncCommitLp,
			HasWaitInLoop:   kl.cpAsyncWaitLp,
			HasProxyFence:   kl.k.HasProxyFence,
			SharedBuffer:    kl.cpAsyncBuf,
		}
	}

	// Build RingBufferSpec if mbarrier instructions are present.
	if kl.k.HasMBarrier {
		stages := kl.mbarStages
		if stageConst > 0 {
			stages = stageConst
		}
		if stages == 0 {
			stages = 2
		}
		expTx := kl.mbarExpectTx["full_bar"]
		actTx := kl.mbarActualTx["full_bar"]
		if expTx == 0 {
			for _, v := range kl.mbarExpectTx {
				if v > 0 {
					expTx = v
					break
				}
			}
		}
		if actTx == 0 {
			if v, ok := kl.constInts["ACTUAL_TX"]; ok {
				actTx = v
			} else if v, ok := kl.constInts["TX_BYTES"]; ok {
				actTx = v
			} else {
				actTx = expTx
			}
		}
		// Check if any mbarrier wait used a literal constant `0` parity instead of a flipping phase variable.
		staleConstParity := false
		for _, ev := range kl.k.Events {
			if ev.Kind == ir.EventMBarrierWait {
				pe := strings.TrimSpace(ev.PhaseExpr)
				if pe == "0" || pe == "0u" || pe == "STALE_PARITY" {
					staleConstParity = true
				}
			}
		}
		phaseFlipped := kl.mbarPhaseFlipped && !staleConstParity
		// Arrival counts
		expArr := kl.mbarInitArrivals["full_bar"]
		actArr := kl.mbarArrivals["full_bar"]
		if expArr == 0 {
			expArr = 1
		}
		if actArr == 0 {
			actArr = expArr
		}
		sharedBuf := kl.cpAsyncBuf
		if sharedBuf == "" {
			sharedBuf = kl.firstNonBarrierSmem()
		}
		kl.k.RingBufferSpec = &ir.RingBufferSpec{
			Stages:           stages,
			FullBar:          "full_bar",
			EmptyBar:         "empty_bar",
			EmptyReleaseLag:  kl.mbarEmptyLag,
			PhaseFlipped:     phaseFlipped,
			ExpectedTx:       expTx,
			ActualTx:         actTx,
			ExpectedArrivals: expArr,
			ActualArrivals:   actArr,
			HasProxyFence:    kl.k.HasProxyFence,
			SharedBuffer:     sharedBuf,
		}
	}
}

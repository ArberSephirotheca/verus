# faial-subgroup corpus notes: examples, tests, evaluation documents

Area: `faial-subgroup/{examples,tutorial,test,drf/test,result.txt,documentation/ggml-cuda-alarm-investigation.md,documentation/upstream-*.md,NEWS}`.
Repo state read: `master` @ `0403380aa42ef447028d7288f6ed9c6ca11a9f5a` (2026-11-03, "Merge pull request #2 from integration/subgroup-upstream-20260713"), clean working tree.
Date of reading: 2026-11-28.

## 0. Method and caveats (read first)

- Nothing was built or run. Every "expected verdict" below is what the checked-in harness or a checked-in document *declares*, or what the checked-in OCaml code *implies*. No verdict was reproduced by executing `faial-drf`.
- Three evidence grades are used for verdicts:
  - **ASSERTED**: a `(file, flags, exit)` tuple in a `test.ml`, or an `Alcotest.check` in a unit test.
  - **CODE-IMPLIED**: follows from the reporting code (for example, exit 0 on a subgroup-routed kernel forces all three component verdicts to `drf`).
  - **INFERRED**: my reading of the kernel against the documented rules; not asserted anywhere in the tree. Treat as unverified until the tool is run.
- All kernel sources in section 5 and Appendix A/B were inserted by script directly from the files (byte counts and sha256 are given), so they are verbatim. OCaml excerpts were inserted the same way with their line ranges.
- The harness in `examples/drf` needs an external Clang-based translator `cu-to-json` on `PATH` (`drf/README.md:149-151`, `README.md:40-48`).

## 1. Inventory

| Directory | Content | Count | Harness |
| --- | --- | --- | --- |
| `examples/drf/` | CUDA kernels for `faial-drf` | 421 `.cu` (202 `drf-*`, 191 `racy-*`, 28 with other prefixes) | `examples/drf/test.ml` (448 tuples) |
| `examples/barrier_div/` | barrier divergence (`faial-sync`, `faial-sync-sym`) | 16 `.cu` | `examples/barrier_div/test.ml` |
| `examples/wgsl/` | WGSL kernels for `faial-drf` | 18 `.wgsl` | `examples/wgsl/test.ml` (19 tuples); skipped when `wgsl-to-json` is missing (`examples/wgsl/test.ml:77-84`) |
| `examples/sync/` | one divergent-barrier example | 1 `.cu` (`barrier_div01.cu`) | none |
| `examples/bc/` | bank-conflict / cost analysis (`rel_cost/bin/cost.exe`) | 83 `.cu` | `examples/bc/test.ml`; expected value is a cost string, not a DRF verdict |
| `examples/approx/` | approximation (data-dependence) analysis | 16 `.cu` | `examples/approx/test.ml`; expectation is read from the first two comment lines of each file |
| `examples/nbd/` | named-barrier divergence | 1 `.cu` (`prod-cons-buggy.cu`) | none in that directory |
| `tutorial/` | SAXPY tutorial | 2 `.cu` + `README.md` | none |
| `test/` | OUnit unit tests | `test_locsplit.ml`, `test_delinearization.ml` (registered in `test/dune`), `test_prob_exp.ml` | `test/dune` |
| `drf/test/` | Alcotest unit tests | 10 suites + `test_launch_contract_manifest` executable | `drf/test/dune` |

For the llama.cpp / ggml-cuda kernels the tree contains quoted snippets in `documentation/ggml-cuda-alarm-investigation.md`, solver formulas in `result.txt`, and the two port documents (`documentation/upstream-port-verification.md` with its `.json`, and `documentation/upstream-parity-recovery.md`); this note describes the llama.cpp campaign from these documents (sections 6 to 8).

`NEWS` (last entry 2024-11), relevant lines: exit status 2 on parse errors (`NEWS:88`), barrier divergence tool added 2024-01 (`NEWS:87`), all-dims analysis 2024-06 (`NEWS:35`), WGSL support 2024-09 (`NEWS:15`).

Provenance of the warp-related fixtures (from `git log`):

| File(s) | Commit | Date | Author |
| --- | --- | --- | --- |
| `drf-warp.cu`, `racy-warp.cu`, `racy-reduce.cu` | `cda77ddb` "Added warp-level data-races (unsupported)." | 2024-03-09 | upstream |
| `drf-warp-synch-reduce.cu`, `racy-cross-warp.cu` | `3450eddd` (adds `Memory_model.warp_synchronous`, `--assume-warp-synch`) | 2026-05-19 | upstream |
| `drf-read-congruence.cu` | `130a5cb5` | 2026-07-25 | upstream |
| `drf-subgroup-repeated-barrier.cu`, `drf-subgroup-repeated-syncwarp.cu`, `racy-subgroup-repeated-barrier-sites.cu` | `016196a5` "Extend WarpDRF subgroup analysis" | 2026-09-09 | fork |
| `racy-subgroup-shuffle.cu`, `drf-subgroup-shuffle-syncwarp.cu` | `fc82f860` "save" (the commit that stopped collectives from ordering memory) | 2026-09-11 | fork |
| `racy-subgroup-template-helper.cu`, `racy-subgroup-anonymous-union.cu`, `drf-subgroup-record-cast.cu`, `drf-subgroup-private-memcpy.cu`, `drf-subgroup-guarded-fastdiv.cu` | `6d499c96` "cleanup" | 2026-09-11 | fork |
| `result.txt` | `fcdd6ca3` "rewrite: close all-family event frontier campaign" | 2026-06-29 | fork |

## 2. How the harness declares expected results

### 2.1 `examples/drf/test.ml` (the CLI fixture harness)

- The declaration is a list `let tests = [ (filename, args, expected_exit_status); ... ]` (`examples/drf/test.ml:5-1782`). There is no in-file annotation that the harness reads for the verdict; the `drf-`/`racy-` filename prefix is a convention only. The same file can carry different expected exits under different flags, for example `drf-warp-synch-reduce.cu` is expected to exit 1 with `--block-dim=32` and 0 with `--block-dim=32 --assume-warp-synch` (`examples/drf/test.ml:145-146`), and `racy-grid-level.cu` exits 0 without flags and 1 with `--grid-level` (`:66-67`).
- Counts (parsed from the file): 448 tuples over 409 distinct files; 228 expect exit 0, 215 expect exit 1, 3 expect exit 123, 2 expect exit 2. 448 = the 443 "existing DRF CLI cases" plus the "five added CLI cases" of `documentation/upstream-parity-recovery.md:100-101`; the five added tuples are `examples/drf/test.ml:7-11`.
- Execution: each tuple runs `_build/default/drf/bin/main.exe <args> <file>` from the test directory (`:1827-1832`, `:1859-1863`), in parallel, and compares `given.status = Unix.WEXITED expected_status` (`:1876`). On mismatch it prints stdout/stderr and exits 1 (`:1878-1913`).
- Labels printed per expected status: `0 -> "DRF:   "`, `1 -> "RACY:  "`, `2 -> "PARSE: "`, other `-> "?:     "` (`:1868-1874`).
- `unsupported` list (`:1786-1810`): files "being documented, but ... not currently being checked": `drf-warp.cu`, `racy-warp.cu`, `racy-device-ref.cu`, `drf-assign-exp.cu`, `racy-struct.cu`, `racy-device-no-args.cu`, `racy-ptr-view-subscript.cu`, `racy-ptr-select-arg.cu`. They are only checked for existence and printed as `TODO:` (`:1915-1921`).
- Completeness check: every `.cu` in the directory must be in `tests` (or named as an extra `.cu` argument) or in `unsupported`, otherwise the harness exits with an error (`:1834-1851`, `:1941-1951`).
- One output-based check: `--list-kernels discarded-with-survivor.cu` must print exactly `analyzed\ndeclined\n` (`:1926-1940`).
- Snapshot mode: `./test.exe --snapshot` reruns every tuple with `--show-map` and prints the protocol plus exit code (`:1968-1987`); `examples/drf/dune` diffs that against `protocol.snapshot`.

Verbatim, the tuples that involve warps or `--subgroup-size`:

`faial-subgroup/examples/drf/test.ml:7-11` (verbatim)

```ocaml
    ("racy-subgroup-template-helper.cu", ["--subgroup-size=32"; "--block-dim=32"], 1);
    ("racy-subgroup-anonymous-union.cu", ["--subgroup-size=32"; "--block-dim=32"], 1);
    ("drf-subgroup-record-cast.cu", ["--subgroup-size=32"; "--block-dim=32"], 0);
    ("drf-subgroup-private-memcpy.cu", ["--subgroup-size=32"; "--block-dim=32"], 0);
    ("drf-subgroup-guarded-fastdiv.cu", ["--block-dim=64"; "--grid-dim=1"], 0);
```

`faial-subgroup/examples/drf/test.ml:140-189` (verbatim)

```ocaml
    (* A data-race that occurs when we have warp-concurrent semantics *)
    ("racy-reduce.cu", [], 1);
    (* Pre-Volta warp-synchronous halving reduction on a single warp:
       racy under post-Volta independent thread scheduling, DRF under
       --assume-warp-synch. *)
    ("drf-warp-synch-reduce.cu", [ "--block-dim=32" ], 1);
    ("drf-warp-synch-reduce.cu", [ "--block-dim=32"; "--assume-warp-synch" ], 0);
    (* Negative companion: a cross-warp data race that must survive
       --assume-warp-synch, since the implicit same-warp barrier does
       not order threads in different warps. *)
    ("racy-cross-warp.cu", [ "--block-dim=64"; "--assume-warp-synch" ], 1);
    (* A shuffle does not order shared memory; an explicit warp barrier does. *)
    ( "racy-subgroup-shuffle.cu",
      [ "--subgroup-size=32"; "--block-dim=32" ],
      1 );
    (* Subgroup-enabled ordinary kernels still use the complete upstream
       pipeline, including helper bodies and binder-scoped assumptions. *)
    ("racy-shared-mem-2.cu", ["--subgroup-size=32"], 1);
    ("racy-loop-assume.cu",
      ["--subgroup-size=32"; "--assume"; "binder=i: i == threadIdx.x"], 0);
    (* Kernel-scoped assumptions retain the new upstream syntax. A typo
       must not silently drop a fact, and binder facts must not be lifted
       into global subgroup preconditions. *)
    ("drf-subgroup-shuffle-syncwarp.cu",
      ["--subgroup-size=32"; "--block-dim=32"; "--assume"; "blockDim.x == 32"], 0);
    ("racy-subgroup-shuffle.cu",
      ["--subgroup-size=32"; "--block-dim=32"; "--assume"; "unknown_fact == 0"], 123);
    ("drf-subgroup-repeated-barrier.cu",
      ["--subgroup-size=32"; "--block-dim=32"; "--assume"; "binder=iteration: iteration >= 0"], 123);
    ("drf-subgroup-shuffle-syncwarp.cu",
      ["--subgroup-size=32"; "--block-dim=32"; "--stop-at=map"], 123);
    ( "drf-subgroup-shuffle-syncwarp.cu",
      [ "--subgroup-size=32"; "--block-dim=32" ],
      0 );
    (* Subgroup kernels retain Faial's structured loop protocol for memory
       analysis, so repeated workgroup barriers are matched by iteration. *)
    ( "drf-subgroup-repeated-barrier.cu",
      [ "--subgroup-size=32"; "--block-dim=32" ],
      0 );
    ( "drf-subgroup-repeated-syncwarp.cu",
      [ "--subgroup-size=32"; "--block-dim=32" ],
      0 );
    ( "racy-subgroup-repeated-barrier-sites.cu",
      [ "--subgroup-size=32"; "--block-dim=32" ],
      1 );
    (* The subgroup contract must retain the complete, loop-aligned memory
       protocol even when the detector-only access filter is requested. *)
    ( "racy-subgroup-repeated-barrier-sites.cu",
      [ "--subgroup-size=32"; "--block-dim=32"; "--find-true-dr" ],
      1 );
```

`faial-subgroup/examples/drf/test.ml:993-1001` (verbatim)

```ocaml
    (* Congruence on the read symbol doing real work: with one warp per
     block both threads of a witness load the same cell and share a
     base, so the write index separates them by thread id alone. The
     two load indices are distinct terms, one per thread, so only the
     equality axiom relates them. *)
    ("drf-read-congruence.cu", [ "--block-dim=32" ], 0);
    (* Two warps per block put the witness on unrelated bases, which
     can undercut each other by the thread-id gap. *)
    ("drf-read-congruence.cu", [ "--block-dim=64" ], 1);
```

`faial-subgroup/examples/drf/test.ml:1784-1790` (verbatim)

```ocaml
(* These are kernels that are being documented, but are
   not currently being checked *)
let unsupported : Fpath.t list =
  [
    "drf-warp.cu";
    "racy-warp.cu";
    "racy-device-ref.cu";
```

### 2.2 Exit-code meaning (from the CLI code)

| Exit | Meaning | Evidence |
| --- | --- | --- |
| 0 | every analysed kernel is safe and nothing was rejected | `drf/bin/tui.ml:329-348` |
| 1 | at least one kernel is racy, vacuous, zero-access, timed out, not `drf_full`, or rejected/unsupported | `drf/bin/tui.ml:185-198`, `:280-327`, `:333-348` |
| 2 | parse error or internal configuration error | `NEWS:88`; `drf/bin/app.ml:999`, `:1014`, `:1118` |
| 123 | the Cmdliner term returned `Error` (raised `App.Assumption_error` or `App.Kernel_not_found`, or incompatible options) | `drf/bin/main.ml:587-596`, `:657-665`; `drf/bin/app.ml:857-862`, `:867-876` |

Exit 1 does not distinguish racy from zero-accesses, vacuous, discarded, or timeout; the harness comments say so explicitly (`examples/drf/test.ml:1242-1250`). To read the actual status one has to run with `--json`.

For a subgroup-routed kernel, `render_subgroup` returns 0 exactly when `subgroup_is_safe`, i.e. no vacuous precondition and `subgroup_full_verdict = Drf_full` (`drf/bin/tui.ml:185-198`, `drf/bin/analysis.ml:24-36`), and `compose` yields `Drf_full` only for `(Memory_drf, Subgroup_uniformity_drf)` (`drf/lib/subgroup_uniformity.ml:89-92`).

### 2.3 Other harnesses in the files read

- `examples/barrier_div/test.ml`: `sync_tests : (string * string list * int) list` drives `faial-sync` (`barrier_div/bin/check.exe`) with `--check=well-sync | barrier-div | missing-participants`; "Exit 0 means the property holds; exit 1 means the analyzer flagged a counter-model" (`examples/barrier_div/test.ml:3-18`). `sym_tests` drives `faial-sync-sym` (`barrier_div/bin/participants.exe`) (`:125-154`). Each `.cu` also carries an `// expected: ...` comment.
- `examples/wgsl/test.ml`: same `(file, args, exit)` scheme against `faial-drf` (`:5-48`).
- `drf/test/*.ml`: Alcotest suites that construct kernels directly as OCaml values (`D_lang` AST or `Subgroup_matrix` IR) and check strings such as `"drf"`, `"not_drf"`, `"undefined_behavior"`, `"ub(reason=non_uniform_control)"`. Here the three component verdicts are asserted individually. Suites and sizes: `test_subgroup_memory_ordering` (9 cases), `test_subgroup_uniformity` (29), `test_subgroup_obligation` (32), `test_subgroup_solver` (37), `test_memory_event` (15), `test_subgroup_delinearize` (3), `test_launch_contract` (37), `test_launch_contract_manifest` (26; most need an external archive via `FAIAL_LAUNCH_ARTIFACT_ROOT`, `drf/test/dune`), plus `test_norm_range`, `test_access_id`, `test_goal_predicates`.
- `test/`: OUnit tests for location splitting and delinearization of the ordinary pipeline; nothing warp-specific.
- Legacy in-file launch header: the first two lines of the first input file may be a GPUVerify-style header, `//pass` or `//xfail:BOOGIE_ERROR` followed by `//--blockDim=[...] --gridDim=[...]` (`protocols/lib/gv_parser.ml:47-98`). This supplies launch dimensions, not the expected verdict. Defaults without header or flags: `blockDim = (1024,1,1)`, `gridDim = (1,1,1)` (`protocols/lib/gv_parser.ml:10-11`).

## 3. Verdict vocabulary, flags, and the rules the fixtures exercise

### 3.1 Three verdicts

`drf/README.md:54-63`:

> - `mem_drf`: the memory result under the extracted event and launch assumptions.
> - `subgroup_uniformity`: the participation result for warp and matrix sites.
> - `drf_full`: passes only when both components pass.
>
> The CLI computes memory and participation separately. The memory solver does not wait for participation to pass: it uses the extracted synchronization groups and phases. A memory-only pass therefore is not a full WarpDRF proof when participation fails.

String values (code):

- `mem_drf` in `{"drf", "not_drf", "unknown", "timeout", "unsupported"}` (`drf/lib/subgroup_solver.ml:96-108`); anything other than `drf` counts as `Memory_not_drf` for composition (`:110-113`).
- `subgroup_uniformity` in `{"drf", "undefined_behavior"}` (`drf/lib/subgroup_uniformity.ml:16-18`, `:94-96`); per-site outcome strings are `"drf"` and `"ub(reason=non_uniform_control)"` (`:116-119`).
- `drf_full` in `{"drf", "not_drf"}`, or `"vacuous"` in JSON `status`/`drf_full` when `--check-pre-sat` finds the launch precondition unsatisfiable (`drf/lib/subgroup_uniformity.ml:102-104`, `drf/bin/jui.ml:76-80`).
- Per-obligation solver classifications: `solver=unsat(drf)`, `solver=sat(racy)`, `solver=timeout(reason=...)`, `solver=unknown(reason=...)` (`drf/test/test_subgroup_solver.ml:480-495`).

### 3.2 Flags that appear in the fixtures

| Flag | Meaning | Evidence |
| --- | --- | --- |
| `--subgroup-size N` | "Use explicit CUDA x-contiguous subgroup configuration for subgroup/matrix analysis." Without it the CLI uses upstream lowering and proves nothing about participation. | `drf/bin/main.ml:198-205`; `README.md:52-55` |
| `--block-dim DIM3` (aliases `-b`, `--blockDim`) | threads per block; default `(1024,1,1)` | `drf/bin/main.ml:189-197` |
| `--grid-dim DIM3` (aliases `-g`, `--gridDim`) | blocks per grid; default `(1,1,1)` | `drf/bin/main.ml:206-214` |
| `--all-dims`, `--all-levels`, `--grid-level` | symbolic dims; block and/or grid level analysis | `drf/bin/main.ml:587-602` |
| `--assume 'COND'`, `--assume 'kernel=NAME: COND'`, `--assume 'binder=i: COND'` | extra preconditions; binder-scoped ones are rejected for subgroup kernels | `drf/README.md:70-75`; `drf/bin/app.ml:844-863` |
| `--assume-launch` | synthesise launch pseudo-kernels from `<<<grid, block>>>` sites; requires `--all-dims` | `drf/bin/main.ml:591-596` |
| `--assume-warp-synch` | pre-Volta lockstep: excludes same-warp race witnesses in the *ordinary* pipeline; "UNSOUND on post-Volta hardware" | `drf/bin/main.ml:524-539` |
| `--find-true-dr` | "Only analyze accesses that yield true-data races. WARNING: SHOULD ONLY BE USED TO DETECT DATA-RACES. CANNOT GUARANTEE DRF!" | `drf/bin/main.ml:258-264` |
| `--check-pre-sat` | report `vacuous` when the merged precondition is unsatisfiable | `drf/bin/main.ml:512-523` |
| `--stop-at=STAGE` | ordinary pipeline only; rejected (exit 123) for subgroup kernels | `drf/bin/app.ml:867-876` |

### 3.3 Routing and recognised primitives

With `--subgroup-size`, a kernel is routed to the subgroup checker when it contains a WMMA call, a recognised collective call, or `__syncwarp` (`inference/lib/subgroup_source.ml:2020-2024`). All other kernels use the ordinary Faial pipeline even when `--subgroup-size` is given (`drf/README.md:25-31`; asserted by `examples/drf/test.ml:155-159`).

Recognition is by callee name and arity (`inference/lib/subgroup_source.ml:1848-1861`, `:2084-2097`; `inference/lib/d_lang.ml:1231-1260`):

| Source form | IR statement | Orders memory? | Result uniform for participation? |
| --- | --- | --- | --- |
| `__syncthreads()` | `Workgroup_barrier` | yes, whole block (`workgroup` phase counter +1) | n/a (not a uniformity site, `drf/lib/subgroup_uniformity.ml:146-147`) |
| `__syncwarp()` or `__syncwarp(mask)` with a statically full mask | `Subgroup_barrier` | yes, within one subgroup (site id appended to the `subgroup` phase list) | n/a |
| `warp_sum(x)`, `warp_max(x)`, `warp_reduce_sum(x)`, `warp_reduce_max(x)`, `warp_reduce_all(p)`, `warp_reduce_any(p)` (one argument) | `Subgroup_collective` (Reduce with Add / Max / All / Any) | **no** | yes (`subgroup_source.ml:678-686`, `:2004-2010`) |
| `__shfl_sync`, `__shfl_down_sync`, `__shfl_up_sync`, `__shfl_xor_sync` (3 or 4 arguments, statically full mask) | `Subgroup_collective` (Gather: Broadcast lane / Shuffle_down delta / Shuffle_up delta / Shuffle_xor mask) | **no** | no ("A shuffle's result is not generally uniform", `inference/README.md:80-81`; `drf/lib/subgroup_uniformity.ml:155-165`) |
| `fill_fragment`, `load_matrix_sync`, `mma_sync`, `store_matrix_sync` | `Matrix_collective` | **no**; and no memory obligation is generated for the tile (`drf/README.md:123-125`) | n/a |

"Statically full mask" means a compile-time integer constant equal to `-1` or `(1 << size) - 1` (`inference/lib/subgroup_source.ml:1776-1781`). A partial mask is not analysed as partial participation; the kernel is rejected with `Unsupported_matrix_call` and reason "subgroup ordering requires a statically full participation mask" (`subgroup_source.ml:1805-1813`, `:1883-1887`; asserted by `inference/test/test_subgroup_source.ml:1024-1044`).

Not recognised anywhere as CUDA callee names (grep over the tree, excluding `.git` and `result.txt`): `__ballot_sync`, `__any_sync`, `__all_sync`, `__match_any_sync`, `__match_all_sync`, `__reduce_*_sync`, `__activemask`. A `Ballot` payload exists only in the IR and is used only by tests that build the IR by hand (`drf/test/test_subgroup_uniformity.ml:94-99`, `drf/test/test_memory_event.ml:162-169`) and on the WGSL side (`inference/lib/w_lang.ml:1397-1421`). `__popc`/`__popcll` are not warp primitives here: they are pure functions in the `Functions` registry with result ranges `0..32` and `0..64` (`protocols/lib/functions.ml:170-186`).

### 3.4 Memory rule (Condition 1)

- Each ordinary access carries a phase `{ workgroup : int; subgroup : Site.id list }`, printed `W<k>/S[ids]` (`drf/lib/memory_event.ml:44-63`).
- `__syncthreads` increments `workgroup`; a memory-ordering `__syncwarp` appends its site id to `subgroup`; collectives and matrix operations leave the phase unchanged (`drf/lib/memory_event.ml:218-241`).
- Only accesses with the same `workgroup` phase are paired (`:644-659`). For a pair whose `subgroup` phase keys are equal the race goal is kept as is; when the keys differ the goal is conjoined with `not same_subgroup(T1, T2)` (`:609-621`). For the x-contiguous size-32 configuration the conjunct printed in goals is `((threadIdx.y$T1 != threadIdx.y$T2) || (threadIdx.z$T1 != threadIdx.z$T2)) || ((threadIdx.x$T1 / 32) != (threadIdx.x$T2 / 32))` (seen in `result.txt`; also asserted by substring in `drf/test/test_subgroup_obligation.ml:247-260`).
- The WarpDRF paper states the same rule (cross-reference only): "a conflict happens when the block phases are equal and either the threads are in different warps, or the two accesses are in the same warp and have equal warp phases" (WarpDRF paper, Section 5.1 "Verifying Condition 1", p. 11).
- A memory-ordering barrier at a site that may repeat (inside a loop) is rejected by the per-site analysis with "contains a memory-ordering barrier at repeating site; dynamic invocation matching is not yet supported" (`drf/lib/memory_event.ml:38-42`, `:269-285`). The CLI then falls back to Faial's loop-aligned ordinary protocol (`drf/bin/app.ml:1074-1089`). That fallback "retains block-barrier alignment but does not add aligned warp-barrier ordering, so repeated warp barriers can lead to extra alarms" (`drf/README.md:44-50`).

### 3.5 Participation rule (Condition 2)

- Sites checked: every `Subgroup_barrier`, `Subgroup_collective`, `Matrix_collective` (`drf/lib/subgroup_uniformity.ml:146-153`).
- A site passes when all enclosing control conditions are subgroup-uniform. Structural rule (`drf/lib/subgroup_uniformity.ml:213-288`): uniform = literals, `blockIdx`/`blockDim`/`gridDim`, declared uniform variables, `threadIdx.y`/`threadIdx.z` under the x-contiguous configuration, and `threadIdx.x / N` when `N` equals the subgroup size; not uniform = `threadIdx.x`, `threadIdx.x % _`, variables named `lane`/`lane_id`/`subgroup_lane`, results of Gather collectives, uninterpreted calls, memory reads, predicates, atomic results.
- Semantic fallback used by the CLI (`drf/bin/app.ml:1101-1111`): a two-thread SMT query; the control is uniform when `pre(T1) ∧ pre(T2) ∧ aliases ∧ invocation-domain ∧ block-index-domain ∧ same_subgroup(T1,T2) ∧ (cond(T1) xor cond(T2))` is unsatisfiable (`drf/lib/subgroup_uniformity_solver.ml:85-132`).
- Thread-dependent `break`/`continue`/`goto` ahead of a warp primitive is rejected as "unsupported participation control" rather than analysed (`inference/test/test_subgroup_source.ml:1046-1069`); a `break` controlled by a `warp_reduce_all` result is accepted (`:1071-1091`).
- The paper's wording (cross-reference): "1) each warp primitive has a full-warp mask, 2) each branch guarding a warp primitive has a warp-uniform condition, and 3) each loop containing a warp primitive has warp-uniform bounds" (WarpDRF paper, Section 5.1, p. 11).

## 4. Catalogue: every checked-in example that uses a warp primitive

Search performed: case-insensitive grep for `__shfl|shfl_|syncwarp|__ballot|ballot_sync|__any_sync|__all_sync|__match_|match_any|match_all|__reduce_|reduce_add_sync|__popc|activemask|wmma|subgroup|warp` over `*.cu`, `*.wgsl`, `*.c`, `*.cpp`, `*.cuh`, `*.h` in the whole tree. 25 files match; 18 are listed in 4.1 and 4.2, and the other 7 only mention "warp" in a comment or are a header (`examples/barrier_div/{convergent-if,loop-uniform,named-bar-oversize}.cu`, `examples/bc/ua-aligned-{4,5}.cu`, `examples/drf/drf-loop-stride-half-cast.cu`, `inference/cuda_include/mma.h`).

All paths below are under `faial-subgroup/examples/drf/`.

### 4.1 Fixtures that contain a recognised warp primitive

| File | Primitive(s) | Flags in harness | Expected exit | `mem_drf` / `subgroup_uniformity` / `drf_full` | Grade | `test.ml` line |
| --- | --- | --- | --- | --- | --- | --- |
| `racy-subgroup-shuffle.cu` | `__shfl_sync(0xffffffffu, (int)threadIdx.x, 0)` | `--subgroup-size=32 --block-dim=32` | 1 | `not_drf` / `drf` / `not_drf` | exit ASSERTED; components INFERRED (the same shape is ASSERTED `not_drf` at IR level, `drf/test/test_subgroup_memory_ordering.ml:115-116`) | 152-154 |
| `racy-subgroup-shuffle.cu` | same | `... --assume "unknown_fact == 0"` | 123 | (CLI error: unbound assumption must not be dropped) | ASSERTED | 165-166 |
| `drf-subgroup-shuffle-syncwarp.cu` | `__shfl_sync` then `__syncwarp()` | `--subgroup-size=32 --block-dim=32` | 0 | `drf` / `drf` / `drf` | exit ASSERTED; components CODE-IMPLIED | 171-173 |
| `drf-subgroup-shuffle-syncwarp.cu` | same | `... --assume "blockDim.x == 32"` | 0 | `drf` / `drf` / `drf` | as above | 163-164 |
| `drf-subgroup-shuffle-syncwarp.cu` | same | `... --stop-at=map` | 123 | (CLI error: `--stop-at` unsupported for subgroup kernels) | ASSERTED | 169-170 |
| `drf-subgroup-repeated-barrier.cu` | `warp_reduce_sum(...)` between two `__syncthreads()` in a 2-iteration loop | `--subgroup-size=32 --block-dim=32` | 0 | `drf` / `drf` / `drf` | exit ASSERTED; components CODE-IMPLIED | 176-178 |
| `drf-subgroup-repeated-barrier.cu` | same | `... --assume "binder=iteration: iteration >= 0"` | 123 | (CLI error: binder-scoped assumption on a subgroup kernel) | ASSERTED | 167-168 |
| `drf-subgroup-repeated-syncwarp.cu` | `warp_reduce_sum(value); __syncwarp();` in a 2-iteration loop | `--subgroup-size=32 --block-dim=32` | 0 | `drf` / `drf` / `drf` | exit ASSERTED; components CODE-IMPLIED | 179-181 |
| `racy-subgroup-repeated-barrier-sites.cu` | `warp_reduce_sum(...)` then `__syncthreads()` in a loop bounded by `params.iterations` | `--subgroup-size=32 --block-dim=32` | 1 | `not_drf` / `drf` / `not_drf` | exit ASSERTED; components INFERRED | 182-184 |
| `racy-subgroup-repeated-barrier-sites.cu` | same | `... --find-true-dr` | 1 | same | exit ASSERTED | 187-189 |
| `racy-subgroup-template-helper.cu` | `__syncwarp()` after a templated helper that writes `out[0]` | `--subgroup-size=32 --block-dim=32` | 1 | `not_drf` / `drf` / `not_drf` | exit ASSERTED; components INFERRED | 7 |
| `racy-subgroup-anonymous-union.cu` | `__syncwarp()` after overlapping union-member accesses | `--subgroup-size=32 --block-dim=32` | 1 | `not_drf` / `drf` / `not_drf` | exit ASSERTED; components INFERRED | 8 |
| `drf-subgroup-record-cast.cu` | `__syncthreads()` and a trailing `__syncwarp()` | `--subgroup-size=32 --block-dim=32` | 0 | `drf` / `drf` / `drf` | exit ASSERTED; components CODE-IMPLIED | 9 |
| `drf-subgroup-private-memcpy.cu` | `__syncwarp()` | `--subgroup-size=32 --block-dim=32` | 0 | `drf` / `drf` / `drf` | exit ASSERTED; components CODE-IMPLIED | 10 |
| `drf-subgroup-guarded-fastdiv.cu` | `__syncwarp()` at top, then thread-dependent early `return` | `--block-dim=64 --grid-dim=1` (**no `--subgroup-size`**, so the ordinary pipeline) | 0 | n/a (ordinary route: single status `drf`) | ASSERTED | 11 |
| `drf-warp.cu` | 9 x `__syncwarp()` (unrolled halving reduction over a `float *shmem` parameter) | none: in `unsupported` | n/a | n/a | n/a | 1788 |
| `racy-warp.cu` | 5 x `__syncwarp()` ("Incorrect use of __syncwarp()") | none: in `unsupported` | n/a | n/a | n/a | 1789 |

Notes on this table:

- `warp_reduce_sum` appears only as a body-less declaration `__device__ int warp_reduce_sum(int value);` in three fixtures. It is treated as a primitive because of its name and arity, not because of a body.
- In the ordinary pipeline only `__syncthreads` and the cooperative-groups `sync` lower to a barrier (`inference/lib/d_to_imp.ml:1039-1045`); `__syncwarp` has no meaning there.
- The parity note says of the fast-division case: "A separate exploratory direct-shift subgroup case remains unsupported; it is not counted as a passing registered test." (`documentation/upstream-parity-recovery.md:112-113`).

### 4.2 Warp-related fixtures without a recognised primitive (ordinary pipeline)

| File | What it models | Flags | Expected exit | Grade | `test.ml` line |
| --- | --- | --- | --- | --- | --- |
| `racy-reduce.cu` | halving reduction with no synchronisation; "only DRF in the presence of synchronous warps"; in-file header `// --blockDim=32` | none | 1 | ASSERTED | 141 |
| `drf-warp-synch-reduce.cu` | guarded halving reduction on `__shared__ volatile float sdata[32]` without `__syncwarp` | `--block-dim=32` | 1 | ASSERTED | 145 |
| `drf-warp-synch-reduce.cu` | same | `--block-dim=32 --assume-warp-synch` | 0 | ASSERTED | 146 |
| `racy-cross-warp.cu` | cross-warp race that `--assume-warp-synch` must not mask | `--block-dim=64 --assume-warp-synch` | 1 | ASSERTED | 150 |
| `drf-read-congruence.cu` | index `A[t / 32] + t`; one warp per block makes the loaded base common | `--block-dim=32` | 0 | ASSERTED | 998 |
| `drf-read-congruence.cu` | same | `--block-dim=64` | 1 | ASSERTED | 1001 |
| `drf-popc-range.cu` | `out[t * 64 + __popc(t)]`; `__popc` as a bounded pure function | none | 0 | ASSERTED | 1076 |
| `drf-popcll-range.cu` | `out[t * 128 + __popcll(t)]` | none | 0 | ASSERTED | 1085 |
| `racy-shared-mem-2.cu` | ordinary kernel with a device helper, run with `--subgroup-size=32` to show ordinary routing is preserved | `--subgroup-size=32` | 1 | ASSERTED | 157 |
| `racy-loop-assume.cu` | ordinary kernel; binder-scoped `--assume` still works under `--subgroup-size` | `--subgroup-size=32 --assume "binder=i: i == threadIdx.x"` | 0 | ASSERTED | 158-159 |

### 4.4 IR-level tests that assert component verdicts

`drf/test/test_subgroup_memory_ordering.ml` builds kernels from these pieces (CUDA-syntax rendering is mine): `write` = `if (threadIdx.x == 0) x[0] = 1;`, `read` = `tmp = x[0];`, `reduce` = `value = warp_reduce_sum(0);`, `shuffle` = `value = __shfl_sync(-1, 0, 0);`, `barrier` = `__syncwarp();`, `block_barrier` = `__syncthreads();`, `matrix` = `mma_sync(frag, frag, frag, frag);` with `frag : nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>`. Target: subgroup size 32, x-contiguous, `blockDim = (threads,1,1)`, `threads` = 32 unless stated.

| # | Statement sequence | threads | Asserted `mem_drf` |
| --- | --- | --- | --- |
| 1 | `reduce; write; read` | 32 | `not_drf` |
| 2 | `write; reduce; read` | 32 | `not_drf` |
| 3 | `write; shuffle; read` | 32 | `not_drf` |
| 4 | `write; barrier; read` | 32 | `drf` |
| 5 | `write; matrix; read` | 32 | `not_drf` |
| 6 | `write; barrier; shuffle; read` | 32 | `drf` |
| 7 | `write; shuffle; barrier; read` | 32 | `drf` |
| 8 | `write; shuffle; barrier; read` | 64 | `not_drf` |
| 9 | `write; shuffle; block_barrier; read` | 64 | `drf` |

`faial-subgroup/drf/test/test_subgroup_memory_ordering.ml:25-68` (verbatim)

```ocaml
let write : D_lang.Stmt.t =
  IfStmt
    {
      cond =
        BinaryOperator
          {
            lhs = D_lang.Expr.ident Variable.tid_x;
            opcode = "==";
            rhs = num 0;
            ty = J_type.bool;
          };
      then_stmt =
        WriteAccessStmt
          { target = address; source = num 1; payload = None; guard = None };
      else_stmt = Skip;
    }

let read : D_lang.Stmt.t =
  ReadAccessStmt
    { target = var "tmp"; source = address; ty = Ty.int; guard = None }

let result_call name args : D_lang.Stmt.t =
  SExpr
    (BinaryOperator
       {
         lhs = D_lang.Expr.ident (var "value");
         opcode = "=";
         rhs = call name args;
         ty = J_type.int;
       })

let reduce = result_call "warp_reduce_sum" [ num 0 ]
let shuffle = result_call "__shfl_sync" [ num (-1); num 0; num 0 ]
let barrier = D_lang.Stmt.SExpr (call "__syncwarp" [])
let block_barrier = D_lang.Stmt.SExpr (call "__syncthreads" [])

let fragment =
  D_lang.Expr.ident (var "frag")
    ~ty:
      (Ty.of_c_string
         "nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>")

let matrix =
  D_lang.Stmt.SExpr (call "mma_sync" [ fragment; fragment; fragment; fragment ])
```

`faial-subgroup/drf/test/test_subgroup_memory_ordering.ml:106-134` (verbatim)

```ocaml
let () =
  Alcotest.run "Subgroup memory ordering"
    [
      ( "source_to_solver",
        [
          Alcotest.test_case "unsynchronized accesses race" `Quick
            (check_memory "not_drf" [ reduce; write; read ]);
          Alcotest.test_case "reduction does not order memory" `Quick
            (check_memory "not_drf" [ write; reduce; read ]);
          Alcotest.test_case "shuffle does not order memory" `Quick
            (check_memory "not_drf" [ write; shuffle; read ]);
          Alcotest.test_case "warp barrier orders memory" `Quick
            (check_memory "drf" [ write; barrier; read ]);
          Alcotest.test_case "matrix collective does not order ordinary memory"
            `Quick
            (check_memory "not_drf" [ write; matrix; read ]);
          Alcotest.test_case "shuffle preserves preceding warp barrier" `Quick
            (check_memory "drf" [ write; barrier; shuffle; read ]);
          Alcotest.test_case "shuffle preserves following warp barrier" `Quick
            (check_memory "drf" [ write; shuffle; barrier; read ]);
          Alcotest.test_case "warp barrier does not order different warps"
            `Quick
            (check_memory ~threads:64 "not_drf"
               [ write; shuffle; barrier; read ]);
          Alcotest.test_case "block barrier orders different warps" `Quick
            (check_memory ~threads:64 "drf"
               [ write; shuffle; block_barrier; read ]);
        ] );
    ]
```

`drf/test/test_subgroup_uniformity.ml` (29 cases). Selected assertions (CUDA rendering mine; configured subgroup size 32; "structural" means no semantic prover was passed to `check_kernel`):

| Kernel / control | Site | Asserted `subgroup_uniformity` | Lines |
| --- | --- | --- | --- |
| top-level `__syncwarp()` and `store_matrix_sync` | both | `drf`; full `drf` with memory `drf` | 166-180 |
| control `threadIdx.x < 32` on `store_matrix_sync` (structural) | store | site `ub(reason=non_uniform_control)`, verdict `undefined_behavior`, full `not_drf` with memory `drf` | 182-215 |
| `i0 < n` with alias `i0 = blockDim.x*blockIdx.x + threadIdx.x`, `n` uniform, precondition `n % 32 == 0`, `blockDim.x = 256`, semantic prover | store | `drf`, proof method `semantic` | 147-164, 217-235 |
| same without the precondition, semantic prover | store | `ub(reason=non_uniform_control)` | 237-249 |
| control `threadIdx.x == 0`, semantic prover | store | `ub(reason=non_uniform_control)` | 251-267 |
| control `threadIdx.x / 32 == subgroup` with `subgroup` uniform | store | `drf` | 269-285 |
| control `threadIdx.y == 0` / `threadIdx.z == 0`, explicit config | store | `drf` | 342-360 |
| same with missing config | store | `undefined_behavior` | 307-340 |
| control `threadIdx.x % 32 == 0`; control `unknown_local == 0` | store | both `ub(...)` | 362-392 |
| control on a ballot result `mask == 0` | store | `ub(...)` ("subgroup result is varying") | 394-418 |
| source kernel `if (threadIdx.x < 32) __syncwarp();` (structural) | syncwarp | `undefined_behavior`; full `not_drf` | 420-464 |
| `while (threadIdx.x < 32) __syncwarp();` and `switch (threadIdx.x % 32) { default: __syncwarp(); }` (structural) | syncwarp | `undefined_behavior`; full `not_drf` | 466-504, 1167-1175 |
| `while (params.seq_len_kv > 0) __syncwarp();` | syncwarp | `drf` | 506-548 |
| `int tid = threadIdx.x; int warp_id = tid / WARP_SIZE; for (int kv_block = warp_id; kv_block < 2; ) __syncwarp();` with `WARP_SIZE = 32` | syncwarp | `drf` | 550-614 |
| same with `WARP_SIZE = 16` | syncwarp | `undefined_behavior` | 616-620 |
| `int warp_size = ggml_cuda_get_physical_warp_size(); int warp = tid / warp_size; if (warp == 0) __syncwarp();` (helper returns 32) | syncwarp | `drf` | 622-679 |
| `if (enabled) __syncwarp();` with `enabled` a non-type template parameter | syncwarp | `drf` | 681-715 |
| eight alias-invalidation variants (reassignment of `warp_id`, one-path introduction, loop-body invalidation, ...) | syncwarp | all `undefined_behavior` | 717-1165 |

`drf/test/test_subgroup_solver.ml:1208-1231` asserts the summary lines `mem_drf: drf`, `subgroup_uniformity: undefined_behavior`, `drf_full: not_drf` together for one kernel (memory obligation trivially unsat; `store_matrix_sync` under `threadIdx.x < 32`, structural).

## 5. The eight representative kernels (verbatim)

Summary table.

| Kernel | File (under `faial-subgroup/`) | Flags | Expected | `mem_drf` / `subgroup_uniformity` / `drf_full` | One-sentence reason |
| --- | --- | --- | --- | --- | --- |
| (a) | `examples/drf/drf-saxpy.cu` | none (defaults `blockDim=(1024,1,1)`, `gridDim=(1,1,1)`); also `--all-dims --all-levels` | exit 0 both (ASSERTED, `test.ml:22`, `:25`) | ordinary route: status `drf`; no warp site | Each thread reads `x[i]` and reads and writes `y[i]` only for its own `i = blockIdx.x*blockDim.x + threadIdx.x`, which is injective in the thread once `blockDim.y/z` and `gridDim.y/z` are 1 (the in-source `__assume` lines under `--all-dims`, the concrete defaults otherwise). |
| (b) | `examples/drf/racy-saxpy.cu` | none; also `--logic QF_AUFBV` | exit 1 both (ASSERTED, `test.ml:18`, `:20`) | ordinary route: status `racy` | Thread `t` reads `y[i+1]`, which thread `t+1` writes in the same phase. |
| (c) | `examples/drf/drf-cav21.cu` (companion `racy-cav21.cu`) | none | exit 0 (ASSERTED, `test.ml:195`); companion exit 1 (`:193`) | ordinary route | Two `__syncthreads()` per outer iteration split the body into a phase that touches only the thread's own cells (`y[tid]` written, `x[tid]` read) and a phase that reads `y[tid+j]` but writes only `x[tid]`; dropping the second barrier merges the second phase of iteration `r` with the first phase of iteration `r+1`, so a read of `y[tid+j]` meets another thread's write of `y[tid]`. |
| (d) | `examples/drf/drf-subgroup-repeated-syncwarp.cu` | `--subgroup-size=32 --block-dim=32` | exit 0 (ASSERTED, `test.ml:179-181`) | `drf` / `drf` / `drf` (CODE-IMPLIED) | The reduction exchanges register values only, the loop bound is a constant so every `warp_reduce_sum` and `__syncwarp` site is uniform, and the only memory access is `output[threadIdx.x]`. |
| (e) | `examples/drf/racy-subgroup-shuffle.cu` | `--subgroup-size=32 --block-dim=32` | exit 1 (ASSERTED, `test.ml:152-154`) | `not_drf` / `drf` / `not_drf` (INFERRED; IR analogue ASSERTED) | Thread 0 writes `scratch[0]` and every thread reads it with only a shuffle in between, and a shuffle is a participation event that does not order memory. |
| (f) | `examples/drf/drf-subgroup-shuffle-syncwarp.cu` | `--subgroup-size=32 --block-dim=32` | exit 0 (ASSERTED, `test.ml:171-173`) | `drf` / `drf` / `drf` (CODE-IMPLIED) | Same kernel with `__syncwarp()` before the read: write and read get different warp phases and, with one warp per block, no cross-warp pair exists. |
| (g) | `examples/barrier_div/tid-conditional.cu` (workgroup barrier) and the AST kernel `guarded_syncwarp` in `drf/test/test_subgroup_uniformity.ml:420-464` (warp barrier) | `faial-sync --check=...`; AST test: subgroup size 32 | `.cu`: `well-sync` 0, `barrier-div` 1, `missing-participants` 1 (ASSERTED, `examples/barrier_div/test.ml:68-70`); AST: `subgroup_uniformity = undefined_behavior`, full `not_drf` (ASSERTED, structural) | AST: memory assumed `drf` / `undefined_behavior` / `not_drf` | The barrier sits under a `threadIdx.x`-dependent branch, so not every thread of the group reaches it. |
| (h) | `examples/drf/drf-subgroup-repeated-barrier.cu` (companions `racy-subgroup-repeated-barrier-sites.cu`, `drf-popc-range.cu`) | `--subgroup-size=32 --block-dim=32` (popc: none) | exit 0 (ASSERTED, `test.ml:176-178`); racy companion exit 1 (`:182-184`); popc exit 0 (`:1076`) | `drf` / `drf` / `drf` (CODE-IMPLIED); racy companion `not_drf` / `drf` / `not_drf` (INFERRED) | Every access is to the thread's own cell (`values[threadIdx.x]`, `output[threadIdx.x]`), and the barrier sites repeat under a uniform constant-bound loop; in the racy companion all threads read `row_state[0]` and thread 0 writes it in the same block phase with only a reduction in between. |

Launch dependence:

- (d), (e), (f), (h) are stated for exactly one warp per block (`--block-dim=32`, subgroup size 32). For (f) the IR analogue with 64 threads is ASSERTED `not_drf` (`drf/test/test_subgroup_memory_ordering.ml:126-129`): a warp barrier does not order thread 0's write against a read by thread 32.
- (a) relies on in-source `__assume` facts under `--all-dims --all-levels`; the same kernel without them (`drf-assume.cu`) is expected to exit 1 under those flags and 0 once the facts are supplied with `--assume` (`examples/drf/test.ml:26-42`).
- (e) and the racy companion of (h) are racy only because of the rule "collectives do not order memory". In both, the conflicting accesses sit on opposite sides of a full-warp collective that every thread executes; a model that derives ordering from the collective's rendezvous would call them ordered.

### (a) plain DRF by thread-id indexing

**`faial-subgroup/examples/drf/drf-saxpy.cu`** (238 bytes, 8 newline characters, sha256 `24ec9fd6d399e23dde1a014196afa168ceeb01c3d7bb4e5718e59600e183f352`)

```c
__global__
void saxpy(int n, float a, float *x, float *y)
{
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) y[i] = a*x[i] + y[i];
}
```

Tutorial variant (same kernel without the `__assume` lines; `tutorial/README.md:17-22` shows the expected output `Kernel 'saxpy' is DRF!`):

**`faial-subgroup/tutorial/saxpy.cu`** (143 bytes, 5 newline characters, no trailing newline, sha256 `f5f4fac8a31e4156251722cb1474703a15068910bed58e661b173b3c4daad92b`)

```c
__global__
void saxpy(int n, float a, float *x, float *y)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) y[i] = a*x[i] + y[i];
}
```

### (b) racy variant

**`faial-subgroup/examples/drf/racy-saxpy.cu`** (130 bytes, 6 newline characters, sha256 `dfe0d2b922208d7369c90f457076b6db1022157fbce2fea2de97707c459cf07b`)

```c
__global__
void saxpy(float a, float *x, float *y)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  y[i] = a*x[i] + y[i + 1];
}
```

Tutorial variant (`tutorial/README.md:47-71` shows the report: one data race on line 5 between `threadIdx.x = 1` and `threadIdx.x = 0`, `index = 1`, `blockDim.x = 1024`, `n = 2`):

**`faial-subgroup/tutorial/saxpy-buggy.cu`** (147 bytes, 5 newline characters, no trailing newline, sha256 `8a126014ed7b94b7530434226b1f91781287280c84c7c9c18c422127e78477f4`)

```c
__global__
void saxpy(int n, float a, float *x, float *y)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) y[i] = a*x[i] + y[i + 1];
}
```

### (c) barrier-phased kernel

**`faial-subgroup/examples/drf/drf-cav21.cu`** (305 bytes, 14 newline characters, sha256 `2fee9f330255da44bc8bba7615dd615cdce0cd43d962f176a647e63b4e25fe5b`)

```c
__global__
void saxpy(int N, float a, float *x, float *y)
{
  for (int r = 0; r < N; r++) { 
    for (int i = 0; i < N; i++) {
      y[threadIdx.x] = a*x[threadIdx.x];
    }
    __syncthreads();
    for (int j = 0; j < N; j++) {
      x[threadIdx.x] = y[threadIdx.x + j];
    }
    __syncthreads();
  }
}
```

Racy companion (second barrier removed):

**`faial-subgroup/examples/drf/racy-cav21.cu`** (283 bytes, 12 newline characters, no trailing newline, sha256 `a32da7789de9447688cde6ded9ad1aa05291dc9fb5063e12bd5b31ea1ac66ed6`)

```c
__global__
void saxpy(int N, float a, float *x, float *y)
{
  for (int r = 0; r < N; r++) { 
    for (int i = 0; i < N; i++) {
      y[threadIdx.x] = a*x[threadIdx.x];
    }
    __syncthreads();
    for (int j = 0; j < N; j++) {
      x[threadIdx.x] = y[threadIdx.x + j];
    }
  }
}
```

Smaller barrier-phased pair in which thread 0 publishes a value and all threads read it after the barrier (`examples/drf/test.ml:1634`, `:1636`: exit 0 and exit 1). It uses the CUDA vector type `double4`:

**`faial-subgroup/examples/drf/drf-shared-scalar-object.cu`** (491 bytes, 11 newline characters, sha256 `74360c33f3a9ba86d9a4e80432424398f0f298df35a555c574636082b8f8213f`)

```c
// A scalar in shared memory is spelled with a subscript of its own, so
// [v] is written [v[0]] and that index reaches the object rather than a
// cell inside it. Counting it as a level off the type left the store
// naming an object whose lanes are the memory, and the store went missing
// while the lane read beside it resolved.
__global__ void k(double *out) {
  __shared__ double4 v;
  if (threadIdx.x == 0) v = make_double4(1, 2, 3, 4);
  __syncthreads();
  out[threadIdx.x] = v.x;
}
```

**`faial-subgroup/examples/drf/racy-shared-scalar-object.cu`** (272 bytes, 7 newline characters, sha256 `c34399a8841e7738d738e6f87a9ebe2127949f2a84dcf65588f98eadd3bed416`)

```c
// The twin of drf-shared-scalar-object.cu with the barrier taken out, so
// the lane one thread stores is the lane the others read.
__global__ void k(double *out) {
  __shared__ double4 v;
  if (threadIdx.x == 0) v = make_double4(1, 2, 3, 4);
  out[threadIdx.x] = v.x;
}
```

### (d) warp reduction that is DRF

Reductions appear only as calls to the recognised helper name. This is the smallest one:

**`faial-subgroup/examples/drf/drf-subgroup-repeated-syncwarp.cu`** (269 bytes, 12 newline characters, sha256 `6700a3c6dd2c2f601d6a5039de0ae1316765bc4c54cb22fe70944257ca1fc9d3`)

```c
__device__ int warp_reduce_sum(int value);

__global__ void repeated_syncwarp(int *output) {
  int value = threadIdx.x;

  for (int iteration = 0; iteration < 2; ++iteration) {
    value = warp_reduce_sum(value);
    __syncwarp();
  }

  output[threadIdx.x] = value;
}
```

For reference, the two older shared-memory halving reductions that use `__syncwarp` textually (both in the `unsupported` list):

**`faial-subgroup/examples/drf/drf-warp.cu`** (416 bytes, 16 newline characters, sha256 `37975f3a9c78cfe2a59560dd88e1a6bc97145583676f7bf22590f3093b85c44d`)

```c
__global__
void saxpy_racefree(int n, float a, float *shmem, float *y)
{
unsigned tid = threadIdx.x;
int v = 0;
v += shmem[tid+16]; __syncwarp();
shmem[tid] = v; __syncwarp();
v += shmem[tid+8]; __syncwarp();
shmem[tid] = v; __syncwarp();
v += shmem[tid+4]; __syncwarp();
shmem[tid] = v; __syncwarp();
v += shmem[tid+2]; __syncwarp();
shmem[tid] = v; __syncwarp();
v += shmem[tid+1]; __syncwarp();
shmem[tid] = v;
}
```

**`faial-subgroup/examples/drf/racy-warp.cu`** (358 bytes, 12 newline characters, sha256 `c64703034112cf764430a9df5ae151bace5cbfdc3b37b6bd59fd3b3cc8c16140`)

```c
__global__
void saxpy_racy(int n, float a, float *shmem, float *y)
{
  unsigned tid = threadIdx.x;
  // Incorrect use of __syncwarp()
  shmem[tid] += shmem[tid+16]; __syncwarp();
  shmem[tid] += shmem[tid+8]; __syncwarp();
  shmem[tid] += shmem[tid+4]; __syncwarp();
  shmem[tid] += shmem[tid+2]; __syncwarp();
  shmem[tid] += shmem[tid+1]; __syncwarp();
}

```

### (e) racy shuffle kernel: a collective must not hide a memory race

**`faial-subgroup/examples/drf/racy-subgroup-shuffle.cu`** (247 bytes, 8 newline characters, sha256 `5fe104643c4c5d0c7cc4e6071eb4b4fdd09afd7d1806871e2fec39240523f8fa`)

```c
__global__ void shuffle_does_not_order_memory(int *output) {
  __shared__ int scratch[1];
  if (threadIdx.x == 0) {
    scratch[0] = 1;
  }
  int value = __shfl_sync(0xffffffffu, (int)threadIdx.x, 0);
  output[threadIdx.x] = scratch[0] + value;
}
```

Obligations by reading (INFERRED): on `scratch`, write/write requires both threads to satisfy `threadIdx.x == 0`, contradiction with distinct threads; write/read has `threadIdx.x$T1 == 0`, any distinct `T2`, same index 0, same phase `W0/S[]`: satisfiable. `output[threadIdx.x]` is injective.

### (f) syncwarp-ordered kernel

**`faial-subgroup/examples/drf/drf-subgroup-shuffle-syncwarp.cu`** (270 bytes, 9 newline characters, sha256 `eb65744804d766dffb2a25cf033f2f9c51974973a345d445ad310d4e97122bb0`)

```c
__global__ void syncwarp_orders_memory_after_shuffle(int *output) {
  __shared__ int scratch[1];
  if (threadIdx.x == 0) {
    scratch[0] = 1;
  }
  int value = __shfl_sync(0xffffffffu, (int)threadIdx.x, 0);
  __syncwarp();
  output[threadIdx.x] = scratch[0] + value;
}
```

By reading (consistent with the CODE-IMPLIED verdict): the write has phase `W0/S[]`, the read has phase `W0/S[<syncwarp site>]`; the keys differ, so the goal gains `threadIdx.x$T1 / 32 != threadIdx.x$T2 / 32`, which is unsatisfiable when `blockDim.x = 32`.

### (g) warp primitive under thread-dependent control flow

Two verbatim sources cover the shape.

Workgroup-barrier version, checked by `faial-sync`. The three properties are "`well-sync` (each thread is internally deterministic at every barrier), `barrier-div` (any two threads of the same group agree on every barrier), `missing-participants` (every thread reaches every block-wide barrier)" (`barrier_div/bin/check.ml:461-466`).

**`faial-subgroup/examples/barrier_div/tid-conditional.cu`** (288 bytes, 10 newline characters, sha256 `fc54110ce14f80bb5443c5c316e5ac8afb06bb9de73077c5dd5b092a325850f6`)

```c
// expected: missing participants at the barrier.
//
// Only threads with tid.x < 17 reach the __syncthreads(); the remaining
// 15 threads (out of a 32-thread block) skip it. Cohort = 17, expected = 32.

__global__ void k() {
    if (threadIdx.x < 17) {
        __syncthreads();
    }
}
```

Harness tuples for it:

`faial-subgroup/examples/barrier_div/test.ml:66-81` (verbatim)

```ocaml
    (* tid-conditional: __syncthreads inside [tid_x < 17]. Half-ish the
       threads skip it — barrier-div and missing-participants both flag. *)
    ("tid-conditional.cu", [ "--check=well-sync" ], 0);
    ("tid-conditional.cu", [ "--check=barrier-div" ], 1);
    ("tid-conditional.cu", [ "--check=missing-participants" ], 1);
    (* tid-conditional under --all-dims: blockDim.x is symbolic, so the
       analyzer can no longer prove every thread reaches the barrier and
       missing-participants flags. With --assume "blockDim.x <= 17"
       injected as a kernel pre-condition, every in-block tid_x satisfies
       the guard and the property holds. Exercises the --assume CLI flag
       (and that it composes with --all-dims). *)
    ("tid-conditional.cu",
      [ "--all-dims"; "--check=missing-participants" ], 1);
    ("tid-conditional.cu",
      [ "--all-dims"; "--check=missing-participants";
        "--assume"; "blockDim.x <= 17" ], 0);
```

Warp-barrier version, as an OCaml AST (CUDA rendering: `void guarded_syncwarp() { if (threadIdx.x < 32) { __syncwarp(); } }`, subgroup size 32):

`faial-subgroup/drf/test/test_subgroup_uniformity.ml:50-57` (verbatim)

```ocaml
let thread_x_lt_32 () : D_lang.Expr.t =
  D_lang.Expr.BinaryOperator
    {
      lhs = ident "threadIdx.x";
      opcode = "<";
      rhs = D_lang.Expr.IntegerLiteral 32;
      ty = J_type.bool;
    }
```

`faial-subgroup/drf/test/test_subgroup_uniformity.ml:420-464` (verbatim)

```ocaml
let test_source_thread_x_guard_reaches_uniformity_checker () : unit =
  let condition = thread_x_lt_32 () in
  let source_kernel : D_lang.Kernel.t =
    {
      id = Imp.Function_id.make ~name:"guarded_syncwarp" ~ty:"void ()" ();
      decl_id = None;
      returns_location = false;
      code =
        IfStmt
          {
            cond = condition;
            then_stmt = SExpr (call_expr "__syncwarp" []);
            else_stmt = Skip;
          };
      type_params = [];
      template_args = [];
      params = [];
      attribute = D_lang.KernelAttr.Default;
    }
  in
  match
    Source.route_program ~target_config:(subgroup_config ())
      [ D_lang.Def.Kernel source_kernel ]
  with
  | Ok [ Source.Subgroup_matrix subgroup ] ->
      let site_controls = List.map source_site_control subgroup.site_controls in
      let result =
        Uniformity.check_kernel ~site_controls
          ~uniform_vars:subgroup.uniform_vars subgroup.matrix_kernel
        |> expect_uniformity_ok
      in
      let site = single_site_result result in
      Alcotest.(check int)
        "source control depth" 1
        (Uniformity.site_result_control_depth site);
      Alcotest.(check string)
        "source-guarded subgroup op is UB" "undefined_behavior"
        (Uniformity.verdict_to_string (Uniformity.function_verdict result));
      Alcotest.(check string)
        "full verdict rejects source-guarded subgroup op" "not_drf"
        (Uniformity.full_verdict_to_string
           (Uniformity.compose Uniformity.Memory_drf
              (Uniformity.function_verdict result)))
  | Ok _ -> Alcotest.fail "guarded subgroup route returned unexpected kernels"
  | Error error -> Alcotest.fail (Source.error_to_string error)
```

Related fixtures for the same kernel:

**`faial-subgroup/examples/barrier_div/tid-mod.cu`** (397 bytes, 13 newline characters, sha256 `e3480f12189da565414478b6e50c9f152713d65d4153f17a4da50459e4c8181d`)

```c
// expected: well-synchronized
//
// Branch on threadIdx alone. The guard mentions only architectural state,
// which is shared between T1 and T2, so each thread's reach decision is
// fixed by its tid.

__global__ void k(int *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
        if (idx < n) data[idx] += 1;
    }
}
```

**`faial-subgroup/examples/sync/barrier_div01.cu`** (417 bytes, 24 newline characters, sha256 `e3b5c6e66d5911d4ed669184b21e786c729e59d12f6402801c309fb4d0f81c3b`)

```c
/*

Example: divergent barrier

Here only even threads are synchronized
*/

#include <stdio.h>

__global__ void divergent_barrier_kernel(int * data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Some computation
    if (idx < n) {
        data[idx] = idx * 2;
    }

    if (threadIdx.x % 2 == 0) {
        __syncthreads();

        if (idx < n) {
            data[idx] += 1;
        }
    }
}
```

`tid-mod.cu` is expected `well-sync` 0, `barrier-div` 1, `missing-participants` 1 (`examples/barrier_div/test.ml:84-86`).

### (h) repeated barrier in a loop; popc

**`faial-subgroup/examples/drf/drf-subgroup-repeated-barrier.cu`** (368 bytes, 15 newline characters, sha256 `892c9827fb8b7bafa1a9d955519038ddb091cf053af7dd033d0276f8761396de`)

```c
__device__ int warp_reduce_sum(int value);

__global__ void repeated_barrier(int *output) {
  __shared__ int values[32];
  int value = threadIdx.x;

  for (int iteration = 0; iteration < 2; ++iteration) {
    values[threadIdx.x] = value;
    __syncthreads();
    value = warp_reduce_sum(values[threadIdx.x]);
    __syncthreads();
  }

  output[threadIdx.x] = value;
}
```

Racy companion (the loop bound is the kernel parameter member `params.iterations`):

**`faial-subgroup/examples/drf/racy-subgroup-repeated-barrier-sites.cu`** (621 bytes, 28 newline characters, sha256 `58d5d84e45ddfb0f9e1e01fd627493ffefcd21e59b1403b967e3bf9008796352`)

```c
__device__ int warp_reduce_sum(int value);

struct RepeatedBarrierParams {
  int iterations;
};

__global__ void repeated_barrier_sites(RepeatedBarrierParams params,
                                       int *output) {
  __shared__ int row_state[1];

  if (threadIdx.x == 0) {
    row_state[0] = 0;
  }
  __syncthreads();

  int value = 0;
  for (int iteration = 0; iteration < params.iterations; ++iteration) {
    int previous = row_state[0];
    value = warp_reduce_sum(previous + threadIdx.x);

    if (threadIdx.x == 0) {
      row_state[0] = value;
    }
    __syncthreads();
  }

  output[threadIdx.x] = value;
}
```

`__popc` as a bounded pure function in an index (ordinary pipeline):

**`faial-subgroup/examples/drf/drf-popc-range.cu`** (276 bytes, 7 newline characters, sha256 `be439609e924f411e614abc13e20c8f44e23a3df7f2344e67e9ba11731e0396c`)

```c
// __popc counts the set bits of a 32-bit value, so its result lies in
// 0..32 like __clz and __ffs. Same stride argument as
// drf-clz-range.cu, against a third entry carrying that range.
__global__ void k(int *out) {
  int t = threadIdx.x;
  out[t * 64 + __popc(t)] = t;
}
```

## 6. `result.txt`

### 6.1 What produced it

`faial-subgroup/result.txt`: 38757 bytes, one line of JSON, sha256 `d561d0d894e1b6cbe9f3d5df746053766a3ac8bff58fd7c0bbadf8816bf803b2`.

Top-level keys: `kernels`, `argv`, `executable_name`, `z3_version`.

`argv` (JSON array):

```json
[
 "<home>/.../main.exe",
 "--json",
 "--cu-to-json=./bin/cu-to-json",
 "-DFAIAL_CAPTURE",
 "-D__float2half_rn(x)=((half)(x))",
 "--ignore-asserts",
 "-t",
 "10000",
 "--kernel",
 "flash_attn_ext_f16_ggml_wmma_d64_ncols16",
 "--block-dim",
 "128",
 "--subgroup-size",
 "32",
 "--find-true-dr",
 "../flash_attn_ggml_wmma_f16_extract.cu"
]
```

`executable_name` = `<home>/.../main.exe`; `z3_version` = `4.15.2.0`.

Kernel object keys: `kernel_name`, `target_config`, `status`, `mem_drf`, `subgroup_uniformity`, `drf_full`, `memory_checks`, `evidence`.

Scalar fields of the kernel object (verbatim):

```json
{
 "kernel_name": "flash_attn_ext_f16_ggml_wmma_d64_ncols16",
 "target_config": "cuda-like(threadIdx.x-contiguous(size=32))",
 "status": "drf",
 "mem_drf": "drf",
 "subgroup_uniformity": "drf",
 "drf_full": "drf",
 "memory_checks": {
  "total": 19,
  "racy": 0,
  "unknown": 0,
  "timeout": 0,
  "unsupported": 0,
  "pre_solver_unsat": 0
 }
}
```

- The file was committed on 2026-06-29 (`fcdd6ca3`), earlier than the state of the tool that the rest of this note describes (section 1 lists the later commits). It contains obligations for matrix stores (#4 and #15 below); the checker described in section 3.3 builds obligations for ordinary accesses only. The executable path in the file is a build directory outside this checkout.

### 6.2 What it shows

One kernel, `flash_attn_ext_f16_ggml_wmma_d64_ncols16` (the llama.cpp/ggml WMMA flash-attention kernel specialised to `D = 64`, `ncols = 16`), with `blockDim = (128,1,1)` = 4 warps of 32, verdicts `status = mem_drf = subgroup_uniformity = drf_full = "drf"`, `memory_checks = {total: 19, racy: 0, unknown: 0, timeout: 0, unsupported: 0, pre_solver_unsat: 0}`. All 19 obligations are `solver=unsat(drf)`.

| Obligation | Workgroup phase | Array | Left access | Right access | Left `S[...]` length | Right `S[...]` length | Not-same-subgroup conjunct | Solver | Flattened conjuncts |
| --- | ---: | --- | --- | --- | ---: | ---: | --- | --- | ---: |
| #0 | 0 | `KQ_rowsum` | `ordinary_write` | `ordinary_write` | 0 | 0 | no | `unsat(drf)` | 36 |
| #1 | 0 | `KQ_max` | `ordinary_write` | `ordinary_write` | 0 | 0 | no | `unsat(drf)` | 36 |
| #2 | 0 | `VKQ` | `ordinary_write` | `ordinary_write` | 0 | 0 | no | `unsat(drf)` | 40 |
| #3 | 1 | `KQ` | `ordinary_write` | `ordinary_write` | 0 | 0 | no | `unsat(drf)` | 60 |
| #4 | 3 | `KQ` | `matrix_store` | `matrix_store` | 13 | 13 | yes | `unsat(drf)` | 63 |
| #5 | 4 | `KQ` | `ordinary_read` | `ordinary_write` | 14 | 16 | yes | `unsat(drf)` | 67 |
| #6 | 4 | `KQ` | `ordinary_read` | `ordinary_write` | 15 | 16 | yes | `unsat(drf)` | 67 |
| #7 | 4 | `KQ` | `ordinary_write` | `ordinary_write` | 16 | 16 | no | `unsat(drf)` | 66 |
| #8 | 4 | `KQ_rowsum` | `ordinary_read` | `ordinary_write` | 16 | 16 | no | `unsat(drf)` | 56 |
| #9 | 4 | `KQ_rowsum` | `ordinary_write` | `ordinary_write` | 16 | 16 | no | `unsat(drf)` | 56 |
| #10 | 4 | `KQ_max` | `ordinary_read` | `ordinary_write` | 14 | 16 | yes | `unsat(drf)` | 54 |
| #11 | 4 | `KQ_max` | `ordinary_read` | `ordinary_write` | 15 | 16 | yes | `unsat(drf)` | 54 |
| #12 | 4 | `KQ_max` | `ordinary_write` | `ordinary_write` | 16 | 16 | no | `unsat(drf)` | 56 |
| #13 | 4 | `VKQ` | `ordinary_read` | `ordinary_write` | 16 | 16 | no | `unsat(drf)` | 68 |
| #14 | 4 | `VKQ` | `ordinary_write` | `ordinary_write` | 16 | 16 | no | `unsat(drf)` | 68 |
| #15 | 6 | `KQ` | `matrix_store` | `matrix_store` | 65 | 65 | yes | `unsat(drf)` | 51 |
| #16 | 7 | `VKQ` | `ordinary_read` | `ordinary_write` | 66 | 66 | no | `unsat(drf)` | 68 |
| #17 | 7 | `VKQ` | `ordinary_write` | `ordinary_write` | 66 | 66 | no | `unsat(drf)` | 68 |
| #18 | 8 | `dst` | `ordinary_write` | `ordinary_write` | 66 | 66 | no | `unsat(drf)` | 64 |

Shape of every goal (flattened conjunction):

1. launch pin: `blockDim.x == 128`, `blockDim.y == 1`, `blockDim.z == 1`;
2. both threads in range: `0 <= threadIdx.{x,y,z}$T{1,2} < blockDim.{x,y,z}`;
3. distinct threads: `threadIdx.x$T1 != threadIdx.x$T2 || threadIdx.y$T1 != threadIdx.y$T2 || threadIdx.z$T1 != threadIdx.z$T2`;
4. for each task, the access's path condition and numeric aliases; thread-local names carry `$T1`/`$T2`, names shared by both tasks carry no suffix (`NCOLS`, `WG_SIZE`, `NWARPS`, `WARP_SIZE`, `D`, `D_PADDED`, `KQS_PADDED`, `FATTN_KQ_STRIDE`, `FRAG_M`, `KQ_STRIDE_TC`, `i0`, `k_VKQ_0`, `ic0`, `sequence`, `blockIdx.*`, `params.seq_len_kv`, `params.seq_len_q`);
5. same index and non-negative index;
6. in the obligations marked "yes" in the table above: not same subgroup.

Flattened conjuncts (task 1 side and shared facts; the task 2 side is the same with `$T2`) for representative obligations:

Obligation #0: phase 0, array `KQ_rowsum`, `ordinary_write/S[]` against `ordinary_write/S[]`, `unsat(drf)`.

```text
(blockDim.x == 128)
(blockDim.y == 1)
(blockDim.z == 1)
((threadIdx.x$T1 != threadIdx.x$T2) || ((threadIdx.y$T1 != threadIdx.y$T2) || (threadIdx.z$T1 != threadIdx.z$T2)))
(NCOLS == 16)
(WG_SIZE == (NWARPS * WARP_SIZE))
(NWARPS == 4)
(WARP_SIZE == 32)
(tid$T1 == threadIdx.x$T1)
(WG_SIZE != 0)
(j$T1 < NCOLS)
(((j$T1 - tid$T1) % WG_SIZE) == 0)
(tid$T1 <= j$T1)
(j$T1 == j$T2)
(j$T1 >= 0)
```

Obligation #3: phase 1, array `KQ`, `ordinary_write/S[]` against `ordinary_write/S[]`, `unsat(drf)`.

```text
(blockDim.x == 128)
(blockDim.y == 1)
(blockDim.z == 1)
((threadIdx.x$T1 != threadIdx.x$T2) || ((threadIdx.y$T1 != threadIdx.y$T2) || (threadIdx.z$T1 != threadIdx.z$T2)))
(D == 64)
(KQS_PADDED == (8 + FATTN_KQ_STRIDE))
(FATTN_KQ_STRIDE == 256)
(NCOLS == 16)
(NWARPS == 4)
(WARP_SIZE == 32)
(i$T1 == (i0 + lane_id$T1))
(lane_id$T1 == (tid$T1 % WARP_SIZE))
(WARP_SIZE != 0)
(tid$T1 == threadIdx.x$T1)
(j$T1 == (j0$T1 + warp_id$T1))
(warp_id$T1 == (tid$T1 / WARP_SIZE))
(NWARPS != 0)
(i0 < D)
((i0 % WARP_SIZE) == 0)
(0 <= i0)
(j0$T1 < NCOLS)
((j0$T1 % NWARPS) == 0)
(0 <= j0$T1)
(((j$T1 * KQS_PADDED) + i$T1) == ((j$T2 * KQS_PADDED) + i$T2))
(((j$T1 * KQS_PADDED) + i$T1) >= 0)
```

Obligation #4: phase 3, array `KQ`, `matrix_store/S[2;3;4;5;7;8;9;10;11;12;13;14;15]` against `matrix_store/S[2;3;4;5;7;8;9;10;11;12;13;14;15]`, `unsat(drf)`.

```text
(blockDim.x == 128)
(blockDim.y == 1)
(blockDim.z == 1)
((threadIdx.x$T1 != threadIdx.x$T2) || ((threadIdx.y$T1 != threadIdx.y$T2) || (threadIdx.z$T1 != threadIdx.z$T2)))
(FATTN_KQ_STRIDE == 256)
(KQS_PADDED == (8 + FATTN_KQ_STRIDE))
(KQ_STRIDE_TC == (NWARPS * FRAG_M))
(FRAG_M == 16)
(NWARPS == 4)
(out_offset$T1 == (k1$T1 + (FRAG_M * warp_id$T1)))
(warp_id$T1 == (tid$T1 / WARP_SIZE))
(WARP_SIZE != 0)
(WARP_SIZE == 32)
(tid$T1 == threadIdx.x$T1)
(FATTN_KQ_STRIDE != 0)
(KQ_STRIDE_TC != 0)
(k_VKQ_0 < params.seq_len_kv)
((k_VKQ_0 % FATTN_KQ_STRIDE) == 0)
(0 <= k_VKQ_0)
(k1$T1 < FATTN_KQ_STRIDE)
((k1$T1 % KQ_STRIDE_TC) == 0)
(0 <= k1$T1)
(matrix_row_16$T1 >= 0)
(matrix_row_16$T1 < 16)
(matrix_col_16$T1 >= 0)
(matrix_col_16$T1 < 16)
((out_offset$T1 + ((matrix_col_16$T1 * KQS_PADDED) + matrix_row_16$T1)) == (out_offset$T2 + ((matrix_col_16$T2 * KQS_PADDED) + matrix_row_16$T2)))
((out_offset$T1 + ((matrix_col_16$T1 * KQS_PADDED) + matrix_row_16$T1)) >= 0)
(((threadIdx.y$T1 != threadIdx.y$T2) || (threadIdx.z$T1 != threadIdx.z$T2)) || ((threadIdx.x$T1 / 32) != (threadIdx.x$T2 / 32)))
```

Obligation #5: phase 4, array `KQ`, `ordinary_read/S[2;3;4;5;7;8;9;10;11;12;13;14;15;16]` against `ordinary_write/S[2;3;4;5;7;8;9;10;11;12;13;14;15;16;18;19]`, `unsat(drf)`.

```text
(blockDim.x == 128)
(blockDim.y == 1)
(blockDim.z == 1)
((threadIdx.x$T1 != threadIdx.x$T2) || ((threadIdx.y$T1 != threadIdx.y$T2) || (threadIdx.z$T1 != threadIdx.z$T2)))
(FATTN_KQ_STRIDE == 256)
(KQS_PADDED == (8 + FATTN_KQ_STRIDE))
(NCOLS == 16)
(NWARPS == 4)
(WARP_SIZE == 32)
(j$T1 == (j0$T1 + warp_id$T1))
(warp_id$T1 == (tid$T1 / WARP_SIZE))
(WARP_SIZE != 0)
(tid$T1 == threadIdx.x$T1)
(k$T1 == (k0$T1 + lane_id$T1))
(lane_id$T1 == (tid$T1 % WARP_SIZE))
(FATTN_KQ_STRIDE != 0)
(NWARPS != 0)
(k_VKQ_0 < params.seq_len_kv)
((k_VKQ_0 % FATTN_KQ_STRIDE) == 0)
(0 <= k_VKQ_0)
(j0$T1 < NCOLS)
((j0$T1 % NWARPS) == 0)
(0 <= j0$T1)
(k0$T1 < FATTN_KQ_STRIDE)
((k0$T1 % WARP_SIZE) == 0)
(0 <= k0$T1)
(((j$T1 * KQS_PADDED) + k$T1) == ((j$T2 * KQS_PADDED) + k$T2))
(((j$T1 * KQS_PADDED) + k$T1) >= 0)
(((threadIdx.y$T1 != threadIdx.y$T2) || (threadIdx.z$T1 != threadIdx.z$T2)) || ((threadIdx.x$T1 / 32) != (threadIdx.x$T2 / 32)))
```

Obligation #8: phase 4, array `KQ_rowsum`, `ordinary_read/S[2;3;4;5;7;8;9;10;11;12;13;14;15;16;18;19]` against `ordinary_write/S[2;3;4;5;7;8;9;10;11;12;13;14;15;16;18;19]`, `unsat(drf)`.

```text
(blockDim.x == 128)
(blockDim.y == 1)
(blockDim.z == 1)
((threadIdx.x$T1 != threadIdx.x$T2) || ((threadIdx.y$T1 != threadIdx.y$T2) || (threadIdx.z$T1 != threadIdx.z$T2)))
(FATTN_KQ_STRIDE == 256)
(NCOLS == 16)
(NWARPS == 4)
(j$T1 == (j0$T1 + warp_id$T1))
(warp_id$T1 == (tid$T1 / WARP_SIZE))
(WARP_SIZE != 0)
(WARP_SIZE == 32)
(tid$T1 == threadIdx.x$T1)
(lane_id$T1 == (tid$T1 % WARP_SIZE))
(FATTN_KQ_STRIDE != 0)
(NWARPS != 0)
(k_VKQ_0 < params.seq_len_kv)
((k_VKQ_0 % FATTN_KQ_STRIDE) == 0)
(0 <= k_VKQ_0)
(j0$T1 < NCOLS)
((j0$T1 % NWARPS) == 0)
(0 <= j0$T1)
(lane_id$T1 == 0)
(j$T1 == j$T2)
(j$T1 >= 0)
```

Obligation #15: phase 6, array `KQ`, `matrix_store/S[2;3;4;5;7;8;9;10;11;12;13;14;15;16;18;19;21;22;23;24;25;26;27;28;29;30;31;32;33;34;35;36;37;38;39;40;41;42;43;44;45;46;47;48;49;50;51;52;53;54;55;56;57;58;59;60;61;62;63;64;65;66;67;68;69]` against `matrix_store/S[2;3;4;5;7;8;9;10;11;12;13;14;15;16;18;19;21;22;23;24;25;26;27;28;29;30;31;32;33;34;35;36;37;38;39;40;41;42;43;44;45;46;47;48;49;50;51;52;53;54;55;56;57;58;59;60;61;62;63;64;65;66;67;68;69]`, `unsat(drf)`.

```text
(blockDim.x == 128)
(blockDim.y == 1)
(blockDim.z == 1)
((threadIdx.x$T1 != threadIdx.x$T2) || ((threadIdx.y$T1 != threadIdx.y$T2) || (threadIdx.z$T1 != threadIdx.z$T2)))
(FATTN_KQ_STRIDE == 256)
(KQS_PADDED == (8 + FATTN_KQ_STRIDE))
(part_offset$T1 == (FRAG_M * warp_id$T1))
(FRAG_M == 16)
(warp_id$T1 == (tid$T1 / WARP_SIZE))
(WARP_SIZE != 0)
(WARP_SIZE == 32)
(tid$T1 == threadIdx.x$T1)
(FATTN_KQ_STRIDE != 0)
(k_VKQ_0 < params.seq_len_kv)
((k_VKQ_0 % FATTN_KQ_STRIDE) == 0)
(0 <= k_VKQ_0)
(matrix_row_71$T1 >= 0)
(matrix_row_71$T1 < 16)
(matrix_col_71$T1 >= 0)
(matrix_col_71$T1 < 16)
((part_offset$T1 + ((matrix_col_71$T1 * KQS_PADDED) + matrix_row_71$T1)) == (part_offset$T2 + ((matrix_col_71$T2 * KQS_PADDED) + matrix_row_71$T2)))
((part_offset$T1 + ((matrix_col_71$T1 * KQS_PADDED) + matrix_row_71$T1)) >= 0)
(((threadIdx.y$T1 != threadIdx.y$T2) || (threadIdx.z$T1 != threadIdx.z$T2)) || ((threadIdx.x$T1 / 32) != (threadIdx.x$T2 / 32)))
```

Obligation #18: phase 8, array `dst`, `ordinary_write/S[2;3;4;5;7;8;9;10;11;12;13;14;15;16;18;19;21;22;23;24;25;26;27;28;29;30;31;32;33;34;35;36;37;38;39;40;41;42;43;44;45;46;47;48;49;50;51;52;53;54;55;56;57;58;59;60;61;62;63;64;65;66;67;68;69;71]` against `ordinary_write/S[2;3;4;5;7;8;9;10;11;12;13;14;15;16;18;19;21;22;23;24;25;26;27;28;29;30;31;32;33;34;35;36;37;38;39;40;41;42;43;44;45;46;47;48;49;50;51;52;53;54;55;56;57;58;59;60;61;62;63;64;65;66;67;68;69;71]`, `unsat(drf)`.

```text
(blockDim.x == 128)
(blockDim.y == 1)
(blockDim.z == 1)
((threadIdx.x$T1 != threadIdx.x$T2) || ((threadIdx.y$T1 != threadIdx.y$T2) || (threadIdx.z$T1 != threadIdx.z$T2)))
(D == 64)
(NCOLS == 16)
(NWARPS == 4)
(WARP_SIZE == 32)
(ic0 == (NCOLS * blockIdx.x))
(j$T1 == (j0$T1 + warp_id$T1))
(warp_id$T1 == (tid$T1 / WARP_SIZE))
(WARP_SIZE != 0)
(tid$T1 == threadIdx.x$T1)
(out$T1 == (((((sequence * params.seq_len_q) + ic0) + j$T1) * D) + i$T1))
(i$T1 == (i0 + lane_id$T1))
(lane_id$T1 == (tid$T1 % WARP_SIZE))
(sequence == blockIdx.z)
(NWARPS != 0)
(i0 < D)
((i0 % WARP_SIZE) == 0)
(0 <= i0)
(j0$T1 < NCOLS)
((j0$T1 % NWARPS) == 0)
(0 <= j0$T1)
((ic0 + j$T1) < params.seq_len_q)
(out$T1 == out$T2)
(out$T1 >= 0)
```

## 7. The llama.cpp / ggml investigation and the port documents

### 7.1 `documentation/ggml-cuda-alarm-investigation.md`

Scope (`:5-17`): the remaining `not_drf` results of a "31-kernel subgroup campaign" (`subgroup-semantic-uniformity-final-20260715`): 13 `not_drf` rows = 12 `topk_moe_cuda` specialisations (one SAT `ids` write/write obligation each) + 1 `mm_ids_helper<2>` specialisation (four SAT obligations). The note says it "records an investigation against an older prototype semantics" and states the current rule: "shuffle and reduction operations constrain collective participation but do not order shared-memory accesses" (`:26-32`).

Summary table of the note (`:36-41`), restated:

| Alarm set | Solver | Classification | Cause / required condition |
| --- | --- | --- | --- |
| 12 `topk_moe_cuda` `ids` write/write | SAT | true race when a biased selection score is NaN; false when all scores are non-NaN | sanitise `selection_wt` after adding the bias, or require non-NaN input |
| `mm_ids_helper` obligation 0, shared write/write | SAT | true race when one token selects the same expert more than once | require pairwise-distinct expert ids per token, or make duplicates race-free |
| `mm_ids_helper` obligation 1, shared write/read | SAT in the historical model only through an unresolved launch dimension | not discharged by a one-warp launch under current WarpDRF | add `__syncwarp()` or prove non-conflict |
| `mm_ids_helper` obligations 2 and 3, output write/write | SAT | false alarm | model the lane-uniform result of `warp_reduce_sum` |

Details per kernel:

**`topk_moe_cuda`** (source file `topk-moe.cu`, launch rows `topk_moe_280` ... `topk_moe_324` for `n_experts` in {1, 2, 4, 8, 16, 32, 64, 128, 256, 288, 512, 576}, `:54-69`).

- Subgroup sites: "the biased branch at `topk-moe.cu:185-187`"; every alarm is the write at `topk-moe.cu:228` (`:71-78`):

```cpp
if ((max_expert & (WARP_SIZE - 1)) == threadIdx.x) {
    ids[k] = max_expert;
}
```

- Why the tool alarms: it "preserves the writer guard but does not model the value relation established by the XOR argmax reduction. It therefore allows `max_expert$T1` and `max_expert$T2` to differ independently." (`:80-82`)
- Concrete true counterexample (`:86-117`): launch `blockDim = (32, 4, 1)`, `blockIdx = (0,0,0)`, `threadIdx.y = 0`, `n_rows >= 1`, `n_expert_used >= 1`, `k = 0`, `has_bias = true`; `selection_wt[expert 0] = NaN`, `selection_wt[expert 1] = 1.0`, others `0.0`, invalid lanes `-infinity`. NaN comparisons are false, so lane 0 keeps `(NaN, expert 0)` while the other lanes reduce to expert 1; lanes 0 and 1 both pass the writer guard and both write `ids[0]` with values 0 and 1.
- Source facts cited: NaNs in `wt` are sanitised at lines 123-133, but the biased path computes `selection_wt = wt + bias` at lines 139-149 without sanitising (`:119-122`).
- Proof sketch under a non-NaN guard (`:128-165`): a strict total order on `(score, expert)` pairs; per-lane argmax; "Each XOR step combines two candidate sets using the same total-order maximum. Maximum under a total order is associative, commutative, and idempotent. After masks `16, 8, 4, 2, 1`, every lane therefore holds the same global pair `(score, E)`"; exactly one lane has `threadIdx.x = E mod 32`, so exactly one lane writes `ids[k]`; induction over `k` because the selected lane resets its private candidate to `-infinity`.

**`mm_ids_helper<2>`** (source file `mmid.cu`). Production launch (`:171-183`): `gridDim.x = n_experts`, `blockDim.x = device physical warp size`; for the campaign target `blockDim = (32,1,1)`, `subgroup_size = 32`. The extracted goal kept `blockDim.x = @Launch6` with only `@Launch6 > 0` (`:185-187`).

- Obligation 0, shared write/write at `mmid.cu:88` (`:191-196`):

```cpp
store[it_compact + it_compact_add_lower] =
    mm_ids_helper_store(it, iex_used);
```

  True race for input `n_experts = 2`, `n_tokens = 1`, `n_expert_used = 2`, `ids for token 0 = [0, 0]`: lanes 0 and 1 both write `store[0]` (values 0 and 4194304) (`:198-217`). Excluded when expert ids are pairwise distinct per token, which the usual producer `ggml_argsort_top_k` provides but the public `ggml_mul_mat_id` checks (`ggml.c:3300-3323`) do not require (`:219-226`). Under uniqueness the write indices are injective because `it_compact_add_lower` "is the number of earlier token groups that use the current expert" (a prefix rank) and `it_compact` advances by the number of active groups per loop chunk (`:228-236`).

- Obligation 1, shared write (line 88) / read (lines 97-98) (`:240-246`):

```cpp
for (int itc = threadIdx.x; itc < it_compact; itc += warp_size) {
    const mm_ids_helper_store store_it = store[itc];
}
```

  The historical obligation contained `threadIdx.x$T1 / 32 != threadIdx.x$T2 / 32` because shuffles/reductions were treated as ordering boundaries; with `@Launch6` unresolved Z3 "could invent a block larger than one warp" (`:248-258`). Current reading: the one-warp launch "establishes the physical participation scope, but it does not turn a shuffle or reduction into a memory barrier. Current WarpDRF therefore retains the shared write/read candidate unless an explicit ordering operation or a non-conflict argument discharges it." (`:260-270`)

- Obligations 2 and 3, output write/write (`:282-316`):

```cpp
ids_src1[nex_prev + itc] = ...;
ids_dst [nex_prev + itc] = ...;
```

  False alarms: the tool "treats the result of `warp_reduce_sum<warp_size>(nex_prev)` as unrelated per-thread symbolic values", so goals have independent `nex_prev$T1` and `nex_prev$T2`. With the same reduced value `N` in every lane the indices are `N + lane + q * W` and reducing modulo `W` gives `lane_1 = lane_2`.

**`group_norm_f32@norm_300`** (`:346-358`): the `block_reduce` helper "writes `s_sum[1]` from lane 32 at `common.cuh:629` and reads `s_sum[1]` from lane 1 at `common.cuh:634`, with `group_size = 1024`". The production command reports the same `racy` verdict and counterexample with and without `--subgroup-size 32`; it is a cross-warp race that belongs to the ordinary analysis, and it is used as a regression that subgroup routing must not replace the full-program ordinary lowering.

Validation evidence in the note (`:318-344`): a lane-level simulator reproduced the NaN counterexample for all 12 expert counts and found one writer in 12,000 randomised non-NaN runs; for `mm_ids_helper<2>` it reproduced the duplicate-id collision and found no collision in 18,144 random unique-id chunks. "The algebraic total-order argument above is the proof; the randomized run is only a regression check."

Follow-ups listed (`:360-375`): preserve the exact launch relation `blockDim.x = physical_warp_size = subgroup_size`; add guarded value summaries for full-subgroup argmax and reduction helpers; sanitise post-bias scores; define the `mm_ids_helper` input contract; use `__syncwarp()` for the shared-memory handoff.

External reference cited by the note (`:377-384`): CUDA C++ Programming Guide 13.0.1, sections "warp-shuffle-functions" and "warp-synchronization-function".

### 7.2 `documentation/upstream-port-verification.md` and `.json` (2026-09-11, first port)

- Ports `integration/subgroup-upstream-20260713` (`fc82f860`) onto upstream `main` (`24a363fc`) (`:6-10`).
- Semantics kept: "Retain per-site subgroup memory events. Loop-aware barrier alignment supplements these events; shuffles do not order memory. No new matrix memory checker was added." (`:23-25`)
- CLI behaviour changes: kernel-scoped assumptions use `--assume 'kernel=NAME: CONDITION'`; binder-scoped assumptions are rejected for subgroup kernels; `--stop-at` and Python/Z3 export are rejected for subgroup kernels (`:27-31`).
- llama.cpp replay of 479 archived manifest entries, 8 workers, 60 s per entry (`:76-99`):

| Outcome | Entries |
| --- | ---: |
| Ordinary DRF / racy | 69 / 35 |
| Ordinary zero-access / vacuous | 27 / 1 |
| Subgroup: memory pass, participation pass | 45 |
| Subgroup: memory alarm, participation pass | 15 |
| Rejected: unnamed region / undefined kernel | 39 / 4 |
| Missing archived kernel name | 131 |
| Invalid assumption | 1 |
| Subgroup extraction/control error | 10 |
| Timeout | 102 |
| Total | 479 |

- Of the 98 formerly warp-routed entries, 60 were conclusive (45 pass both, 15 memory alarm only) and all 60 agreed with the archive; the other 38 were 17 unnamed-region rejections, 2 undefined-kernel rejections, 1 invalid assumption (references `warp_size`, unbound for `gated_delta_net_cuda@gated_delta_net_192`), 18 timeouts (`:102-108`).
- "A missing kernel, rejected kernel, zero-access result, or vacuous result is not a DRF pass." (`:84-85`) Two softmax kernels were "rejected for nonuniform breaks after helper expansion" (`:115-116`).
- `group_norm_f32@norm_297` passes both checks; `group_norm_f32@norm_300` keeps its memory alarm and passes participation (`:120-123`).
- JSON outcome labels show the triple format used in the campaign: `"warp/drf/drf/drf": 45`, `"warp/not_drf/drf/not_drf": 15` (`upstream-port-verification.json:154-155`), i.e. `mem_drf/subgroup_uniformity/drf_full`.

### 7.3 `documentation/upstream-parity-recovery.md` (2026-09-11, supersedes 7.2)

- Component-verdict parity recovered for all 98 previously warp-analysed entries and for the 95-entry "paper subset": 98/98 and 95/95 conclusive and matching (`:13-16`).
- Split: 98 entries = 68 pass both, 29 memory alarm only, 1 both alarms; paper subset = 65, 29, 1. The extra three entries are RMS-normalisation launches that pass both (`:18-21`).
- Repairs that correspond to the five added fixtures (`:43-67`, `:110-113`): helper-memory completeness (`racy-subgroup-template-helper.cu`), overlapping anonymous-union members sharing a backing allocation (`racy-subgroup-anonymous-union.cu`), record casts (`drf-subgroup-record-cast.cu`), exact-size `memcpy` between private scalars lowered as an unknown scalar value (`drf-subgroup-private-memcpy.cu`), and the fast-division early-return guard (`drf-subgroup-guarded-fastdiv.cu`; "With the guard retained, `quantize_q8_1@quantize_571` again passes both components").
- "No matrix-memory feature or blanket exemption for unknown calls was added." (`:69`)
- Full 479-entry replay after recovery: 85 ordinary DRF, 37 ordinary race, 31 zero-access, 1 vacuous, 198 missing selectors, 7 unnamed-region rejections, 10 errors, 11 timeouts; 99 subgroup results = 68 pass both, 30 memory alarm only, 1 both (the additional subgroup-routed entry is `reduce_rows_f32`) (`:85-92`).

### 7.4 Cross-reference to the WarpDRF paper

`2610.07541v2.pdf` ("WarpDRF: The Unwritten Contract of GPU Warp Programming", arXiv:2610.07541v2), Section 5.2, pp. 11-12, extracted with `pdftotext`:

- "At commit 42fc243, llama.cpp contains 479 CUDA kernels across 64 source files. In this experiment we only consider the 95 kernels (out of 479) that use at least one warp primitive ... once per kernel with a timeout of 60 seconds." (p. 11) This matches the 479-entry manifest and the 95-entry paper subset of 7.2/7.3.
- Table 4 (p. 12): memory pass and participation pass 65 (68.4%); memory fail and participation pass 29 (30.5%); memory fail and participation fail 1 (1.1%); memory pass and participation fail 0. Matches "65, 29, and one" in `upstream-parity-recovery.md:19-20`.
- Table 5 (p. 12), 70 alarms = 67 memory + 3 participation:
  see Table 5 of the paper for the cause categories with their conditions, alarm counts and outcomes.
- Findings (p. 12): 65 of 95 automatically WarpDRF; of the remaining 30, 18 are buggy and 12 have only false-positive or caller-discharged alarms; 77 (81.1%) satisfy both conditions; buggy kernels: MoE selection 12, MMVF partial accumulation 4, ID compaction 1, shared reduction-buffer reuse 1. The ID shared-memory handoff was reported as issue #28376 and fixed by merged upstream PR #28475, which adds a warp barrier before the shared-array reads.
- Mapping to 7.1: "MoE post-bias NaN" = `topk_moe_cuda`; "Duplicate-ID collision", "ID shared-memory handoff", "ID output indexing" = `mm_ids_helper` obligations 0, 1, and 2-3; "Shared reduction-buffer reuse" matches the `group_norm_f32@norm_300` `block_reduce` description (my reading; the note does not use the paper's category names).
- Figure 1 (p. 2) abstracts `mm_ids_helper` to: a warp-divergent `if (cond) shared[i] = ...;`, then `shfl_sync(...)`, then `... = shared[j];`, "executed by one warp per block". This is the same shape as fixture (e).

## 8. Typical shape of real-world warp kernels, as far as these documents show it

Everything here is taken from `result.txt`, the investigation note, the port notes, and the unit-test fixtures that were written to mirror real kernels.

### 8.1 Launch shapes and thread decomposition

| Kernel family | Launch facts | Evidence |
| --- | --- | --- |
| `flash_attn_ext_f16` WMMA (`d64`, `ncols16`) | `blockDim = (128,1,1)`; `WG_SIZE == NWARPS * WARP_SIZE`, `NWARPS == 4`, `WARP_SIZE == 32`; `tid = threadIdx.x`, `warp_id = tid / WARP_SIZE`, `lane_id = tid % WARP_SIZE`; `ic0 = NCOLS * blockIdx.x`, `sequence = blockIdx.z` | `result.txt` goals |
| `mm_ids_helper<2>` | `gridDim.x = n_experts`, `blockDim = (32,1,1)` = exactly one warp per block | investigation note `:171-183` |
| `topk_moe_cuda` | "the normal launch" `blockDim = (32, 4, 1)`; the counterexample fixes `blockIdx = (0,0,0)` and `threadIdx.y = 0` | investigation note `:86-96` |
| `solve_tri_f32_fast<64, 32>` / `<64, 16>` | `blockDim = (32, 32, 1)` / `(32, 16, 1)` (`blockDim.y = k_template`), `n_template = 64`; requires the subgroup route with subgroup size 32; grid symbolic | `drf/test/test_launch_contract.ml:335-399`, `:495-521` |
| `gated_linear_attn_f32<64>` / `<128>` (rows L072/L073) | `blockDim = (64,1,1)` / `(128,1,1)`; `HEAD_SIZE == 64`; `C / H == 64`; `B, T, C, H > 0`; `gridDim.x == B * H`; ordinary route | `drf/test/test_launch_contract.ml:61-109` |
| `rwkv_wkv_f32<CUDA_WKV_BLOCK_SIZE>` and `rwkv_wkv7_f32<...>` (rows L143-L146) | `blockDim = (64,1,1)` or `(128,1,1)`; `block_size == 64/128`; `C / H == block_size`; `gridDim.x == B * H` | `drf/test/test_launch_contract.ml:111-237` |
| element-wise templates (`op_clamp_kernel<T>`, `fill_kernel<T>`, `swiglu_oai_kernel<T>`, ...) | `blockDim = (256,1,1)`; `k > 0`; `gridDim.x > 0` symbolic; finite type domain `T in {half, float}` | `drf/test/test_launch_contract.ml:530-794` |
| `group_norm_f32` | `group_size = 1024` for the alarming launch `norm_300` | investigation note `:348-351` |

Entry naming in the campaign: `<kernel>@<file-stem>_<launch line>` (for example `group_norm_f32@norm_300`, `quantize_q8_1@quantize_571`, `gated_delta_net_cuda@gated_delta_net_192`); each launch site and template specialisation is a separate entry, which is how 12 `topk_moe` rows arise.

### 8.2 Loop structure

- Strided ownership over the whole block: `(j - tid) % WG_SIZE == 0 && tid <= j && j < NCOLS`, i.e. `for (j = tid; j < NCOLS; j += WG_SIZE)` (`result.txt` obligations 0-2); in `mm_ids_helper`, `for (int itc = threadIdx.x; itc < it_compact; itc += warp_size)`.
- Warp-row by lane-column double loops: `0 <= j0 < NCOLS && j0 % NWARPS == 0`, `j = j0 + warp_id` (each warp owns a row per step) and `0 <= i0 < D && i0 % WARP_SIZE == 0`, `i = i0 + lane_id` (each lane owns a column per step) (`result.txt` obligations 3, 13, 14, 16-18); likewise `0 <= k0 < FATTN_KQ_STRIDE && k0 % WARP_SIZE == 0`, `k = k0 + lane_id` (obligations 5-7).
- An outer block-uniform loop over input chunks: `0 <= k_VKQ_0 < params.seq_len_kv && k_VKQ_0 % FATTN_KQ_STRIDE == 0`. Its variable is shared by both tasks. The obligations in workgroup phases 3, 4, 6 and 7 carry these facts; those in phases 0, 1 and 8 do not.
- In `result.txt`, `i0` and `k_VKQ_0` are unsuffixed (one value for both tasks) while `j0`, `k0`, `k1`, `j`, `i`, `k` are per task.
- Lane-vector loops with a component stride: `lane == tid % 32`, `(elem_base - lane*4) % (32*4) == 0`, `lane*4 <= elem_base < HEAD_DIM_V` (= 64), access `vector_buffer[row_base + elem_base + component]` (`drf/test/test_subgroup_solver.ml:208-268`).
- Row ownership by subgroup: `subgroup_id == threadIdx.x / 32`, `(row_idx - subgroup_id) % 2 == 0`, `subgroup_id <= row_idx < 16` (`drf/test/test_subgroup_solver.ml:154-164`).
- Top-k selection loop: per iteration, a per-lane local argmax, an XOR-shuffle reduction "after masks `16, 8, 4, 2, 1`", then a single-writer guard `(max_expert & (WARP_SIZE - 1)) == threadIdx.x` (investigation note `:71-78`, `:143-149`).
- Shared-memory handoff: a guarded per-lane write to a shared array, then a collective, then every lane reads the shared array in a strided loop (`mm_ids_helper`, note `:189-246`; paper Figure 1).
- Halving reduction in shared memory with offsets 16, 8, 4, 2, 1 (`drf-warp.cu`, `racy-warp.cu`, `racy-reduce.cu`, `drf-warp-synch-reduce.cu`).
- Single writer per warp: `lane_id == 0` guards the writes to `KQ_rowsum[j]` and `KQ_max[j]` (`result.txt` obligations 8-12).
- Aligned early exit: `i0 = blockIdx.x*blockDim.x + threadIdx.x; if (i0 >= n) return;` before a warp primitive, uniform only when `n` is a multiple of the warp width (`drf/test/test_subgroup_uniformity.ml:147-164`, `:217-249`).
- Stride loop with a half-vector cast: `for (y = threadIdx.x*2; y < 1024; y += blockDim.x*2) src[y / 2] = ...` (`examples/drf/drf-loop-stride-half-cast.cu`, comment: "mirrors a per-warp half-vector pattern").

### 8.3 Index-arithmetic forms

- `threadIdx.x`; `blockIdx.x*blockDim.x + threadIdx.x`.
- `tid / WARP_SIZE`, `tid % WARP_SIZE` (`result.txt`), `x & (WARP_SIZE - 1)` (investigation note `:74-78`), `tid & 31` (`examples/nbd/prod-cons-buggy.cu:47`, a synthetic named-barrier example).
- Flattened two-level indices with a padded constant stride: `j * KQS_PADDED + i` with `KQS_PADDED == 8 + FATTN_KQ_STRIDE == 264`; `j * D_PADDED + i` with `D_PADDED == 8 + D == 72`; output `((sequence * params.seq_len_q + ic0 + j) * D) + i` guarded by `ic0 + j < params.seq_len_q`.
- Matrix-tile footprints: `offset + matrix_col * KQS_PADDED + matrix_row` with `0 <= matrix_row, matrix_col < 16`, `offset = k1 + FRAG_M * warp_id` or `FRAG_M * warp_id`, `FRAG_M == 16`, `KQ_STRIDE_TC == NWARPS * FRAG_M`.
- Row-major over a 2-D block: `threadIdx.x * 32 + threadIdx.y`, injective only under `blockDim.y <= 32`; the test shows `solver=sat(racy)` without the guard `K <= 32` and `solver=unsat(drf)` with it (`drf/test/test_subgroup_solver.ml:739-786`).
- Compaction through collective results: `it_compact + it_compact_add_lower` (prefix rank), `nex_prev + itc` with `nex_prev` a `warp_reduce_sum` result.
- Fast division: `(__umulhi(blockIdx.x, divisor.x) + blockIdx.x) >> divisor.y`, then `index % 32 > 0` early return and `out[index / 32]` (`drf-subgroup-guarded-fastdiv.cu`); `__umulhi` is an uninterpreted pure function with a 32-bit unsigned range, which gives two threads equal results for equal arguments (`protocols/lib/functions.ml:187-198`).
- Flat `row * N + col` delinearised to `[row; col]` with the bound `0 <= col < N` attached as a condition under `--assume-delin` (`drf/test/test_subgroup_delinearize.ml:25-58`).
- Reinterpreting views: `(Entry *)bytes` over `__shared__ char bytes[128]`, anonymous unions (`half2 pair` over `short fields[2]`, `int word` over `char bytes[4]`).

### 8.4 Launch and input assumptions the verdicts needed

1. Exact block dimensions, often all three, and the relation between `blockDim.x` and the warp width (one warp, or `NWARPS * 32`). Leaving `blockDim.x` as an unresolved launch symbol produced a spurious cross-warp witness for `mm_ids_helper` (note `:185-187`, `:254-258`).
2. An explicit subgroup width and the x-contiguous mapping: "Do not infer that width from a source variable named `WARP_SIZE`" (`inference/README.md:73-74`); a source `WARP_SIZE = 16` under configured width 32 is non-uniform (`drf/test/test_subgroup_uniformity.ml:616-620`).
3. Template arguments as integer facts (`HEAD_SIZE`, `block_size`, `n_template`, `k_template`, `D`, `NCOLS`), and constant chains such as `NUM_SUBGROUPS == WG_SIZE / WARP_SIZE` that must be folded before solving (`drf/test/test_subgroup_solver.ml:717-737`).
4. Shape relations and positivity from the host: `C / H == HEAD_SIZE`, `gridDim.x == B * H`, `B, T, C, H > 0`, `K <= 32`, `n % 32 == 0`.
5. Caller/input contracts that are not visible in the kernel: non-NaN selection scores, pairwise-distinct expert ids, a unique owner per compact output row (MXFP4/Q8 scatter), non-overlapping result and state regions (SSM) (note `:128-165`, `:219-236`; paper p. 12).
6. Value relations for collectives: a full-warp reduction returns the same value in every lane; an argmax reduction leaves the same winner in every lane.

## 10. Factual consequences for a Verus port

1. A model with four primitives covers every checked-in subgroup CLI fixture: `__syncthreads`, `__syncwarp` (full mask), `__shfl_sync` used as a lane-0 broadcast, and `warp_reduce_sum` as an opaque full-warp reduction.
2. Every positive subgroup verdict is relative to a launch: subgroup size 32, x-contiguous mapping, `blockDim = (32,1,1)`. The same kernel with two warps per block is expected `not_drf` for the syncwarp-ordered shape (IR test 8). Real kernels additionally need template constants, shape relations, and caller contracts as preconditions (section 8.4).
3. Ordering comes from two phase components only (block-barrier count; list of warp-barrier sites passed) and from nothing else. The two racy subgroup fixtures are races solely because a collective between the accesses gives no ordering.
4. Participation is a two-thread relational property over control conditions ("same subgroup implies same branch decision"), checked structurally first and by SMT second; failure is reported as `undefined_behavior`, separately from memory. Partial masks and thread-dependent `break`/`continue`/`goto` before a primitive are outside the supported fragment and are rejected, not verified.
5. Real-kernel memory obligations are integer arithmetic with `/` and `%` by launch constants: strided-loop membership `(j - tid) % W == 0 && tid <= j < N`, `lane = tid % 32`, `warp = tid / 32`, flattened `j * STRIDE + i`. In `result.txt` all 19 are `unsat` with the block dimensions and template constants pinned inside each goal.
6. The confirmed and input-conditional llama.cpp findings depend on input contracts (non-NaN scores, distinct ids) and on one missing `__syncwarp()`; the fix that upstream merged was adding that barrier.
7. Barriers inside loops are handled by a different mechanism (Faial's loop alignment) from straight-line barriers (static site ids).
8. There is no Rust or Verus source anywhere in the corpus; each fixture is a CUDA C++ file that needs a Clang-based translator. A Verus benchmark would be a re-encoding, not a port of existing inputs.
9. WMMA load/store tiles currently contribute participation sites but no memory obligations.

## Appendix A. Remaining warp-related fixtures (verbatim)

**`faial-subgroup/examples/drf/racy-subgroup-template-helper.cu`** (187 bytes, 10 newline characters, sha256 `4e660def11858cf28c741b953fe9bc0f9115a24c99dec4c5d688af94eb528298`)

```c
template<int N>
__device__ void write_helper(int *out) {
    out[0] = threadIdx.x + N;
}

template<int N>
__global__ void kernel(int *out) {
    write_helper<8>(out);
    __syncwarp();
}
```

**`faial-subgroup/examples/drf/racy-subgroup-anonymous-union.cu`** (280 bytes, 14 newline characters, sha256 `ab3922bb22bf4a6c55307580da2196124082a06e34d1bf400ef22e76b6c38a43`)

```c
struct Entry {
    union {
        int word;
        char bytes[4];
    };
};

__global__ void kernel(int *out) {
    __shared__ Entry entries[32];
    entries[threadIdx.x].word = threadIdx.x;
    int value = entries[0].bytes[0];
    __syncwarp();
    out[threadIdx.x] = value;
}
```

**`faial-subgroup/examples/drf/drf-subgroup-record-cast.cu`** (259 bytes, 10 newline characters, sha256 `bc1b99649666a22b724ac16b09e8d9adf86e45c8c5c71b126136255a2e27ba3c`)

```c
struct Entry { int word; };

__global__ void kernel(int *out) {
    __shared__ char bytes[128];
    Entry *entries = (Entry *)bytes;
    entries[threadIdx.x].word = threadIdx.x;
    __syncthreads();
    out[threadIdx.x] = entries[0].word;
    __syncwarp();
}
```

**`faial-subgroup/examples/drf/drf-subgroup-private-memcpy.cu`** (195 bytes, 9 newline characters, sha256 `50e284e8afa08fa0d4d7fbc6f9abd0960d6f20f5953c44fe8e01c3f196e3e4c8`)

```c
#include <string.h>

__global__ void kernel(float *out) {
    int bits = threadIdx.x;
    float value;
    memcpy(&value, &bits, sizeof(float));
    __syncwarp();
    out[threadIdx.x] = value;
}
```

**`faial-subgroup/examples/drf/drf-subgroup-guarded-fastdiv.cu`** (397 bytes, 18 newline characters, sha256 `c1a1bed10a3eb5179e0c60e75aa82db31ce94c9dfcae58d9b0f30b0bfc521d3d`)

```c
#include <cuda_fp16.h>

struct Entry {
    union {
        half2 pair;
        short fields[2];
    };
};

__global__ void kernel(Entry *out, uint3 divisor) {
    __syncwarp();
    unsigned row = (__umulhi(blockIdx.x, divisor.x) + blockIdx.x) >> divisor.y;
    unsigned index = row * 64 + threadIdx.x;
    if (index % 32 > 0) {
        return;
    }
    out[index / 32].pair = make_half2(1, 2);
}
```

**`faial-subgroup/examples/drf/racy-reduce.cu`** (376 bytes, 15 newline characters, sha256 `77d10db1f12b4f422d997f38845bbf29eb1874041efaa0df0dca22d05a1a9b60`)

```c
//pass
// --blockDim=32
// This example is only DRF in the presence of synchronous warps, otherwise
// this would be racy.
__global__
void saxpy_racy(int n, float a, float *shmem, float *y)
{
  unsigned tid = threadIdx.x;
  shmem[tid] += shmem[tid+16];
  shmem[tid] += shmem[tid+8];
  shmem[tid] += shmem[tid+4];
  shmem[tid] += shmem[tid+2];
  shmem[tid] += shmem[tid+1];
}

```

**`faial-subgroup/examples/drf/drf-warp-synch-reduce.cu`** (690 bytes, 16 newline characters, sha256 `46d00ad4f071618cc372ef3f8710134d925515111a2f665088cc539ec5689a23`)

```c
// Pre-Volta warp-synchronous halving reduction on a single warp.
// Without explicit __syncwarp() between halving steps this kernel
// has same-warp data races on sdata under post-Volta independent
// thread scheduling, and is DRF only under the lockstep semantics
// asserted by --assume-warp-synch.
__global__ void k(float *out) {
  __shared__ volatile float sdata[32];
  int tid = threadIdx.x;
  sdata[tid] = tid;
  if (tid < 16) sdata[tid] += sdata[tid + 16];
  if (tid <  8) sdata[tid] += sdata[tid +  8];
  if (tid <  4) sdata[tid] += sdata[tid +  4];
  if (tid <  2) sdata[tid] += sdata[tid +  2];
  if (tid <  1) sdata[tid] += sdata[tid +  1];
  if (tid == 0) out[0] = sdata[0];
}
```

**`faial-subgroup/examples/drf/racy-cross-warp.cu`** (453 bytes, 11 newline characters, sha256 `e7f51ed5ccbea6925da292e4d05ab78e3efd0094c3a88f1a2308a611be4e0cd0`)

```c
// Cross-warp data race on shared memory. Two warps in the same block
// write into sdata[tid / 32] = sdata[0] / sdata[1]; thread 31 and
// thread 32 land in the same cell and belong to different warps, so
// the implicit pre-Volta same-warp barrier does not order them.
// --assume-warp-synch must NOT mask this race.
__global__ void k(float *out) {
  __shared__ float sdata[2];
  int tid = threadIdx.x;
  sdata[tid / 32] = tid;
  out[0] = sdata[0];
}
```

**`faial-subgroup/examples/drf/drf-read-congruence.cu`** (789 bytes, 15 newline characters, sha256 `52e3f38e3909c248bd28de886c5c23d88898f867d8d8d4485941a492ce5e6f0d`)

```c
// Two loads of one array agree when their indices agree, the equality
// axiom that comes with modelling a read as an uninterpreted function.
// Under --block-dim=32 every thread's [t / 32] is 0, so both threads
// of a race witness load the same cell of A and share a base; the
// write index [base + t] then separates them by [t] alone and the
// kernel is race free. The two indices reach the solver as distinct
// terms, one per thread, so nothing but the equality axiom relates the
// two loads. Under --block-dim=64 the witness can straddle two warps,
// whose bases are unrelated, and one base can undercut the other by
// exactly the thread-id gap, so the write collides.
__global__ void k(int *A, int *out) {
  int t = threadIdx.x;
  int base = A[t / 32];
  out[base + t] = t;
}
```

**`faial-subgroup/examples/drf/drf-popcll-range.cu`** (165 bytes, 6 newline characters, sha256 `03afb4cf3bc69fc83e1be9ac9a2efae93d6bd9f09342e02616177d6a67c82403`)

```c
// The third 64-bit entry, sharing racy-clzll-range.cu as its
// companion.
__global__ void k(int *out) {
  int t = threadIdx.x;
  out[t * 128 + __popcll(t)] = t;
}
```

**`faial-subgroup/examples/drf/drf-loop-stride-half-cast.cu`** (1661 bytes, 33 newline characters, sha256 `ce2dc562585dc99bff1ef5f93f9e0d0ebe861a0eec28ed74f2c7da1375d7adf6`)

```c
// Regression fixture for the loop-normalization pass in
// [Drf.Flatacc.from_loc_split] / [Drf.Unsynced.normalize_loops] /
// [Protocols.Range.normalize]. The kernel shape mirrors a
// per-warp half-vector pattern: each thread starts at
// [y = threadIdx.x * 2], iterates with stride [blockDim.x * 2],
// and writes to [src[y / 2]] (the [/ 2] models a [(half2*)src]
// cast's [>> 1] address arithmetic, which appears in the
// post-[__assume] IR as integer division by two). With
// [blockDim.x] pinned at 64, the per-iteration index for thread
// [t] at iteration [k] is [(2*t + 128*k) / 2 = t + 64*k]; for
// any pair [t1 != t2] in [[0, 64)] the indices differ by [t1 -
// t2], so the kernel is DRF.
//
// Pre-normalization the stride [blockDim.x * 2] reduces to
// [Num 128] under [--assume-dims] and [Range.to_cond]'s [Plus n]
// arm emits [(y - 2*threadIdx.x) % 128 == 0]; combined with the
// access's [/ 2] the race goal mixes integer modulo with integer
// division over symbolic operands, which lands on Z3's
// non-linear-int tactic and does not return inside the standard
// per-query timeout. Post-normalization the loop binder becomes
// a fresh quotient [q] over [[0, ...]] step 1, the original
// iteration variable is substituted by [2*threadIdx.x + 128*q],
// and the modulo constraint disappears from the SMT query; the
// race goal is linear in [(t, q)] and decides quickly.

__global__ void k(float *src) {
  __assume(blockDim.x == 64 && blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.x == 1 && gridDim.y == 1 && gridDim.z == 1);
  int y = threadIdx.x * 2;
  for (; y < 1024; y = y + blockDim.x * 2) {
    src[y / 2] = 1.0f;
  }
}
```

## Appendix B. Other small fixtures referenced above (verbatim)

**`faial-subgroup/examples/drf/drf-assume.cu`** (563 bytes, 12 newline characters, sha256 `ea41067f6e77777882de6ebd559c1b02d6aa801440f5fa0721a369ace8774d22`)

```c
// Same kernel as drf-saxpy.cu, but with the in-source __assume() calls
// removed. Under --all-dims/--all-levels (which lets blockDim and gridDim
// range over 3D shapes), this is racy: two threads with the same
// threadIdx.x but different threadIdx.y or threadIdx.z compute the same
// `i` and race on y[i]. Inject the constraints with --assume from the
// command line, instead of writing __assume() in the source.
__global__
void saxpy(int n, float a, float *x, float *y)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) y[i] = a*x[i] + y[i];
}
```

**`faial-subgroup/examples/barrier_div/convergent-if.cu`** (299 bytes, 12 newline characters, sha256 `77910fbf3f38527b4e50086ddad3fec00a1639f1828083ebbbf9f147ceba2386`)

```c
// expected: no missing-participant errors.
//
// Both branches of the conditional reach the same lexical __syncthreads,
// so the cohorts merge into a full warp before firing.

__global__ void k() {
    if (threadIdx.x < 17) {
        __syncthreads();
    } else {
        __syncthreads();
    }
}
```

**`faial-subgroup/examples/barrier_div/loop-tid-bound.cu`** (327 bytes, 11 newline characters, sha256 `e4ade4a4f0884e71034934df2d5f35629b748957e5dfbf77e4cf2079aeb431a0`)

```c
// expected: missing participants.
//
// Loop bound depends on threadIdx.x. At iteration 0, only threads with
// tid > 0 are still in the loop (31 of 32) — the cohort never matches
// the full block. At iteration 1, 30; etc.

__global__ void k() {
    for (int i = 0; i < threadIdx.x; i++) {
        __syncthreads();
    }
}
```

**`faial-subgroup/examples/barrier_div/loop-uniform.cu`** (328 bytes, 11 newline characters, sha256 `148d098246f181139b89092ce757ad028d3156a94ef78bddd8d189c6d88bf36c`)

```c
// expected: no missing-participant errors.
//
// Barrier inside a loop with a uniform bound. Each iteration fires
// independently; rule L's symbolic-iteration check passes because the
// cohort is the full warp at every iteration.

__global__ void k(int K) {
    for (int i = 0; i < K; i++) {
        __syncthreads();
    }
}
```

**`faial-subgroup/examples/drf/drf-loop-sync-assume.cu`** (725 bytes, 18 newline characters, sha256 `e19aefc7f9e9448437be9bbdc02dddbe31b8b6850eada7c51df711fe41d1e60b`)

```c
// Barrier-crossing counterpart of the simpler loop example. The
// __syncthreads() splits the loop body into two phases and the racing write
// lands in the phase after the barrier. The in-source __assume(i ==
// threadIdx.x) is applied as a loop invariant to every phase, including the
// post-barrier one (the loop is aligned, so its first iteration is peeled;
// the invariant follows the peeling), pinning i to the thread's own
// threadIdx.x: a colliding pair would share a thread id, so the write is
// race-free. Dropping the __assume makes it racy.
__global__
void k(int n)
{
  __shared__ int A[256];
  for (int i = 0; i < n; i++) {
    __assume(i == threadIdx.x);
    __syncthreads();
    A[i] = threadIdx.x;
  }
}
```

**`faial-subgroup/examples/drf/racy-loop-sync-assume.cu`** (424 bytes, 13 newline characters, sha256 `9a13b3be8800236483b6da82e5f3ace5577eafdfa28b4082545a8dae4253ae20`)

```c
// Baseline for drf-loop-sync-assume.cu. The __syncthreads() splits the
// loop body into two phases; the racing write sits in the phase after the
// barrier. Every thread writes A[i] with its own threadIdx.x, so two
// threads collide on the same cell with different values: a data race.
__global__
void k(int n)
{
  __shared__ int A[256];
  for (int i = 0; i < n; i++) {
    __syncthreads();
    A[i] = threadIdx.x;
  }
}
```

Expected results for Appendix B: `drf-assume.cu` exit 1 with `--all-dims --all-levels`, exit 0 with the two `--assume` facts added (`examples/drf/test.ml:29-42`); `convergent-if.cu` `well-sync` 0, `barrier-div` 1, `missing-participants` 1, and `faial-sync-sym` 0 (`examples/barrier_div/test.ml:63-65`, `:136`); `loop-tid-bound.cu` 0 / 1 / 1 (`:89-91`); `loop-uniform.cu` 0 / 0 / 0 (`:34-36`); `drf-loop-sync-assume.cu` exit 0 and `racy-loop-sync-assume.cu` exit 1 (`examples/drf/test.ml:56-57`).

## Appendix C. Evidence index for the claims in sections 2-4

| Claim | Evidence |
| --- | --- |
| Test tuple format and comparison | `examples/drf/test.ml:5-6`, `:1861-1876` |
| Exit 1 on any unsafe/rejected kernel | `drf/bin/tui.ml:329-348` |
| Exit 0 on a subgroup kernel means all three verdicts are `drf` | `drf/bin/tui.ml:185-198`; `drf/bin/analysis.ml:24-36`; `drf/lib/subgroup_uniformity.ml:89-92` |
| Collectives and matrix operations do not advance the memory phase | `drf/lib/memory_event.ml:236-241`; `inference/lib/subgroup_source.ml:1774`, `:1998-2003`; asserted in `inference/test/test_subgroup_source.ml:1011-1016` and `drf/test/test_memory_event.ml:341-344` |
| That rule changed on 2026-09-11 | `git show fc82f860` (removes `enter_subgroup_phase site` after `Subgroup_collective` and `Matrix_collective`) |
| Different subgroup-phase keys add "not same subgroup" | `drf/lib/memory_event.ml:609-621`; `drf/test/test_subgroup_obligation.ml:247-260`, `:546-618` |
| Repeating memory-ordering barrier falls back to the loop protocol | `drf/lib/memory_event.ml:269-285`; `drf/bin/app.ml:1074-1089`; `drf/test/test_subgroup_solver.ml:815-867` |
| A passing loop protocol cannot clear a per-site alarm | `drf/test/test_subgroup_solver.ml:869-881` |
| Recognised primitive names | `inference/lib/subgroup_source.ml:1848-1861`, `:2094-2096`; `inference/lib/d_lang.ml:1244-1249`; `inference/README.md:76-81` |
| Full-mask requirement | `inference/lib/subgroup_source.ml:1776-1781`; `inference/test/test_subgroup_source.ml:1024-1044` |
| CLI uses the semantic uniformity prover | `drf/bin/app.ml:1101-1111` |
| Defaults `blockDim=(1024,1,1)`, `gridDim=(1,1,1)` | `protocols/lib/gv_parser.ml:10-11` |

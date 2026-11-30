# faial-subgroup: DRF checker and WarpDRF subgroup extension (solver side)

Area: `drf/lib`, `drf/bin`, `drf/genie`, `drf/test`, `documentation/subgroup-map-formalization.md`,
`documentation/README.md` of `faial-subgroup` (HEAD `0403380a`, 2026-11-03, clean tree).

All `path:line` references are relative to `faial-subgroup/`.
Everything below comes from reading the tree. Nothing was built or run,
so statements about runtime behaviour are derived from
code and from test expectations, and are labelled where that matters.

Confidence labels used in this file:

- **[V]** verified: the cited code or text says exactly this.
- **[L]** likely: a consequence I derived from verified code facts, not confirmed by execution.
- **[U]** unverified: could not confirm.

---

## 0. One-page orientation

- There are two memory checkers behind one CLI (`faial-drf`, `drf/bin/main.ml`, orchestration in
  `drf/bin/app.ml`):
  1. the **ordinary (upstream Faial / MAP) pipeline**: protocol -> well-formed -> aligned -> (delin) ->
     phase split -> location split -> flat accesses -> one two-thread SMT query per (phase, array)
     (`drf/bin/app.ml:745-810`, `drf/lib/symbexp.ml:750-797`, `drf/lib/solve_drf.ml:408-559`);
  2. the **subgroup (WarpDRF) path**, used only with `--subgroup-size N` and only for kernels that contain
     a supported warp/matrix operation: per-site memory events with static block/warp phase tags, one
     two-thread SMT query per pair of events (`drf/lib/memory_event.ml:866-969`,
     `drf/lib/subgroup_solver.ml:180-199`), plus a separate participation ("uniformity") check
     (`drf/lib/subgroup_uniformity.ml:302-339`, `drf/lib/subgroup_uniformity_solver.ml:92-132`).
- Every SMT query in both paths is **quantifier-free, existential (satisfiability)**: SAT = race witness,
  UNSAT = DRF for that obligation. Default theory is unbounded integers with nonlinear `*`, `div`, `mod`
  plus uninterpreted functions; a 64-bit bit-vector encoding exists as an option / fallback
  (`protocols/lib/gen_z3.ml:87-131, 172-208, 818-820`).
- Barriers are **not** encoded in SMT. Block barriers are compiled away by splitting into phases
  (ordinary: structural, loop-aware; subgroup: integer tag per static site). Warp barriers are a list-valued
  tag per static site; the only thing reaching the solver is the conjunct `not same_subgroup(T1,T2)` when
  two tags differ (`drf/lib/memory_event.ml:616-621`).
- Loops are never unrolled and need no invariants: a loop becomes a free iteration variable constrained
  by a closed-form range predicate.
- `drf/genie` is an abductive precondition synthesiser (`faial-genie`) for ordinary kernels only; the
  subgroup path does not use it (`drf/bin/genie.ml:66-78, 1325`).

---

## 1. Module map and control flow

`drf/README.md:9-23` gives the maintainer map. Actual files in `drf/lib`:

| File | Role |
| --- | --- |
| `wellformed.ml` (156 l.) | classify sync/unsync code; case-split synchronized conditionals into a *stream* of kernels |
| `aligned.ml` (228 l.) | align barrier-carrying loops (rotate loop so each iteration is one phase) |
| `phasesplit.ml`, `locsplit.ml`, `flatacc.ml` | one unsynchronized fragment per barrier interval; one per array; flatten to `(condition, access)` list |
| `symbexp.ml` (820 l.) | ordinary two-thread goal |
| `solve_drf.ml` (560 l.) | Z3 driver + witness parsing for the ordinary path |
| `ordinary_solver.ml` (72 l.) | optional structural pre-solver for ordinary proofs (only with a launch contract) |
| `memory_event.ml` (999 l.) | subgroup events, phases, obligation goal |
| `subgroup_solver.ml` (1070 l.) | subgroup Z3 driver, three structural pre-solver rules, verdict aggregation |
| `subgroup_uniformity.ml` (339 l.) | structural participation check, verdict composition |
| `subgroup_uniformity_solver.ml` (132 l.) | two-thread SMT participation check |
| `subgroup_delinearize.ml` (136 l.) | optional index delinearisation for subgroup effects |
| `delinearize.ml`, `delinearize_weak.ml`, `norm_range.ml` | ordinary delinearisation, strided-loop normalisation |
| `launch_contract.ml`, `launch_contract_generator.ml` (5032 l.), `launch_contract_rows.ml` | seed catalog of launch/template/shape facts for llama.cpp ggml-cuda rows |
| `symbolic_launch_evidence.ml` (1268 l.) | evaluation-artifact export behind `FAIAL_S43x/S48x/S49x_*` env vars; no effect on verdicts (`:1151-1169`) |
| `analysis.ml` | ordinary verdict type |

Routing (`drf/bin/app.ml:471-512`, `drf/README.md:25-36`):

- Without `--subgroup-size`: every kernel is `Ordinary_kernel` and goes through the upstream pipeline.
- With `--subgroup-size N` (CUDA only; WGSL exits with an error, `app.ml:475-478`):
  `Subgroup_source.route_program` (inference) classifies each `__global__` kernel. A kernel is
  subgroup-routed iff it directly contains a WMMA call, a recognised warp collective, or `__syncwarp`, or
  reaches a helper that does (`inference/lib/subgroup_source.ml:2020-2024, 3838-3856`). The ordinary
  protocol of the *same* kernel is still built and kept as `loop_protocol`
  (`app.ml:13-16, 460-469`). Non-subgroup kernels use the ordinary pipeline unchanged.
- If the ordinary lowering rejected the kernel, the subgroup kernel is dropped and reported under
  `rejected` (`app.ml:463`).

Subgroup analysis of one kernel is `check_subgroup_kernel` (`drf/bin/app.ml:979-1121`):

1. `launch_precondition := launch_precondition AND user --assume clauses` (`:981-988`). Binder-scoped
   `--assume binder=...` raises `Assumption_error` (`:844-863`).
2. optional `Subgroup_delinearize.rewrite` when `--assume-delin` (`:989-1001`).
3. `checked_block_dim`: `None` when a concrete `--block-dim` exists, otherwise derived from
   launch-wrapper asserts (`:1003-1015`).
4. optional vacuity check (`--check-pre-sat`): `Gen_z3.is_unsat (launch_precondition AND dims facts)`
   (`:1019-1054`). The obligations are still generated and solved; only the report says `vacuous`.
5. `primary_memory := Subgroup_obligation.obligations ... |> Subgroup_solver.solve_obligation_result`
   (`:1064-1073`).
6. memory outcome selection (`:1074-1089`), verbatim:

```ocaml
    let memory =
      if Subgroup_solver.is_repeated_site_boundary primary_memory then
        let protocol =
          loop_protocol_memory_outcome ~config routed.loop_protocol
        in
        Subgroup_solver.resolve_repeated_site_with_loop_protocol ~protocol
          primary_memory
      else if Subgroup_solver.memory_verdict primary_memory = Subgroup_solver.Memory_drf
              && needs_complete_memory_check subgroup routed.loop_protocol then
        (* The source collector can omit memory-only helpers or name overlapping
           views separately. Retain its event checks and also require the complete
           byte-aware protocol; it may conservatively lose warp-only ordering. *)
        let protocol = loop_protocol_memory_outcome ~config routed.loop_protocol in
        Subgroup_solver.supplement_with_protocol ~protocol primary_memory
      else primary_memory
```

7. uniformity: `Subgroup_uniformity.check_kernel ~site_controls ~semantic_prover ~uniform_vars kernel`
   (`:1090-1119`).

`loop_protocol_memory_outcome` (`:927-978`) runs the *ordinary* pipeline on the kernel's ordinary
protocol with `only_true_data_races = false` and maps `Drf -> Solver_unsat_drf`, `Racy -> Solver_sat_racy`,
`Unknown -> Solver_unknown "loop-aware Faial protocol"`. The ordinary lowering knows `__syncthreads` (and a
one-argument `sync(...)`) as barriers and nothing else (`inference/lib/d_to_imp.ml:1036-1045`).

`needs_complete_memory_check` (`app.ml:22-51`) is true iff some access of the ordinary protocol has no
subgroup effect with the same source-location string and the same write-ness, or the matching effects
name different arrays, or one protocol array maps to two different subgroup array names.

---

## 2. Ordinary memory DRF

### 2.1 Pipeline stages and what each contributes to the formula

`drf/bin/app.ml:720-810` (`prepare_pre`, `translate`), then `app.ml:887-915`.

1. **`prepare_pre`** (`app.ml:720-743`): optional array filter; pin `blockDim`/`gridDim` when concrete
   (a dimension equal to 1 substitutes the matching `threadIdx`/`blockIdx` component by 0,
   `protocols/lib/kernel.ml:97-109`); `apply_arch`; user `--assume` clauses; optional `--assume-dims`.
2. **`apply_arch`** (`protocols/lib/kernel.ml:127-140`, `protocols/lib/architecture.ml:8-86`). The
   architecture default is conjoined to the kernel precondition:

```ocaml
    (* architecture.ml:57 *)   b_and_ex [ idx_lt_dim; idx_ge_0; dim_ge_1; warp_size_eq_32 ]
    (* architecture.ml:85 *)   let to_bexp (e : t) : bexp = b_and e.distinct base
```

   i.e. `threadIdx.c < blockDim.c`, `blockIdx.c < gridDim.c`, all six indices `>= 0`, all six dims `>= 1`,
   `warpSize == 32`, and `distinct`.
   - `Block` (default; `main.ml:598-602`): globals = `blockIdx, blockDim, gridDim`; thread-locals =
     `threadIdx`; `distinct = is_thread_distinct [tid.x; tid.y; tid.z]` (`architecture.ml:59-69`).
   - `Grid` (`--grid-level`, or first of two with `--all-levels`): thread-locals = `blockIdx` and
     `threadIdx`; `distinct = is_thread_distinct [bid.x; bid.y; bid.z]` (`:71-83`); all `Sync` nodes and
     all non-global arrays are removed from the code (`protocols/lib/code.ml:119-125`,
     `architecture.ml:92-96`).
   - `is_thread_distinct idx = OR_x not (IsThreadUnif (Var x))` (`protocols/lib/exp.ml:453-456`).
3. **`Wellformed`** (`drf/lib/wellformed.ml:32-72`): every `Sync _` becomes a phase boundary regardless of
   its id/mode/participants (`:37`). A conditional whose branch contains a sync is case-split into two
   alternative kernels: one with `Assert (not b)` and one with `b` asserted in every phase of the branch
   (`:39-56`). The result is a stream of well-formed kernels; all are checked.
4. **`Aligned`** (`drf/lib/aligned.ml:38-66`): loop alignment. For
   `c0; for x in r { S; c }` (where `S` ends in a barrier and `c` is the unsynchronized tail) it produces
   `(c0; S[x := first r]); for x in next r { c[x := prev x]; S }` and leaks `c[x := last r]` to the code
   after the loop. Each phase inside the loop is therefore "tail of iteration prev(x) followed by head of
   iteration x", parametrised by `x`.
5. **`Phasesplit`** (`drf/lib/phasesplit.ml:14-35, 56-74`): one fragment per `Sync u`, wrapped as
   `Cond (pre, u)`; enclosing barrier-loop ranges are attached as `ranges`. Fragments with no write or
   atomic access are dropped (`:68-73`, `drf/lib/unsynced.ml:66-72`).
6. **`Locsplit`** (`drf/lib/locsplit.ml:40-57`): one fragment per array.
7. **`Flatacc`** (`drf/lib/flatacc.ml:44-56, 86-190`): flatten to `CondAccess.t = { access; cond }` where
   `cond` is the conjunction of enclosing `Cond` guards, inlined asserts, and
   `Norm_range.to_bexp` for every enclosing unsynchronized loop. `pre` of the flat kernel is the
   conjunction of the hoisted barrier-loop ranges (`:148`); `runtime` is the type-range constraint of the
   used parameters (`:182-189`, `protocols/lib/params.ml:8-15, 55-56`).
8. **`Symbexp.translate`** then optional `--ge-index/--le-index/--index`, `--tid1/--tid2/--bid1/--bid2`
   pins (`app.ml:891-896`, `symbexp.ml:467-497`).

### 2.2 Which variables are per-thread

`flatacc.ml:120-173`: `all_locals = approx_old UNION binders(code) UNION ids`, where `ids` is `tid`
(Block) or `tid UNION bid` (Grid), `binders(code)` are the loop variables of loops *inside* the phase, and
`approx_old` contains the kernel's declared thread-locals plus any hoisted barrier-loop variable whose
bounds mention a thread-local. The projection rule is **[V]**; the consequences below additionally assume
that inference never declares a barrier-loop counter as a thread-local parameter **[L]**
(the comment at `symbexp.ml:165-170` describes the local-dependent case):

- loop variables of unsynchronized loops are projected per thread (`x$T1`, `x$T2`): the two threads may be
  in different iterations;
- the loop variable of a barrier-carrying loop stays unprojected (shared) unless its bounds depend on
  thread-locals: both threads are in the same iteration, i.e. the same dynamic phase;
- `blockIdx`, `blockDim`, `gridDim`, kernel parameters are shared at block level.

Projection is a renaming `x -> x$T1 / x$T2` (`symbexp.ml:85-89, 119-157`). The cross-thread primitive
`IsThreadUnif e` is expanded to `e$T1 = e$T2` (`symbexp.ml:153-157`), which is how `distinct` becomes
`tid.x$T1 != tid.x$T2 OR tid.y$T1 != tid.y$T2 OR tid.z$T1 != tid.z$T2`.

### 2.3 The goal (verbatim core, `drf/lib/symbexp.ml:568-613`)

```ocaml
    let assign_accesses (t : Task.t) : bexp =
      code |> Flatacc.Code.to_list (* get conditional accesses *)
      |> List.map (Flatacc.CondAccess.add_cond runtime)
      |> List.map (SymAccess.from_cond_access locals t)
      |> List.map (SymAccess.to_bexp ~assign_index t) (* generate code *)
      |> b_or_ex
    in
    b_and_ex
      [
        assign_accesses Task1;
        assign_accesses Task2;
        n_le (Gen.access_id Task1) (Gen.access_id Task2);
        Code.dim code |> Option.get |> Gen.assign_dim;
        Gen.mode_spec arch;
        b_not
          (b_and_ex
             [
               n_eq (Gen.wknown Task1) (Num 1);
               n_eq (Gen.wknown Task2) (Num 1);
               n_eq (Gen.wval Task1) (Gen.wval Task2);
             ]);
      ]
```

and (`symbexp.ml:757-763`)

```ocaml
    let goal =
      from_code ~assign_index arch locals k.runtime k.code
      |> b_and (project_pre locals k.pre)
      |> b_and atomic_axioms
      |> b_and memory_model_axiom
      |> Predicates.strip_cross_thread
    in
```

**Formula schema.** For each flat kernel `K` = one (well-formed variant, phase, array) with hoisted-range
predicate `P_K`, runtime predicate `R_K`, conditional accesses `(c_i, a_i)` with access id `id_i`, mode
`m_i`, index tuple `e_i = (e_i,0 .. e_i,d-1)`, thread-local set `L`:

```text
Race_K  :=
     OR_i [ id1 = id_i  AND (R_K AND c_i)[L:=L1]  AND mode1 = m_i  AND wsig1(a_i)  AND  AND_k idx1_k = e_i,k[L:=L1] ]
 AND OR_j [ id2 = id_j  AND (R_K AND c_j)[L:=L2]  AND mode2 = m_j  AND wsig2(a_j)  AND  AND_k idx2_k = e_j,k[L:=L2] ]
 AND id1 <= id2                                             -- symmetry breaking
 AND AND_k ( idx1_k = idx2_k  AND  idx1_k >= 0 )            -- same cell (symbexp.ml:73-83)
 AND ModeSpec_arch(mode1, mode2)                            -- symbexp.ml:91-112
 AND NOT ( wknown1 = 1 AND wknown2 = 1 AND wval1 = wval2 )  -- benign same-constant writes
 AND P_K[L:=L1] AND P_K[L:=L2]                              -- symbexp.ml:171-173
 AND AtomicAxioms                                           -- symbexp.ml:189-337
 AND MemoryModelAxiom                                       -- symbexp.ml:342-373

DRF_K  <=>  Race_K is unsatisfiable (all variables existential)
Kernel is DRF  <=>  for every architecture requested, every variant, phase and array: UNSAT
```

`c_i` already contains the kernel precondition (architecture defaults including `distinct`, user and
launch assumptions, hoisted binder constraints from `Kernel.hoist_decls`,
`protocols/lib/kernel.ml:268-306`), the path condition, and the range predicate of every enclosing
unsynchronized loop.

Details:

- `ModeSpec` (`symbexp.ml:91-112`), mode codes read=0, write=1, atomic-device=2, atomic-block=3.
  Block level: `(m1 = rd AND m2 != rd) OR m1 = wr OR (m1 = atomic_dev AND m2 in {rd, wr}) OR
  (m1 = atomic_block AND m2 in {rd, wr})`. Grid level: `(m1 = rd AND m2 != rd) OR m1 = wr OR
  (m1 = atomic_dev AND m2 != atomic_dev) OR m1 = atomic_block`.
- `AtomicAxioms` (`symbexp.ml:258-336`): for two `atomicCAS` markers on the same array,
  `NOT (same_index AND target_T1 = expected_T1 AND target_T2 = expected_T2)`; for two
  `atomicAdd`/`atomicSub` with non-zero literal delta, `same_index => target_T1 != target_T2`.
- `MemoryModelAxiom` (`symbexp.ml:357-372`) is `true` by default. With `--assume-warp-synch` it is
  `NOT ( lin(T1) / 32 = lin(T2) / 32 )` with `lin(t) = tid.x + tid.y * blockDim.x + tid.z * blockDim.x *
  blockDim.y`. This is an upstream pre-Volta lockstep option, independent of the WarpDRF extension; it
  uses the *linearised* warp index and a hard-coded 32.
- `strip_cross_thread` (`protocols/lib/predicates.ml:170-205`) replaces any remaining `AtomicResult` /
  `IsThreadUnif` with a fresh free boolean.
- `Formula.to_bexp` (`protocols/lib/formula.ml:43-54`) adds, at encoding time: postconditions of
  registered pure functions (`functions.ml:230-236`, e.g. `0 <= __ffs(x) <= 32`), type bounds of typed
  read results, and "injective addresses": for two pointer-typed reads of the same array and version,
  `read1 = read2 => args1 = args2` (`formula.ml:17-41`).

### 2.4 Array reads in the ordinary path

Upstream no longer havocs every read. `imp/lib/scoped.ml:445-507` (`bind_uniform_reads`): a load whose
result is bound to a declaration becomes `ReadResult { array; version; ty; address; args }`, where
`version` counts the stores to that array sequenced before the load. Loads of arrays stored to inside the
enclosing loop are left unbound (havoc). The encoder turns `ReadResult` into an uninterpreted function
application `$read_<array>(version, index...)` (`protocols/lib/gen_z3.ml:584-586`,
`protocols/lib/read_symbol.ml`). So two threads that read the same cell at the same version get the same
symbolic value; everything else is a free per-thread variable. Witnesses are tagged CI/CD (control
independent/dependent) and DI/DD from the approximated-variable sets (`drf/bin/tui.ml:219-272`); an
alarm with no approximated variable is reported as "True alarm detected!".

---

## 3. Subgroup memory obligations

### 3.1 Inputs handed over by inference

`inference/lib/subgroup_source.mli:19-64`:

```ocaml
and ordinary_memory_phase = { workgroup : int; subgroup : Subgroup_matrix.Site.id list; }
and ordinary_memory_effect = {
  kind : ordinary_memory_kind;            (* Ordinary_read | Ordinary_write | Ordinary_atomic *)
  site : ordinary_memory_site;
  access : Protocols.Access.t;
  source_conditions : Protocols.Exp.bexp list;
  runtime_condition : Protocols.Exp.bexp option;
  phase : ordinary_memory_phase;
  target_config : Subgroup_matrix.Target_config.t;
}
and site_control = {
  site_id : Subgroup_matrix.Site.id; source_order : int;
  conditions : Protocols.Exp.bexp list; memory_conditions : Protocols.Exp.bexp list;
  uniform_vars : Protocols.Variable.Set.t;
  numeric_aliases : Protocols.Exp.nexp Protocols.Variable.Map.t;
}
and subgroup_kernel = {
  matrix_kernel : Subgroup_matrix.Kernel.t;       (* list of barrier / collective / matrix statements *)
  site_controls : site_control list;
  uniform_vars : Protocols.Variable.Set.t;
  memory_globals : Protocols.Variable.Set.t;
  ordinary_memory_effects : ordinary_memory_effect list;
  launch_precondition : Protocols.Exp.bexp;
  launch_dimensions : Protocols.Exp.nexp Protocols.Variable.Map.t;
}
```

How an effect is built (`inference/lib/subgroup_source.ml:1603-1653`) **[V]**:

- `source_conditions = dedup (alias_conditions @ definedness_conditions @ memory_conditions)`, where
  `memory_conditions = access guard @ launch preconditions @ control stack`, `alias_conditions` are
  equalities `x = e` for every numeric alias transitively used by the index or the conditions, and
  `definedness_conditions` are `divisor != 0` for every `/` and `%`.
- `runtime_condition = None` (`:1642`): the subgroup path adds no type-range constraints.
- `phase = { workgroup = state.workgroup_phase; subgroup = state.subgroup_phase }` (`:1643-1644`), the
  collector's counters at the moment the access is visited.
- Accesses to thread-private arrays are skipped (`:1616`, `:1039-1063`).

How the counters move (`subgroup_source.ml:1334-1339, 1783-1804, 2013-2018`) **[V]**:

- `__syncthreads()`: `workgroup_phase + 1`. The subgroup key is *not* reset.
- `__syncwarp()` with no argument or a statically full mask: append the site id to `subgroup_phase`.
  A non-full or non-constant mask is `Unsupported_matrix_call "subgroup ordering requires a statically
  full participation mask"` (`:1776-1813`).
- shuffles, reductions, ballots (`warp_sum`, `warp_max`, `warp_reduce_{sum,max,all,any}`,
  `__shfl{,_down,_up,_xor}_sync`), WMMA calls: a site is recorded, no phase change
  (`:1823-1846, 1703-1774`).
- The collector is a **single syntactic pass**. `for` bodies are visited once with the loop guard and
  induction facts `(i - init) % step = 0`, `init <= i` pushed on the control stack
  (`:2346-2368, 2763-2805`); `if` visits the then-branch, then the else-branch starting from the
  then-branch's exit state with only "scalar facts" restored (`:2748-2761`), and `scalar_facts` does not
  contain the phase counters (`:296-331`).

### 3.2 Events and phases in `memory_event.ml`

`Subgroup_event.Phase` (`drf/lib/memory_event.ml:44-63`):

```ocaml
    type t = { workgroup : int; subgroup : SM.Site.id list }
    let root : t = { workgroup = 0; subgroup = [] }
    let enter_workgroup (phase : t) : t = { phase with workgroup = phase.workgroup + 1 }
    let enter_subgroup (site : SM.Site.t) (phase : t) : t =
      { phase with subgroup = phase.subgroup @ [ SM.Site.id site ] }
```

`memory_origin = Ordinary_read | Ordinary_write | Ordinary_atomic` (`:65`). There is no matrix origin.
`add_stmt` (`:218-241`) turns barrier / collective / matrix statements into `Boundary` events only;
`Matrix_collective` and `Subgroup_collective` leave the phase unchanged. Memory events come exclusively
from `ordinary_memory_effects` (`:319-331`) and carry the phase computed by inference.

`from_subgroup_kernel` (`:287-331`) fails with
- `Missing_explicit_target_config` when there is no subgroup size,
- `Ordinary_effect_target_config_mismatch`,
- `Repeated_dynamic_site_unsupported` when a memory-ordering barrier site has `may_repeat = true`
  (`:269-285`).

### 3.3 Candidate pairs

`phases_of_unified_events` groups memory events by `phase.workgroup` (`:644-659`);
`group_by_location` groups by array name (`:917-924`); `candidate_pairs` (`:926-935`):

```ocaml
    accesses
    |> List.mapi (fun left_idx left ->
        accesses
        |> List.filteri (fun right_idx right ->
            right_idx >= left_idx
            && Access.can_conflict left.access right.access)
        |> List.map (fun right -> (left, right)))
    |> List.concat
```

with (`protocols/lib/access.ml:21-25`)

```ocaml
  let can_conflict (m1 : t) (m2 : t) : bool =
    match (m1, m2) with
    | Read, Read -> false
    | Write (Some x), Write (Some y) -> x <> y
    | _, _ -> true
```

So: unordered pairs including the self-pair, same static block phase, same array, not read/read, not two
writes of the same literal. **Atomic/atomic pairs are candidates** and the goal has no mode constraint and
no atomic axioms **[V]**.

### 3.4 The goal (verbatim, `drf/lib/memory_event.ml:866-915`)

```ocaml
  let obligation_goal ?(globals = Variable.Set.empty)
      ?(precondition = Exp.Bool true) ?checked_block_dim ?block_dim
      (config : SM.Target_config.t) (left : conditional_access)
      (right : conditional_access) : (Exp.bexp, error) result =
    let globals =
      globals
      |> Variable.Set.union Variable.bid_set
      |> Variable.Set.add Variable.bdim_x |> Variable.Set.add Variable.bdim_y
      |> Variable.Set.add Variable.bdim_z |> Variable.Set.add Variable.gdim_x
      |> Variable.Set.add Variable.gdim_y |> Variable.Set.add Variable.gdim_z
    in
    ...
    let left_access = Access.map (project_nexp globals Task.Task1) left.access in
    let right_access = Access.map (project_nexp globals Task.Task2) right.access in
    let left_condition = project_bexp globals Task.Task1 left.condition in
    let right_condition = project_bexp globals Task.Task2 right.condition in
    let left_precondition = project_bexp globals Task.Task1 precondition in
    let right_precondition = project_bexp globals Task.Task2 precondition in
    ...
    Ok
      (Exp.b_and_ex
         [
           invocation_domain;
           block_index_domain_condition;
           projected_thread_distinct;
           left_precondition;
           right_precondition;
           left_condition;
           right_condition;
           index_match_condition left_access right_access;
           subgroup_condition;
         ])
```

Ordering predicate (`:616-621`) and warp predicate (`inference/lib/subgroup_matrix.ml:93-107`):

```ocaml
  let not_ordered_by_subgroup_condition (config : SM.Target_config.t)
      (left : conditional_access) (right : conditional_access) :
      (Exp.bexp, error) result =
    if Subgroup_phase_key.equal left.subgroup_phase right.subgroup_phase then
      Ok (Exp.Bool true)
    else same_subgroup_condition config |> Result.map Exp.b_not

  let cuda_same_subgroup (config : cuda_config) ~(left : thread_projection)
      ~(right : thread_projection) : Exp.bexp =
    match config.lane_mapping with
    | Thread_idx_x_contiguous { subgroup_size } ->
        Exp.b_and
          (Exp.b_and (same_variable left.y right.y) (same_variable left.z right.z))
          (Exp.n_eq (subgroup_index left.x subgroup_size) (subgroup_index right.x subgroup_size))
```

`subgroup_index x S = Exp.n_div (Var x) (Num S)`: `S` is a literal, so this is division by a constant.

**Formula schema.** For static block phase `W`, array `A`, events `a, b` on `A` in `W` with
`pos(b) >= pos(a)` and `can_conflict(mode_a, mode_b)`; `G` = `memory_globals UNION {blockIdx.*,
blockDim.*, gridDim.*}` (plus the free names of symbolic launch dimensions); every other variable is
projected (`x$T1`, `x$T2`); a variable is global if it is in `G` or has a `G` member as a `root.` prefix
(`:597-604`):

```text
Race_{a,b} :=
     Dom(T1,T2)
 AND AND_{c in x,y,z} ( 0 <= blockIdx.c  AND  blockIdx.c < gridDim.c )              -- :767-775
 AND ( tid.x$T1 != tid.x$T2  OR  tid.y$T1 != tid.y$T2  OR  tid.z$T1 != tid.z$T2 )   -- :759-765
 AND Pre[T1]  AND  Pre[T2]                                 -- launch precondition AND --assume
 AND cond_a[T1]  AND  cond_b[T2]                           -- source_conditions of each event
 AND AND_k ( idx_a,k[T1] = idx_b,k[T2]  AND  idx_a,k[T1] >= 0 )                      -- :855-864
 AND Ord_{a,b}

Ord_{a,b} := true                              if S_a = S_b   (warp-phase keys equal as lists)
             NOT SameSubgroup(T1,T2)           otherwise

SameSubgroup(T1,T2) := tid.y$T1 = tid.y$T2  AND  tid.z$T1 = tid.z$T2
                       AND  tid.x$T1 / S  =  tid.x$T2 / S

Dom(T1,T2)   (memory_event.ml:777-853)
  concrete  (--block-dim B, or header/default)     blockDim.c = B_c   AND 0 <= tid.c$Ti < blockDim.c
  launch    (asserts blockDim.c == e_c, all three) blockDim.c = e_c  AND e_c > 0  AND 0 <= tid.c$Ti < e_c
  symbolic  (--all-dims, no launch facts)          blockDim.c > 0    AND 0 <= tid.c$Ti < blockDim.c

mem_drf = drf   <=>   every Race_{a,b} is UNSAT or discharged by a structural pre-solver rule
```

Reading: a conflict is possible when the block phases are equal and either the warp phases are equal, or
the two threads are in different warps. This matches the paper's description of WarpDRF-Faial (WarpDRF
paper, Section 5.1, p. 11: "a conflict happens when the block phases are equal and either the threads are
in different warps, or the two accesses are in the same warp and have equal warp phases").

Things the schema makes explicit **[V]**:

- **Intra-block only.** `blockIdx` is shared and distinctness is on `threadIdx` only. There is no
  grid-level (two blocks) obligation in the primary subgroup path. `--grid-level/--all-levels` only reach
  the ordinary fallback (`app.ml:932`).
- **No mode in the formula.** Mode conflict is the candidate filter only.
- **`IsThreadUnif` / `AtomicResult` are not interpreted**: `project_nexp` keeps them
  (`memory_event.ml:741-749`) and `Formula.to_bexp` later strips them to free booleans.
- **Read results are per-task free variables** **[L]**. For a read, the collector records the effect and
  an aggregate alias for the target, but no numeric alias and no memory-global fact
  (`subgroup_source.ml:2843-2865`), so a value loaded from memory is `v$T1` / `v$T2`. The versioned
  `ReadResult` function of the ordinary path (section 2.4) is not used here.
- **Warp-uniform values are not related across the two tasks.** Only `memory_globals` are shared; a
  `warp_reduce_sum` result is put in `uniform_vars` (`subgroup_source.ml:2004-2010`) but not in
  `memory_globals`, so it is `r$T1` / `r$T2` even when both tasks are in the same warp
  (`drf/README.md:89-92`).

### 3.5 Worked example (derived by hand from the code; not executed)

`examples/drf/drf-subgroup-shuffle-syncwarp.cu`, `--subgroup-size 32 --block-dim 32` (expected exit 0,
`examples/drf/test.ml:171-173`):

```c
__global__ void syncwarp_orders_memory_after_shuffle(int *output) {
  __shared__ int scratch[1];
  if (threadIdx.x == 0) { scratch[0] = 1; }
  int value = __shfl_sync(0xffffffffu, (int)threadIdx.x, 0);
  __syncwarp();
  output[threadIdx.x] = scratch[0] + value;
}
```

Events: `e0 = wr scratch[0]` under `tid.x == 0`, phase `W0/S[]`; `e1 = rd scratch[0]`, `W0/S[k]`;
`e2 = wr output[tid.x]`, `W0/S[k]` (`k` = site id of the `__syncwarp`). Obligation `(e0, e1)`:
`blockDim = (32,1,1) AND 0 <= tid$Ti < blockDim AND distinct AND tid.x$T1 == 0 AND 0 == 0 AND
NOT (tid.y$T1 = tid.y$T2 AND tid.z$T1 = tid.z$T2 AND tid.x$T1/32 = tid.x$T2/32)`, UNSAT because both
x-coordinates are below 32. With `--block-dim 64` it is SAT (`T2.x = 32`): unit test "warp barrier does
not order different warps" (`drf/test/test_subgroup_memory_ordering.ml:126-129`). Without the
`__syncwarp` the keys are equal and the obligation is SAT: `examples/drf/racy-subgroup-shuffle.cu`,
expected exit 1 (`examples/drf/test.ml:152-154`).

### 3.6 Structural pre-solver (`drf/lib/subgroup_solver.ml:826-843`)

Before Z3, three syntactic rules may classify an obligation as `Pre_solver_unsat reason`, which counts
as DRF (`:50-53`). They are pattern matches on the OCaml AST; Z3 is not consulted.

1. **"contradictory path-condition filter"** (`:720-763`): after projection, some conjunct of the left
   condition is the syntactic complement of some conjunct of the right condition (or a conjunct is
   literally `false`). Fires only when the conjuncts mention shared variables only (test
   `test_pre_solver_keeps_task_local_complements_solver_visible`, `drf/test/test_subgroup_solver.ml:980`).
2. **"one-dimensional strided thread ownership"** (`:765-806`): requires `blockDim = (n,1,1)`; both
   indices are the same projected variable (plus an identical shared offset), and each condition contains
   `(i - threadIdx.x) % stride == 0` with `stride` the literal `blockDim.x` or the variable `blockDim.x`.
   Underlying argument: `i1 = i2`, `i1 = tid1 (mod n)`, `i2 = tid2 (mod n)`, `0 <= tid < n` give
   `tid1 = tid2`.
3. **"hierarchical subgroup row/lane-vector ownership"** (`:467-718`): index
   `row_base + elem_base + component`; conditions `lane = tid.x % S`,
   `(elem - lane*W) % (S*W) == 0`, `lane*W <= elem`, `elem < bound`,
   `row_base = anchor + q * stride` with `stride` a multiple of `W`; discharged when the two component
   constants differ modulo `W`. This is a hand-coded modular-arithmetic lemma for the ggml-cuda
   vector-attention layout.

Rule 2 is also available to the ordinary path, but only when a launch contract is given
(`drf/lib/ordinary_solver.ml:58-72`, `app.ml:909`).

---

## 4. Subgroup uniformity / participation

### 4.1 Which sites are checked

`subgroup_uniformity.ml:146-153`:

```ocaml
let site_of_stmt : SM.Stmt.t -> (SM.Site.t * operation) option = function
  | Workgroup_barrier _ -> None
  | Subgroup_barrier barrier -> Some (barrier.site, Op_subgroup_barrier)
  | Subgroup_collective collective ->
      Some (collective.site, Op_subgroup_collective (SM.Collective.kind collective))
  | Matrix_collective collective -> Some (collective.site, Op_matrix_collective collective.kind)
```

`__syncthreads` sites are not checked (barrier divergence of block barriers is outside this checker).

### 4.2 Structural judgment (`subgroup_uniformity.ml:213-300`)

A site passes structurally iff every condition on its control stack is subgroup-uniform. Syntax-directed
rules, with `U` = kernel-level uniform vars UNION the site's snapshot, and `varying` = results of gather
collectives (shuffles/broadcast; `:155-165`):

```text
Num                                     uniform
Var x, x in varying or named lane | lane_id | subgroup_lane      NOT uniform   (:181-184, by name)
Var threadIdx.x                         NOT uniform
Var threadIdx.y | threadIdx.z           uniform iff an x-contiguous subgroup size is configured
Var x                                   uniform iff x in {blockIdx.*, blockDim.*, gridDim.*}
                                        or x in U or x has a U member as "root." prefix
threadIdx.x / Num n                     uniform iff n = S     (error if no subgroup size configured)
threadIdx.x % _                         NOT uniform
Binary(_, l, r), Unary, NIf, Convert, CastInt, NRel, BRel, BNot, CastBool, Distinct
                                        uniform iff all operands are
NCall, ReadResult, Pred, AtomicResult, IsThreadUnif             NOT uniform
```

### 4.3 Semantic check (verbatim core, `subgroup_uniformity_solver.ml:85-131`)

```ocaml
let disagreement_condition ~(globals : Variable.Set.t)
    (control : Uniformity.control) : Exp.bexp =
  let condition = Exp.b_and_ex control.conditions in
  let left = Memory.project_bexp globals Task.Task1 condition in
  let right = Memory.project_bexp globals Task.Task2 condition in
  Exp.b_or (Exp.b_and left (Exp.b_not right)) (Exp.b_and (Exp.b_not left) right)
...
      let goal =
        Exp.b_and_ex
          [
            project Task.Task1 precondition;
            project Task.Task2 precondition;
            project Task.Task1 alias_facts;
            project Task.Task2 alias_facts;
            invocation_domain;
            Memory.block_index_domain_condition;
            same_subgroup;
            disagreement_condition ~globals control;
          ]
      in
      try Gen_z3.is_unsat ~timeout ~logic (Formula.make goal)
      with
      | Gen_z3.Not_implemented _ | Gen_z3.Preprocessing_error _ | Z3.Error _ ->
        false)
```

**Formula schema.** For each checked site `s` with control `C_s` = conjunction of the enclosing branch
guards, loop guards (with induction facts) and early-return continuation guards recorded at the site,
alias facts `Alias_s` (numeric aliases transitively used by `C_s`, plus `divisor != 0`), and shared set
`G_s = memory_globals UNION uniform_vars_s UNION {blockIdx, blockDim, gridDim}`:

```text
NonUniform_s :=  Pre[T1] AND Pre[T2] AND Alias_s[T1] AND Alias_s[T2]
             AND Dom(T1,T2) AND BlockIdxDom AND SameSubgroup(T1,T2)
             AND ( C_s[T1] XOR C_s[T2] )

site s passes  <=>  structurally uniform  OR  NonUniform_s is UNSAT
               i.e.  forall T1,T2:  SameSubgroup(T1,T2) AND facts  =>  ( C_s(T1) <=> C_s(T2) )
subgroup_uniformity = drf   <=>   every site passes;   otherwise "undefined_behavior"
```

There is no `distinct` conjunct (not needed). Unknown, timeout, encoder errors and configuration errors
all count as "not proven" (`:128-132`). The site's `uniform_vars` are treated as shared between T1 and
T2.

This is a full-warp, all-or-nothing participation check on the control condition of each static site
(WarpDRF paper Section 5.1, p. 11, "Verifying Condition 2": full-warp mask, warp-uniform branch
conditions, warp-uniform loop bounds). It is not a dynamic-instance (dynamic basic block) matching.
`drf/README.md:126-128`: "The static participation checker checks full-warp use, not arbitrary
policy-relative partial participation. Unresolved control and call shapes cannot be assumed uniform."

Test evidence: `i0 = blockDim.x * blockIdx.x + threadIdx.x; if (i0 < n) <matrix store>` is accepted
semantically under precondition `n % 32 == 0` with `blockDim = 256`, and rejected without it
(`drf/test/test_subgroup_uniformity.ml:147-164, 217-249`).

### 4.4 Composition (`subgroup_uniformity.ml:89-92`, `subgroup_solver.ml:110-113`, `bin/analysis.ml:24-36`)

```ocaml
let compose (memory : memory_component) (subgroup : verdict) : full_verdict =
  match (memory, subgroup) with
  | Memory_drf, Subgroup_uniformity_drf -> Drf_full
  | Memory_not_drf, _ | _, Subgroup_uniformity_undefined_behavior -> Not_drf
```

`drf_full` passes iff memory verdict is exactly `Memory_drf` and uniformity is `drf`; the kernel is
"safe" (exit code 0) iff additionally it is not vacuous. The two components are computed independently:
the memory check uses the extracted phases even if participation fails (`drf/README.md:60-63`).

---

## 5. SMT encoding

### 5.1 Theories

`protocols/lib/gen_z3.ml`:

- **Default: `IntGen = CodeGen (ArithmeticOps)`** (`:87-131, 818`). Every variable is a Z3 `Int` constant.
  `+ - *` are `Arithmetic.mk_add/sub/mul`, `/` is `Arithmetic.mk_div`, `%` is `Integer.mk_mod`
  (SMT-LIB integer `div`/`mod`, not C truncation), signed and unsigned comparisons are the same integer
  comparison. Products and quotients of two variables are passed through, so the fragment is
  **quantifier-free nonlinear integer arithmetic with uninterpreted functions** in general, and linear
  when dimensions are concrete and indices are affine. Bit operators `& | ^ << >> ~` raise
  `Not_implemented` (`:94-99, 116`); a left shift by a small literal is rewritten to a multiplication
  earlier (`protocols/lib/exp.ml:350-354`).
- **`Bv64Gen = CodeGen (BitVectorOps (W64))`** (`:172-208, 820`): all variables are 64-bit vectors,
  `/` is `bvsdiv`/`bvudiv`, `%` is `bvsrem`/`bvurem`. Selected when `--logic` ends in `BV`
  (`subgroup_solver.ml:122-127`, `solve_drf.ml:354-357`).
- `NCall (f, args)` is an uninterpreted function over the numeric sort (`:578-583`); `ReadResult` is the
  UF `$read_<array>(version, args)` (`:584-586`); `Convert` (type conversion) is erased (`:587`);
  `CastInt b` is `ite(b,1,0)`; `Pred` must have been inlined except `bvumul_noovfl` (`:606-611`);
  `Distinct` is Z3 `distinct`.
- No quantifiers are ever generated. No arrays theory. Memory is not modelled as a value; only indices.
- No machine-integer semantics in the Int encoding: no wraparound, conversions erased. The ordinary path
  adds type-range bounds for parameters via `runtime` (`flatacc.ml:182-189`); the subgroup path adds none
  (`subgroup_source.ml:1642`).
- Fallback differs between the two paths **[V]**: the ordinary driver retries a proof with `Bv64Gen` when
  `IntGen` raises `Not_implemented` (`solve_drf.ml:487-498`); `Subgroup_solver.solve_goal` does not, it
  returns `Unsupported "not_implemented: ..."` (`subgroup_solver.ml:194-199`).
  `documentation/upstream-parity-recovery.md:112-113` mentions "A separate exploratory direct-shift
  subgroup case remains unsupported". The uniformity prover and the pre-sat check do use the fallback
  (`gen_z3.ml:836-846`).

### 5.2 Two symbolic threads

| Aspect | Ordinary (`symbexp.ml`) | Subgroup (`memory_event.ml`) |
| --- | --- | --- |
| copies | suffix `$T1` / `$T2` on every thread-local (`:85-89`) | suffix `$T1` / `$T2` on every non-global (`:592-595, 715-751`) |
| which are shared | `global_variables` and unprojected barrier-loop variables | `memory_globals`, `blockIdx`, `blockDim`, `gridDim`, launch-dimension symbols |
| distinctness | `OR_c tid.c$T1 != tid.c$T2` (Block) or on `blockIdx` (Grid), via `IsThreadUnif` | `OR_c tid.c$T1 != tid.c$T2` explicitly (`:759-765`) |
| same block | `blockIdx` shared (Block) | `blockIdx` shared, `0 <= blockIdx < gridDim` |
| same warp | only with `--assume-warp-synch`: `lin(T1)/32 = lin(T2)/32` | `tid.y`, `tid.z` equal and `tid.x$T1 / S = tid.x$T2 / S`, used negatively when warp keys differ |
| which access | disjunction over all accesses of the fragment with selector variables `$T$id`, `$T$mode`, `$T$idx$k`, `$T$wknown`, `$T$wval` | one fixed ordered pair per query, left = T1, right = T2 |
| queries | one per (variant, phase, array) | one per candidate pair |

### 5.3 Barriers and phases

- Ordinary: purely structural (section 2.1). Phases never appear in the formula; the iteration variable
  of a barrier loop is a shared symbol.
- Subgroup: `workgroup : int` selects which pairs get an obligation; `subgroup : Site.id list` equality
  decides whether `NOT SameSubgroup` is conjoined. Both are static tags from one syntactic pass.

### 5.4 Loops

- No unrolling, no fixpoint, no invariant inference in either path.
- Ordinary: a loop is a `Cond_range` = `Range.t` + extra condition. `Range.to_bexp`
  (`protocols/lib/range.ml:130-149`): `lb <= x AND x <= ub AND type bound`, plus for additive stride `n != 1`
  `(x - lb) % n == 0 AND n > 0`, and for multiplicative stride with literal base `b` the finite disjunction
  `x in {1, b, b^2, ...} <= 0xFFFFFFFF` (`range.ml:102-111`). `Norm_range` (`drf/lib/norm_range.ml`)
  reparametrises a literal-stride additive loop over a fresh unit-stride index `x$q` with
  `x = lb + k * x$q` so the bound is linear ("Those take z3 out of the linear integer arithmetic it decides
  stably", `norm_range.ml:1-5`). Loop variables are existential: per thread for unsynchronized loops,
  shared for barrier loops (section 2.2). Barrier loops are aligned (section 2.1, step 4).
- Subgroup: the body is visited once; the loop variable is a free variable (per task unless it is a
  memory-global) constrained by the source loop guard and, for `i = init; ...; i += positive constant`,
  by `(i - init) % step == 0 AND init <= i` (`inference/lib/subgroup_source.ml:2346-2368`). `while` /
  `do` bodies are visited once under their condition (`:2806-2813`).

### 5.5 Z3 invocation and timeouts

- In-process OCaml bindings (`z3 >= 4.15.2`, `faial.opam:20`; locked `4.15.2`). No SMT-LIB files, no
  subprocess, except the optional `--deterministic-sat` round trip through `Solver.to_string` /
  `parse_smtlib2_string` in the ordinary path (`solve_drf.ml:465-473`).
- Subgroup (`subgroup_solver.ml:115-199`): fresh `Z3.mk_context [model=true; proof=false; timeout=<ms>]`
  per obligation; `Solver.mk_simple_solver` when `--logic` is absent, otherwise
  `Solver.mk_solver_s ctx logic`; one assertion; `Solver.check`. Before encoding:
  `Predicates.b_inline` and `normalize_goal_for_solver` (`:134-178`), which repeatedly (fuel 8)
  substitutes top-level conjuncts of the form `x == literal` and constant-folds.
- Uniformity prover and pre-sat check: `Gen_z3.is_unsat` -> `Z3.Solver.mk_solver ctx None`
  (`gen_z3.ml:699-706, 854-858`).
- Ordinary (`solve_drf.ml:408-559`): `Gc.full_major ()` per proof, optional tactic (`--solve-tactic`),
  optional unsat cores (genie), one retry on `Z3.Error`, then `Unknown`.
- Timeout: `--timeout MILISECS`, default `None` = unlimited (`main.ml:105-110`), applied per Z3 context,
  i.e. per obligation (`gen_z3.ml:663-675`). The launch-contract rows carry `timeout_ms` metadata
  (1000 / 10000) but it is not applied by the CLI (`app.ml:1017` uses only `a.timeout`).
  The paper's experiment used 60 s per kernel (WarpDRF paper Section 5.2, p. 11).
- `classification_of_unknown_reason` (`subgroup_solver.ml:37-40`): an `UNKNOWN` whose reason string
  contains "timeout" or "canceled" is `Solver_timeout`, else `Solver_unknown`.
- Performance data point (not reproduced here): `documentation/upstream-port-verification.md` reports
  102 timeouts in a 479-entry llama.cpp replay at 60 s per entry and 18 timeouts among 98 warp entries;
  the later `upstream-parity-recovery.md` reports no timeout in the 98-entry subset.

---

## 6. Launch contracts and other external facts

Facts that are not derivable from the kernel body, and how each is supplied:

| Fact | Mechanism | Reference |
| --- | --- | --- |
| concrete `blockDim`, `gridDim` | `--block-dim/-b`, `--grid-dim/-g`; else a GPUVerify-style two-line header in the source (`//--blockDim=[..] --gridDim=[..]`); else defaults **blockDim = [1024,1,1], gridDim = [1,1,1]** | `main.ml:189-214`, `protocols/lib/gv_parser.ml:10-11, 55-105`, `app.ml:353-367, 624-634` |
| symbolic dims | `--all-dims` (mutually exclusive with the two flags above) | `main.ml:340-346, 587-590`, `app.ml:624` |
| subgroup width `S` | `--subgroup-size N` only; never inferred from the source (`WARP_SIZE` is not trusted) | `main.ml:198-205`, `inference/README.md:73-74` |
| integer parameters | `--param/-p KEY=VAL`; inlined as globals in the ordinary pipeline only (`a.params` has a single use, `app.ml:757`) | `main.ml:314-319`, `kernel.ml:325-331` |
| preconditions | `--assume 'BEXP'` or `--assume 'kernel=NAME: BEXP'`; `binder=V[,line=N]` scopes a clause to a loop/declaration binder (ordinary only; rejected for subgroup kernels) | `main.ml:452-466`, `protocols/lib/assumption.ml`, `app.ml:844-863` |
| host launch site | `--assume-launch` (requires `--all-dims`): synthesises a pseudo-kernel per `<<<grid, block>>>` launch that binds dims and arguments as asserts; for subgroup kernels wrappers are linked and inlined before routing | `main.ml:479-489, 591-596`, `app.ml:383-409`, `subgroup_source.ml:3863-3877` |
| in-source asserts | ordinary: `assert(...)` becomes an assumption unless `--ignore-asserts`; subgroup: a top-level `assert`/`static_assert` (empty control stack) becomes a launch precondition, and one of the form `blockDim.c == e` also a launch dimension | `inference/lib/d_to_imp.ml:1047-1051`, `subgroup_source.ml:2026-2082` |
| template arguments | integral non-type template arguments of the parsed instantiation become uniform, memory-global constants; kernel parameters are uniform and memory-global by default | `subgroup_source.ml:830-848, 2930-2941, 1295-1299` |
| unreferenced dims = 1 | `--assume-dims` (documented unsound) | `main.ml:467-478`, `kernel.ml:361-377` |
| catalog row | `--launch-contract ROW` | below |

Launch-dimension tuple for subgroup kernels (`memory_event.ml:497-544`): if any of `blockDim.{x,y,z}` is
given by a launch assertion then all three must be, else
`Incomplete_launch_checked_block_dim` (exit 2). Each becomes
`blockDim.c = e_c AND e_c > 0 AND tid.c < e_c`. `drf/README.md:84-87`.

`--launch-contract ROW` (`drf/lib/launch_contract.ml`, `launch_contract_generator.ml`,
`launch_contract_rows.ml`; `drf/README.md:94-112`):

- A row is a record for one llama.cpp ggml-cuda kernel specialisation: `parsed_kernel`, template
  bindings, `shape_contract = { shape_global_ints; shape_facts; shape_subgroup_size }`, optional concrete
  `block_dim`, optional symbolic-dimension carrier.
- Exact catalog rows: L072, L073 (`gated_linear_attn_f32<64|128>`), L143-L146 (`rwkv_wkv_f32`,
  `rwkv_wkv7_f32`) (`launch_contract_rows.ml:46-54`). Lookup rows per the CLI help: L012, L018-L021,
  L024-L043, L046-L056, L067, L068, L074-L076, L117, L118, L135-L138 (`main.ml:320-330`).
- Example shape facts (`launch_contract_generator.ml:986-1005`):
  `HEAD_SIZE == 64`, `blockDim == (64,1,1)`, `C / H == 64`, `B,T,C,H > 0`, `gridDim.x == B * H`,
  `gridDim.y == gridDim.z == 1`, with `B,T,C,H,HEAD_SIZE` declared as extra integer globals.
- Validation (`app.ml:339-351`, `launch_contract.ml:225-275`): `--kernel` is required and must match; a
  given `--block-dim` must equal the row's; `--grid-dim` is refused; `--all-dims` is required iff the row
  has no concrete block dimension; conflicting `--param` values are refused.
- Injection: for ordinary kernels `apply_to_kernel` adds the globals and conjoins the shape facts to
  `kernel.pre` (`launch_contract.ml:212-223`). **For subgroup kernels the kernel is passed through
  unchanged** (`app.ml:610-613`); the contract only fixes `block_dim`, merges template bindings into
  `params` (which the subgroup obligations do not read), and requires
  `shape_subgroup_size = --subgroup-size` (`launch_contract.ml:190-199`) **[V]**. The row's shape facts
  are therefore not conjoined to a subgroup kernel's precondition by this code path; template constants
  reach the subgroup obligations through the parsed template instantiation instead. The solve-tri rows (L117/L118,
  `solve_tri_f32_fast<64,K>`, `blockDim = [32, K, 1]`, subgroup size 32, helper `warp_reduce_sum`) are the
  subgroup-routed ones (`launch_contract_generator.ml:2054-2139`).
- Why such facts are load-bearing: `test_symbolic_k_goal_requires_executable_upper_guard`
  (`drf/test/test_subgroup_solver.ml:739-786`): with `blockDim = (32, K, 1)` and index `32 * tid.x + tid.y`
  the obligation is SAT for symbolic `K > 0` and UNSAT once `K <= 32` is added.

Vacuity: `--check-pre-sat` asks Z3 whether the merged precondition is satisfiable; UNSAT gives verdict
`vacuous` (`app.ml:1019-1054, 1127-1142`). `--assume-delin` forces it on (`app.ml:691`).

Source-level annotation intrinsics that already exist upstream (ordinary lowering): `assert(...)`
(assumption), `__is_pow2(n)` (`protocols/lib/predicates.ml:63-73`), and the cross-thread primitives
`__is_thread_unif(e)` / `__is_thread_distinct(e)` (`protocols/lib/exp.ml:458-466`, recognised in
`inference/lib/d_to_imp.ml:139-142`), which the ordinary encoder expands to `e$T1 = e$T2`
(`symbexp.ml:153-157`). On the subgroup path these primitives are not interpreted (section 3.4).

---

## 7. Verdict classification

Per obligation (`subgroup_solver.ml:21-27`):

```ocaml
type classification =
  | Solver_unsat_drf | Solver_sat_racy
  | Solver_unknown of string | Solver_timeout of string
  | Pre_solver_unsat of string | Unsupported of string
```

`Unsupported` arises from `Gen_z3.Not_implemented`, `Gen_z3.Preprocessing_error`, `Z3.Error`
(`:194-199`). Only `Solver_unsat_drf` and `Pre_solver_unsat` count as DRF (`:50-53`).

Memory verdict, in priority order (`:880-900`): any SAT -> `not_drf`; else any `Unsupported` ->
`unsupported`; else any timeout -> `timeout`; else any unknown -> `unknown`; else `drf`. An obligation
generation error is `Memory_unsupported` (`:864-878`). Outcome variants: `Memory_report`,
`Memory_loop_protocol` (ordinary fallback result, possibly concatenated with the per-site report by
`supplement_with_protocol`, `:1032-1042`), `Memory_unsupported`.

Uniformity (`subgroup_uniformity.ml:14-28`): per site `Site_drf` (proof `Structural` or `Semantic`) or
`Site_undefined_behavior Non_uniform_control`; kernel `drf` / `undefined_behavior`.

Report fields (`drf/bin/jui.ml:70-105`): `status` = `drf_full` = `"drf" | "not_drf" | "vacuous"`,
`mem_drf` in `drf | not_drf | unknown | timeout | unsupported`, `subgroup_uniformity` in
`drf | undefined_behavior`, counts `{total, racy, unknown, timeout, unsupported, pre_solver_unsat}`,
one evidence line per obligation including the goal text, one line per site. Process exit code is 1 if any
kernel is not safe or any kernel was rejected (`drf/bin/tui.ml:329-348`).

Ordinary verdict (`drf/lib/analysis.ml:21-62`): `Drf | Racy | Timeout | Vacuous | Zero_accesses`;
`Timeout` means at least one `UNKNOWN` and no race; `Zero_accesses` (protocol has no access) is
deliberately not a pass.

---

## 9. `documentation/subgroup-map-formalization.md`

Purpose (lines 3-17): compare the FaialAA paper's MAP formalisation (it cites the FaialAA paper,
which was not among the PDFs read for this study)
with the local implementation and state the subgroup/matrix extension in MAP style. "The extension does
not claim arbitrary CUDA support, direct warp lockstep semantics, or a new Coq theorem."

Model as written:

- **Original MAP** (lines 28-95): protocols `p ::= var x. p | o[e] | skip | p;p | if c {p} else {p} |
  for x in e..e {p}`, `o ::= rd | wr`; synchronization is not in the grammar, synchronized programs are
  split into sync-free protocols checked independently; race = two actions in the same trace, same index,
  different threads, one write; CI/DI and the CIDI true-positive theorem.
- **Target configuration** (153-173): `cfg = cuda_x_contiguous(subgroup_size)`;
  `same_subgroup_cfg(i,j) = i.y = j.y AND i.z = j.z AND floor(i.x / size) = floor(j.x / size)`.
  Implemented exactly by `Target_config.same_subgroup`.
- **Phases** (175-192): `phase = (W, S)`, `W in Nat`, `S in SiteId*`; block barrier increments `W`;
  subgroup barrier with memory semantics appends its site id; collective
  and matrix sites leave the phase unchanged. "These keys encode ordering for non-repeating sites; they
  are not dynamic invocation identifiers."
- **Events** (194-211): `mem(origin, location, condition, W, S, site_order, cfg)` and
  `boundary(kind, site, condition, W, S, cfg)`; only memory events become DRF obligations; boundary events
  become uniformity obligations.
- **Ordering** (213-241): `not_ordered_by_subgroup_cfg(a,b) = if S_a = S_b then true else not
  same_subgroup_cfg(task1, task2)`. Matches the code verbatim.
- **Obligation** (262-286): `invocation_domain AND distinct_thread AND condition_a(task1) AND
  condition_b(task2) AND same_location AND footprint_overlap AND conflict(mode_a, mode_b) AND
  not_ordered_by_subgroup_cfg`.
- **Uniformity judgment** (288-328): `cfg, U |- condition is subgroup_uniform` with the variable
  classification of section 4.2; `drf_full = memory_drf and subgroup_uniformity_drf`.
- **Guarded family admission** (330-359): launch/template facts as proof inputs; a family is admitted
  only if every fresh obligation is `unsat` or `pre_solver_unsat`.
- **Accepted statement** (445-471): given explicit `cfg`, accepted extraction `E`, accepted guard `G`,
  obligations `Q`, uniformity obligations `U`: if every `q` is unsat or structurally discharged and every
  `u` is uniform, then the kernel is DRF "with respect to the modeled ordinary memory events under cfg, E,
  and G."

---

## 10. `drf/genie`

`faial-genie` (`drf/bin/genie.ml:1165-1167`: "Search for assume-constraints that make a CUDA kernel
DRF."). Library `drf_genie` (`drf/genie/dune`).

- **`abduction.ml`**: builds a pool of candidate precondition clauses over integer kernel parameters `v`
  and launch dimensions `d`: `v > 0`, `v >= d`, `v % d == 0`, `v == d`, `v >= d_a * d_b`,
  `v == d_a * d_b`, `v >= c * d` for `c in {2,4}`, `a >= b` for parameter pairs, `d <= K` for
  `K in {2,4,...,1024}`, with no-overflow and non-negativity guards (`:113-219`). A Z3 `Optimize`
  (MaxSAT, `add_soft`) session picks a minimum-cost subset that excludes every racy witness seen so far
  (`:294-314, 375-446`).
- **`bin/genie.ml:540-702`**: the loop. Run the ordinary DRF check; if racy, add the witnesses as samples
  and re-solve; if DRF, shrink (drop-clause or unsat-core, `:385-480`), then gate; if the gate rejects,
  try clause-wise weakening, else ban the combination and re-solve (CEGIS-style); iteration cap 32.
- **`cegar.ml`**: the three-tier acceptance `tier1 () && tier2 () && drf ()`.
- **`reachability.ml`**: single-thread reachability of each access under `pre AND path condition`
  (tier 1; guards against assumptions that make accesses unreachable).
- **`co_reach.ml`** with `Symbexp.translate_coreach` (`symbexp.ml:615-691`): two distinct threads each
  reach some access of the fragment, without the same-address and mode constraints (tier 2: a clearance
  must not remove a baseline co-reachable pair).
- **`access_partition.ml`**: classifies accesses as parameter-free or parameter-touching to scope the
  pool; **`tier_cache.ml`**: memoises gate results per assumption set.

Subgroup path: not used. `drf/bin/genie.ml:66-78` raises `invalid_arg "faial-genie does not support
subgroup kernels"` / `"... subgroup analysis"`, and genie calls `App.parse ... ~subgroup_size:None
~launch_contract:None` (`:1325`). `documentation/upstream-port-verification.md:21-22`: "Genie remains an
ordinary-kernel tool."

---

## 11. Tests as executable specification (selected)

- `drf/test/test_subgroup_memory_ordering.ml:106-134`, source-to-solver, 32 threads unless noted:
  unsynchronized write/read -> `not_drf`; reduction, shuffle, `mma_sync` between them -> `not_drf`;
  `__syncwarp` between them -> `drf`; `__syncwarp` with 64 threads -> `not_drf`; `__syncthreads` with 64
  threads -> `drf`.
- `drf/test/test_subgroup_obligation.ml`: goal contains `blockDim.x == 64`, `threadIdx.x$T1 < blockDim.x`,
  `blockIdx.x >= 0`, `blockIdx.x < gridDim.x`, `threadIdx.x$T1 / 32`, projected guards `i$T1 < 16`,
  index equality `i$T1 == i$T2`; globals and `params.*` members stay unsuffixed; launch-derived symbolic
  `blockDim.x == launch_block_x`, `launch_block_x > 0`; partial launch tuple fails.
- `drf/test/test_subgroup_solver.ml`: classification, constant normalisation, pre-solver positive and
  negative cases, fallback composition (`supplement_with_protocol` cannot clear a per-site alarm,
  `:869-881`).
- `drf/test/test_subgroup_uniformity.ml`: structural rules and semantic acceptance/rejection.
- `examples/drf/test.ml:152-190`: CLI expectations for the subgroup fixtures (need `cu-to-json`).

---

## 12. What each obligation needs if restated in an SMT-based deductive verifier

Directly statable as closed verification conditions (they are already first-order, quantifier-free after
negation; the universally quantified reading is `forall T1, T2, locals. hypotheses => indices differ`):

- the pairwise disjointness obligation of sections 2.3 and 3.4, given the two access predicates;
- `SameSubgroup` and the block/warp ordering predicate (division by the literal `S`);
- the invocation domain and launch facts as preconditions;
- the uniformity obligation of section 4.3 (a relational, two-instance property of a control condition).

Automation that Faial supplies and a deductive verifier's user (or a new front-end pass) would have to
supply instead:

1. **Access-set extraction**: turning the kernel body into per-access `(path condition, index)` summaries.
   Faial derives them syntactically; nothing is annotated.
2. **Two-thread reduction / projection**: automatic duplication of thread-local state and the
   shared-versus-local classification (`global_variables` / `memory_globals`). In the subgroup path this
   classification is a dataflow fact from inference.
3. **Range abstraction of loops**: iteration variables are characterised by closed-form range predicates,
   no invariants. Values updated across iterations other than the canonical induction variable are
   approximated (free variables).
4. **Read havoc / uniform reads**: data read from memory is a free variable or a versioned UF; no
   functional specification of array contents is ever needed.
5. **Phase construction**: barrier splitting, synchronized-conditional case split and loop alignment in
   the ordinary path; static site tags in the subgroup path.
6. **Delinearisation**: recovery of per-axis bounds `0 <= i_k < d_k` from a flattened index, proven or
   assumed; turns the nonlinear collision test into a linear per-axis one.
7. **Structural modular-arithmetic lemmas** (pre-solver rules).
8. **Launch-fact acquisition**: host launch-site synthesis, header parsing, catalog rows, and (ordinary
   path) abductive synthesis of preconditions by genie.
9. **Counterexample-driven verdicts**: SAT models as race witnesses with CI/DI classification; a
   deductive verifier yields only proof failure.

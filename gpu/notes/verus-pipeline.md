# Notes: Verus architecture, pass order, and extension points

Area: `source` (CODE.md, docs/internal, rust_verify, vir, air, builtin,
builtin_macros, vstd where needed for items 3-5).
Checkout: commit `bfffda99218c0bf236937175f2acd69ba9219096`, dated 2026-11-27 ("Check auto-derived
Debug impls (#3436)"). Toolchain: `rust-toolchain.toml` = `channel = "1.100.0"`, components
`rustc, rust-std, cargo, rustfmt, rustc-dev, llvm-tools`.

Conventions
- All paths are relative to `source/` unless they start with `/` or `../`.
- `file:N` = line N in that file at this commit. Everything was read from the tree, nothing from memory.
- **[verified]** = I read the cited lines. **[likely]** = inference from code I read, not executed.
  **[unverified]** = could not confirm (nothing was built or run).
- Nothing was executed: no cargo/vargo/verus runs. All "would X work" statements are inferences.

Sizes (wc -l): rust_verify/src + vir/src + air/src = 107,821 lines; builtin/src/lib.rs = 2,699;
builtin_macros/src = 12,023; vstd top-level *.rs = 31,121. Forked rustc sources vendored in the
tree: rustc_mir_build 23,587; rustc_hir_analysis 40,492; rustc_const_eval 22,758;
rustc_hir_typeck 49,670; rustc_mir_transform (3 files) 1,190; rustc_hir_typeck_closure_files 3,533;
Verus additions `rustc_mir_build_additional_files/` 4,967 and `rustc_const_eval_additional_files/` 301.

Stale-doc warning: `CODE.md:67` lists `lifetime_generate.rs` and `driver.rs:107` mentions
`lifetime.rs`; neither file exists in `rust_verify/src` at this commit. `trait_check.rs:1-2` says
"This file was previously concerned with lifetime checking of tracked code, but now all it does is
invoke the trait-conflict checker." Lifetime checking of ghost code is now done by rustc's own
`mir_borrowck` on MIR built by a forked `rustc_mir_build` (section 1.3). `CODE.md:50` says
`Context::query()`; the actual entry is `air::context::Context::command` / `check_valid`
(`air/src/context.rs:538,649`).

---------------------------------------------------------------------------------------------------

## 1. End-to-end pipeline and pass order

### 1.1 Two rustc invocations (driver)

`rust_verify/src/main.rs:27-160` parses args, builds a `Verifier`, calls `driver::run`.
`driver::run` (`rust_verify/src/driver.rs:274-383`):

1. **Pass 1 (GHOST / verification)**: rustc args + `--cfg verus_only --cfg verus_keep_ghost
   --cfg verus_keep_ghost_body` (`driver.rs:305-308`), callbacks `VerifierCallbacksEraseMacro`
   (`driver.rs:313-325`). Everything Verus does (VIR, mode check, borrow check of ghost code,
   drop check, SMT) happens inside `after_expansion` of this pass, which always returns
   `Compilation::Stop` (`verifier.rs:3129-3348`).
2. **Pass 2 (EXEC / erasure check + optional codegen)**: only if pass 1 succeeded and
   `Verifier::has_second_compile_pass()` = `self.compile || (!no_erasure_check && !no_lifetime)`
   (`verifier.rs:507-509`, `driver.rs:347-354`). Args + `--cfg verus_only --cfg verus_keep_ghost`
   (no `verus_keep_ghost_body`) (`driver.rs:193`); callbacks `CompilerCallbacksEraseMacro`, whose
   `after_analysis` returns `Continue` only if `do_compile` (`driver.rs:157-167`). This is a stock
   `rustc_driver::run_compiler` (`driver.rs:19-34`); the only query override is `hir_attr_map` when
   verifying core (`driver.rs:128-142`).

The comment block `driver.rs:68-118` gives the intended interleaving (verbatim excerpt):
"GHOST: Verus HIR/THIR -> VIR conversion / GHOST: Verus mode checking / GHOST: Verus
lifetime/borrow checking for both proof and exec code ... / GHOST: If there were no lifetime/borrow
checking errors, run Verus SMT solving / EXEC: Parsing, AST construction, macro expansion (including
the Verus syntax macro, erasing ghost code) / ... / EXEC: Rust's lifetime/borrow checking for
non-ghost (exec) code / ... / EXEC: Rust compilation to machine code (if --compile is set)".

### 1.2 Pass 1 in order (`VerifierCallbacksEraseMacro::after_expansion`, verifier.rs:3129-3348)

| Step | Where | What |
|---|---|---|
| a | `verifier.rs:3050-3127` (`config`) | override rustc queries: `lower_to_hir` (hide/reveal rewrite), `lint_mod`, `check_liveness`, `rustc_hir_analysis_verus::provide`, `rustc_const_eval_verus::provide`, `rustc_mir_build_verus::verus_provide`, `mir_built` -> `rustc_mir_build_verus::builder::build_mir_inner_impl` (`3114-3124`). With `--no-lifetime`, `mir_borrowck` is stubbed out instead (`3090-3091`). |
| b | `3188-3199` | `import_export::import_crates` (deserialize `.vir` of dependencies) |
| c | `3202-3204` | `verus_items::from_diagnostic_items(tcx)`; `erase::setup_full_erasure_ctxt` |
| d | `3218-3242` | `Verifier::construct_vir_crate` (below) |
| e | `3247-3294` | `trait_check::check_trait_conflicts` (unless `--no-trait-conflicts`) |
| f | `3301-3303` | `run_lifetime_checks_on_verus_aware_items` -> `tcx.ensure_ok().mir_borrowck(def_id)` per verus-aware body (`3360-3388`) |
| g | `3314-3342` | `mir_drops::check_drops` (if `check_drops && !no_lifetime`) |
| h | `3344-3345` | `finish_verus` -> `Verifier::verify_crate` -> `verify_crate_inner` (SMT) (`3390-3422`, `2647-2665`) |

`construct_vir_crate` (`verifier.rs:2667-2884`), in order:
1. crate-name uniqueness and "no lang items" checks (`2696-2734`).
2. `external::get_crate_items` (`2761`): classifies every Item/ImplItem/TraitItem/ForeignItem as
   `VerusAware{module_path, const_directive, external_body, external_fn_specification}` or
   `External{..}` (`external.rs:78-89`, algorithm `external.rs:1-37`).
3. `erase::setup_verus_aware_ids` (`2765-2769`), then `rust_to_vir::crate_to_vir` (`2778`):
   produces a `PreCrate` = `KrateX` *without functions* + per-item `FunctionOrConstInfo` holding
   `FunctionStub`s (`query.rs:26-39`, `rust_to_vir.rs:540-839`).
4. `Query::new` + `set_global_query` (`2798-2807`), then `rustc_hir_analysis_verus::check_crate(tcx)`
   (`2809`) i.e. rustc type checking of everything, with ghost code present.
5. `query.get_exportable_crate()` (`2815`) forces the per-function pipeline for every function,
   `export_crate` writes `.vir` (`2823-2829`), `query.get_merged_crate()` (`2831`),
   optional `vir::safe_api::check_safe_api(&merged_crate)` (`2839-2841`), then
   `self.vir_crate = Some(merged_crate)` (`2843`).

Per-function, demand-driven (`Query::_compute_checked_function`, `query.rs:488-546`), in order:
`finish_item` (HIR -> VIR `Function`, `query.rs:420-468`) ->
`vir::traits::demote_external_traits_function_calls` (`502`) ->
`vir::well_formed::check_function` (`509`) ->
`vir::autospec::resolve_autospec_in_function` (`530`) ->
`vir::modes::check_function` (`535`), which returns
`(Function, ErasureModes, Option<ResolutionInfo>)`.
The same query is triggered lazily by rustc: `thir_body` on a verus-aware body calls
`erase::prepare_local_def_id` (`erase.rs:564-604`) which calls
`query.get_erasure_modes_for_def_id` (`query.rs:674-692`) and installs a `VerusErasureCtxt`.

Crate-level VIR passes (`query.rs:554-670`):
- `_compute_exportable_crate`: collect checked functions; `set_krate_dyn_compatibility`;
  `vir::ast_sort::sort_krate`; `krate_merge_arch`; `vir::well_formed::check_crate_final`;
  `finish_dyn_compatability_checks`.
- `_compute_merged_crate`: `vir::ast_simplify::merge_krates` (with imported crates);
  `vir::prune::prune_krate_for_module_or_krate`; `vir::traits::demote_external_traits`;
  `vir::traits::inherit_default_bodies`; `vir::resolution_inference::krate_infer_resolution`
  (inserts `assume(has_resolved(..))` for the prophecy encoding of `&mut`);
  `vir::well_formed::check_crate_merged` (which runs `recursive_types::check_recursive_types`,
  `well_formed.rs:2380-2382`).

`verify_crate_inner` (`verifier.rs:2047-2645`):
`check_ast_flavor::check_krate` (debug builds only, `2064-2065`) ->
`vir::context::GlobalCtx::new` (`2080-2094`; builds the function call graph and SCC order,
`vir/src/context.rs:337-767`) -> `vir::recursive_types::check_traits` (`2095`) ->
`vir::ast_simplify::simplify_krate` (`2096`) -> `buckets::get_buckets` (`2138`; one bucket per
module, plus one per `#[verifier::spinoff_prover]` function, `buckets.rs:86-119`) -> worker threads
(`2157-2557`) each calling `verify_bucket_outer`.

`verify_bucket_outer` (`verifier.rs:1939-2044`):
`prune_krate_for_module_or_krate` (`1958`) -> `vir::context::Ctx::new` (`1982`) ->
`vir::ast_to_sst_crate::ast_to_sst_krate` (`2004`; AST -> SST for every visible function, then
`sst_elaborate` passes, `ast_to_sst_crate.rs:11-73`) -> `vir::poly::poly_krate_for_module` (`2022`;
inserts Box/Unbox coercions) -> `verify_bucket` (`2025`).

`verify_bucket` (`verifier.rs:1329-1937`): starts an AIR context with the prelude (`1359`), sends
"bucket context" command batches (fuel, trait decls, datatypes, trait bounds, ...; `1405-1437`) and
one `func_name_to_air` batch per function (`1447-1461`), then iterates
`OpGenerator` (`commands.rs:65-116`) over call-graph SCCs. For each SCC
(`commands.rs:136-180`): `Context(ReqEns)` ops from `func_decl_to_air`, `Query(SpecTermination)`
ops from `func_axioms_to_air`, `Query(Body(Normal))` and `Query(Body(CheckApiSafety))` from
`func_sst_to_air`, and only afterwards the `Context(SpecDefinition|Broadcast|TraitImpl)` axioms
("only sound at the end of the SCC", `commands.rs:156-158`).

### 1.3 Where VCs are generated, per function

AST -> SST, `vir/src/ast_to_sst_func.rs`:
- `function_to_sst` (`1057-1151`) builds one `FunctionSst` with up to three independent bodies:
  `exec_proof_check`, `recommends_check`, `safe_api_check` (each `Option<Arc<FuncCheckSst>>`,
  `vir/src/sst.rs:464-466`), plus `decl: FuncDeclSst` (req/ens as pure exps) and
  `axioms: FuncAxiomsSst`.
- `func_def_to_sst` (`764-1055`): lowers `requires` into `reqs` (`854-863`), the invariant mask into
  `state.mask` (`865-870`), the atomic-update preamble (`872-930`), the unwind spec (`932-935`),
  `ensures` with params redirected to the pre-state (`944-967`), the body via
  `expr_to_one_stm_with_post` (`975`), then `recursion::check_termination_stm` (`1006-1023`).
  Result (`sst.rs:403-414`):
  ```rust
  pub struct FuncCheckSst {
      pub reqs: Exps,
      pub return_opaque_type_eqs: Arc<Vec<(Typ, Typ)>>,
      pub post_condition: Arc<PostConditionSst>,
      pub unwind: UnwindSst,
      pub body: Stm,
      pub local_decls: Arc<Vec<LocalDecl>>,
      pub local_decls_decreases_init: Stms,
      pub statics: Arc<Vec<Fun>>,
  }
  ```

SST statement forms (`vir/src/sst.rs:212-328`), complete list: `Call{fun, resolved_method, mode,
is_trait_default, typ_args, args, split, dest, assert_id, body}`, `Assert(Option<AssertId>,
Option<Message>, Exp)`, `AssertBitVector`, `AssertQuery`, `AssertCompute`, `Assume(Exp)`,
`Assign{lhs: Dest, rhs: Exp}`, `Fuel`, `RevealString`, `RevealByteString`, `DeadEnd(Stm)`,
`Return{..}`, `BreakOrContinue{label,is_break}`, `If(Exp, Stm, Option<Stm>)`,
`Loop{loop_isolation, pre_stms, is_for_loop, id, label, cond, body, invs, decrease, typ_inv_vars,
modified_vars, au_branch_bool, pre_modified_params_incl, pre_modified_params_excl,
known_no_back_edge}`, `OpenInvariant(Stm)`, `ClosureInner{..}`, `Air(Arc<String>)`, `Block(Stms)`.
SST expressions `ExpX` (`sst.rs:122-172`) are pure. L-values are `ExpX::Loc(..)` built only from
`VarLoc`, `Field`, `MutRefCurrent`, and `Binary(BinaryOp::Index(kind), base, idx)` (`sst.rs:133-139`).

SST -> AIR:
- `vir/src/sst_to_air_func.rs`: `func_name_to_air` (`538-609`), `func_decl_to_air` (`611-778`;
  declares predicates `req%f`, `ens%f`, `open_inv%f_i`, `no_unwind_when%f` each with one axiom
  `forall params. pred(params) == conjunction-of-clauses`, via `req_ens_to_air` `414-533`),
  `func_axioms_to_air` (`790-981`; spec function definition axioms guarded by fuel, and the
  termination-check queries), `func_sst_to_air` (`983-1002`) -> `sst_to_air::body_stm_to_air`.
- `vir/src/sst_to_air.rs::body_stm_to_air` (`3010-3243`): declares type params and locals
  (`3062-3086`), sets fuel, converts ensures, then `stm_to_stmts` on the body (`3137`), prepends
  `Snapshot(SNAPSHOT_PRE)` (`3139`), adds parameter typing invariants and each `requires` as a local
  axiom (`3146-3159`), and emits ONE query for the function body (`3220-3229`):
  ```rust
  let query = Arc::new(QueryX { local: Arc::new(local), assertion });
  let commands = vec![Arc::new(CommandX::CheckValid(query))];
  state.commands.push(CommandsWithContextX::new(
      ctx.fun.as_ref().expect("function expected here").current_fun.clone(),
      func_span.clone(),
      "function body check".to_string(),
      Arc::new(commands),
      if is_nonlinear { ProverChoice::Nonlinear } else { ProverChoice::DefaultProver },
      is_integer_ring || is_nonlinear,
  ));
  ```
  Additional queries per function: one per `loop_isolation` loop (`2829-2841`, "while loop"),
  one per `assert ... by(nonlinear_arith)` (`2176-2191`), bit-vector queries (`2197-2215`).
- `stm_to_stmts` (`1843-2529`), the statement rules:
  - Call (`1847-2036`): `assert req%f(args)` with error `PRECONDITION_FAILURE` (`1877-1909`);
    unwind obligation (`1911-1965`); optional snapshot; inline the call `body` (atomic call,
    `1970-1973`); `havoc dest` (`1996-2005`); `assume ens%f(args, dest)` (`2015-2019`); optional
    generic `call_requires/call_ensures` facts (`1886-1898`, `2020-2034`).
  - `Assert` -> AIR `Assert(assert_id, error, None, expr)` (`2051-2066`).
  - `Return` -> assert each ensures, then `assume false` if inside body (`2070-2161`).
  - `Assign` (non-init) -> AIR `Assign(base_var, functional-update-expr)` (`2224-2304`); array/slice
    element writes become `array_update/slice_update(base, idx, value)` applications
    (`2246-2276`), i.e. arrays are values, not heap locations.
  - `If` -> `Switch([assume c; then], [assume !c; else])` (`2425-2441`).
  - `Loop` -> `loop_to_stmts` (`2550-2888`); the two encodings are documented verbatim at
    `2633-2677` (isolated: outer query does `assert invs; havoc modified_vars; assume invs_exit`,
    a spun-off query does `assume invs_entry; body; assert invs_entry`).
  - `OpenInvariant(body)` -> body lowered with unwinding forbidden (`2453-2468`).
- AIR (`air/src/ast.rs:233-254`): `StmtX = Assume | Assert | Havoc | Assign | Snapshot | DeadEnd |
  Breakable | Break | Block | Switch`; `QueryX { local: Decls, assertion: Stmt }` (`281-286`);
  `CommandX = Push | Pop | SetOption | Global(Decl) | CheckValid(Query) | CheckSingular`
  (`300-311`).
- `air::context::Context::check_valid` (`air/src/context.rs:538-581`): typecheck ->
  `var_to_const::lower_query` (SSA-style versioned constants) -> `block_to_assert::lower_query`
  (weakest precondition, rules at `air/src/block_to_assert.rs:7-78`: `wp(assume Q, P) = Q ==> P`,
  `wp(assert Q, P) = Q /\ P`, `wp(s1; s2, P) = wp(s1, wp(s2, P))`, `Switch` = conjunction with a
  label) -> `smt_verify::smt_check_query` (asserts the negation with per-assert labels, `check-sat`,
  maps `sat` labels back to error messages; `air/src/smt_verify.rs:656-706`).
- Results come back as `ValidityResult::{Valid, Invalid(model, error, assert_id), Canceled,
  TypeError, UnexpectedOutput}` and are handled in `Verifier::check_result_validity`
  (`verifier.rs:771-1018`); on `Invalid` it calls `check_valid_again` up to `--multiple-errors`
  times (`971-993`). The model is not printed (`Invalid(Some(_air_model), ..)`, `927`).

Summary of how specs become solver queries: `requires`/`ensures` of every function become
uninterpreted predicates with defining axioms in the shared context; the body query assumes the
function's own `requires` as local axioms, asserts callees' `req%` and assumes callees' `ens%` at
each call, and asserts the function's `ensures` at each return; loop invariants are asserted at
entry/back-edge and assumed after a havoc of modified variables. One function = one main SMT query
plus one per isolated loop / dedicated-prover assert, sharing one Z3 process per bucket (push/pop).

---------------------------------------------------------------------------------------------------

## 2. Extension points

### 2.1 Attributes (`#[verifier::...]`, `#[verus::internal(...)]`, `#[verus::trusted]`)

- Parsing: `rust_verify/src/attributes.rs`. `attr_to_tree` (`137-210`) recognizes tool paths
  `verifier::X`, `verus::internal(X)`, `verus::X`, and bare `rustc_*`. `parse_attrs` (`449-986`)
  maps `AttrTree` to `enum Attr` (`245-419`, ~95 variants).
  **Unknown `verifier::` attributes are a hard error**: `_ => return err_span(span, "unrecognized
  verifier attribute")` (`attributes.rs:790`); same for `verus::internal` (`943-945`).
- Consumption: `get_verifier_attrs_maybe_check` (`1518-1685`) folds `Attr`s into
  `struct VerifierAttrs` (`1317-1381`); `get_external_attrs` (`1439-1502`) into `ExternalAttrs`
  (`1299-1315`) used by `external.rs`. Function-level attributes are then copied into
  `vir::ast::FunctionAttrsX` (`vir/src/ast.rs:1576-1652`) in `rust_to_vir_func.rs`
  (e.g. `is_external_body: vattrs.external_body`, `rust_to_vir_func.rs:1597`).
- Tool registration: the driver adds `-Zcrate-attr=register_tool(verus)`, `register_tool(verifier)`,
  `register_tool(verusfmt)` and a list of `feature(...)` crate attrs to every verified crate
  (`rust_verify/src/config.rs:518-560`).
- CODE.md recipe (`CODE.md:335-339`): "1. Define in `rust_verify/src/attributes.rs` 2. Handle in
  appropriate converter (`rust_to_vir_func.rs`, `rust_to_vir_adts.rs`) 3. Add tests in
  `rust_verify_test`".
- Under an ordinary compiler the `verus!` macro strips `verus::`/`verifier::` attributes
  (`builtin_macros/src/syntax.rs:604-613`); attributes written outside `verus!` must be written as
  `#[cfg_attr(verus_keep_ghost, verifier::...)]` (the pattern used throughout `builtin/src/lib.rs`,
  e.g. `502-504`).
- Rust attributes Verus refuses on verus-aware items unless
  `#[verifier::assume_unsupported_attributes]` (`attributes.rs:1748-1811`):
  `link_section, ffi_const, ffi_pure, export_name, naked, no_mangle, force_target_feature`
  (flagged unsafe) and `default_lib_allocator, eii_declaration, eii_impl, marker, rustc_always_gca`.
  `assume_unsupported_attributes` is itself rejected under `--no-cheating` (`1759-1765`).

### 2.2 How builtin functions / primitives are recognized

- Declaration side: `builtin/src/lib.rs` (crate `verus_builtin`, `#![cfg_attr(not(verus_verify_core),
  no_std)]`, line 1). Each builtin is an ordinary Rust fn with
  `#[cfg(verus_keep_ghost)] #[rustc_diagnostic_item = "verus::verus_builtin::NAME"] #[verifier::MODE]`
  and an `unimplemented!()` body, e.g. `requires` (`builtin/src/lib.rs:39-44`):
  ```rust
  #[cfg(verus_keep_ghost)]
  #[rustc_diagnostic_item = "verus::verus_builtin::requires"]
  #[verifier::proof]
  pub fn requires<A>(_a: A) { unimplemented!(); }
  ```
  vstd items needing compiler knowledge use the same mechanism with prefix `verus::vstd::`
  (e.g. `vstd/atomic.rs:1044`, `vstd/invariant.rs:365`).
- Recognition side: `rust_verify/src/verus_items.rs`. `verus_items_map()` (`505-814`) is a fixed
  table from diagnostic-item name to `enum VerusItem` (`459-495`). `from_diagnostic_items`
  (`823-865`) walks `tcx.all_diagnostic_items(())`; a name starting with `verus::verus_builtin` or
  `verus::vstd` that is not in the table panics: `panic!("unexpected verus diagnostic item {}",
  name)` (`832-835`). Rust std items are recognized by lang item or by stable path string limited to
  the real `core`/`alloc` crates (`get_rust_item`, `968-1031`; `get_rust_item_str`, `1038-1109`).
  Consequence: a crate outside this repository cannot register a new compiler-recognized primitive
  without editing `verus_items.rs`.
- Dispatch: `fn_call_to_vir::fn_call_to_vir` (`rust_verify/src/fn_call_to_vir.rs:45-148`) looks up
  `bctx.ctxt.get_verus_item(f)`; all items except `Vstd(..) | Marker | BuiltinType | External |
  ConstrainType` go to `verus_item_to_vir` (`101-121`, `507ff`), which builds dedicated VIR nodes
  (e.g. `HeaderExprX::Requires`, `ExprX::AssertAssume`, `UnaryOpr::IntegerTypeBound`).
- Block-shaped constructs are recognized structurally from macro output: e.g.
  `open_atomic_invariant!` expands to `#[verifier::invariant_block] { let (guard, mut inner) =
  open_atomic_invariant_begin(credit, inv); body; open_invariant_end(guard, inner); }` and
  `invariant_block_to_vir` pattern-matches exactly that shape into
  `ExprX::OpenInvariant(credit, inv, binder, body, atomicity)`
  (`rust_verify/src/rust_to_vir_expr.rs:1479-1717`).
- Second recognition mechanism inside `vir` (no rustc): by VIR path, e.g. `SpecialPaths` in
  `vir/src/modes.rs:464-503` (`path_as_vstd_name(..)`), and
  `fun!(CrateId::Vstd => "future", "FutureSpec"; "view")` (`vir/src/ast_to_sst_func.rs:300-310`).
  `CrateId` distinguishes only `Internal | Core | Alloc | Vstd | Id(name, stable_id)`
  (`vir/src/ast.rs:25-38`).
- Erasure must also know each builtin: `erase::full_erasure_erases_call` is an exhaustive match
  over `VerusItem` (`rust_verify/src/erase.rs:608-670`).

### 2.3 Where a new whole-function analysis could be attached, and how it reports

Diagnostics API: `vir::messages::{error, error_with_label, warning, note, ...}` build a
`Message` with spans/labels/help (`vir/src/messages.rs:288-560`); they are surfaced through
`air::messages::Diagnostics::{report, report_as, report_now}` (`air/src/messages.rs:36-56`),
implemented by `Reporter` (rustc diagnostics, `verifier.rs:70-200`) and `QueuedReporter`
(worker threads, `verifier.rs:211-283`). Passes that return `Result<_, VirErr>` get reported by
their caller.

Existing attachment points (each is a precedent, see 2.4):

| # | Level / data available | Hook | Precedent |
|---|---|---|---|
| A | HIR, whole crate | `rust_to_vir::crate_to_vir` (`rust_to_vir.rs:599-601`) | `no_cheating::check_trust` |
| B | VIR-AST, one function, before modes | `vir::well_formed::check_function` (`well_formed.rs:1049`) via `query.rs:509` | early-exit check (`well_formed.rs:641-642`) |
| C | VIR-AST, one function, with modes | `vir::modes::check_function` (`modes.rs:4350-4406`) via `query.rs:535` | atomicity collector |
| D | VIR-AST, merged crate, modes + resolution done | `verifier.rs:2839-2841` | `vir::safe_api::check_safe_api(&Krate) -> Result<(), VirErr>` |
| E | VIR-AST -> SST lowering state | `ast_to_sst::State` field (`ast_to_sst.rs:76-136`) | `mask: Option<MaskSet>` emitting `StmX::Assert` |
| F | SST, one function, rewrite | `sst_visitor::map_stm_visitor` | `recursion::check_termination` (`recursion.rs:386-491`) |
| G | SST, extra independent body + extra query kind | `FunctionSstX.safe_api_check`, `Style::CheckApiSafety` | `safe_api.rs`, `commands.rs:23-30,129-134,146` |
| H | SST->AIR and solver results, read-only | `-V observer=<name>` | `vir_observer.rs`, `air_observer.rs`, `query_result_observer.rs` |
| I | rustc MIR after borrowck, whole crate | `verifier.rs:3314-3342` | `mir_drops::check_drops` |

Details that matter for choosing a level:
- **SST has no exec/ghost distinction on expressions or assignments.** `SpannedTyped<ExpX>` carries
  only `span, typ, x` (`vir/src/ast.rs:887-892`); mode appears only on `StmX::Call.mode`,
  `ParX.mode`, `FunctionSstX.mode` (`sst.rs:178-182,220,447`). Ghost statements (proof blocks,
  ghost `let`, lemma calls) are interleaved with exec statements in `FuncCheckSst.body`.
- In VIR-AST, ghost regions are explicit: `ExprX::Ghost { alloc_wrapper, tracked, expr }`
  (`ast.rs:1283-1288`), `StmtX::Decl { mode: Option<(Mode, DeclProph)>, .. }` (`1479-1485`),
  `ExprX::ReadPlace(Place, UnfinalizedReadKind)` with `ReadKind::{Move, Copy, ImmutBor, Unused,
  Spec, SpecAfterBorrow}` (`1319,1356-1372`), `ExprX::Assign { place, rhs, op, typ, resolve }`
  (`1225`), `PlaceX::{Field, DerefMut, ModeUnwrap, Index(Place, Expr, ArrayKind, BoundsCheck),
  Local, Temporary, WithExpr, UserDefinedTypInvariantObligation}` (`1423-1466`). Per-use modes are
  produced by mode checking as side tables keyed by span id: `ErasureModes { local_modes,
  binder_modes, ctor_modes }` (`modes.rs:437-446`) and `ResolutionInfo { read_kind_finals,
  var_modes, temporary_modes, typ_inv_info, dual_mode }` (`modes.rs:4395-4401`).
- Per-memory-access obligations already exist at one place: array/slice element places.
  `ast_to_sst::place_to_exp_pair_rec`, case `PlaceX::Index(p, idx, kind, bounds_check)`
  (`ast_to_sst.rs:4637-4677`) emits `StmX::Assert(index in bounds)` then `StmX::Assume(..)` using
  `place_preconditions::sst_index_bound` (`place_preconditions.rs:73-82`, message "precondition not
  met: index in bounds for this access"). `Vec` indexing is NOT a place; it is a call
  (`ast.rs:1436-1448`: "Array and Slice need to be handled as Place nodes, while Vec indexing (and
  others) needs to be handled as method calls").
- A syntactic may-overlap test on SST l-values exists: `sst_vars::locs_may_overlap(loc1, loc2)`
  (`sst_vars.rs:127-222`); it compares base variable and field path and treats any two indices of
  the same array as overlapping (`209-215`).
- Visitors: `vir::ast_visitor` is `pub mod` with public `expr_visitor_check`, `map_expr_visitor`,
  `ast_visitor_check` (`ast_visitor.rs:1708,1824,2027`); `sst_visitor` and `ast_to_sst` are private
  modules (`vir/src/lib.rs:33,75`) with `pub(crate)` functions, so an SST pass has to live in the
  `vir` crate. `vir` must not depend on rustc (`vir/src/lib.rs:27`).
- MIR level: the MIR available through rustc queries in pass 1 is built by the Verus fork with
  "normal erasure": spec code erased, proof (tracked) code kept, erased values replaced by calls to
  `erased_ghost_value::<T>(..)`; const-eval uses a separate "full erasure" MIR
  (`rustc_mir_build_additional_files/verus.rs:149-176`,
  `rustc_const_eval_additional_files/verus.rs:1-13`). `mir_drops.rs:41-44`: "The MIR this pass reads
  is the one Verus builds for lifetime checking. It has no drops of tracked or ghost variables ...
  Its drops are the compiled program's." It is only available when lifetime checking is on
  (`verifier.rs:3314`).
- Observer interface (added 2026-10-28, commit 060d715d): `VirObserver` callbacks
  `on_krate, on_havoc, on_assign, on_variable_def, on_for_loop, on_quantifier_binder,
  on_reveal_string, on_span_resolver, make_assert_id, on_binder_decl, on_body_lowering_start,
  on_function_lowered` (`vir/src/vir_observer.rs:32-78`); `AirObserver` `on_query_start,
  on_query_lowered, on_wp_version_created, on_lambda_decl, on_choose_decl, on_axiom_decl`
  (`air/src/air_observer.rs:27-73`); `QueryResultObserver::on_check_valid_result(&mut
  CheckValidResult)` where `Invalid` carries `model_defs` and a live
  `eval_bool_expr: &mut dyn FnMut(&Expr) -> Option<bool>` (`air/src/query_result_observer.rs:18-59`).
  Observers are compiled in and selected by name in `rust_verify/src/observers.rs:8-44`
  (only `test`, `air-only`, `query-result-only`, `vir-only` exist). They cannot add obligations.
- Raw AIR escape hatch: builtin `inline_air_stmt(&str)` -> `ExprX::AirStmt` -> `StmX::Air` parsed
  into the query (`sst_to_air.rs:2514-2526`); only with `-V allow-inline-air`
  ("Allow the POTENTIALLY UNSOUND use of inline_air_stmt", `config.rs:138`,
  `fn_call_to_vir.rs:1094-1095`), rejected under `--no-cheating` (`config.rs:923`).
- Cross-crate limit for any body-level analysis: exported `.vir` drops bodies of all exec/proof
  functions and of non-public spec bodies (`rust_verify/src/import_export.rs:71-82`).

### 2.4 Every existing check that is not a plain VC, and how it is wired

| Check | Kind | Implementation | Wiring |
|---|---|---|---|
| External/verus-aware classification | HIR visitor | `external.rs:138-466` | `construct_vir_crate` (`verifier.rs:2761`) |
| Unsupported Rust attributes | HIR attribute scan | `attributes.rs:1748-1997` | `rust_to_vir.rs:629,662` |
| `--no-cheating` trust policy | HIR visitor | `no_cheating.rs` (537 lines) | `rust_to_vir.rs:599-601` |
| Well-formedness (per function) | VIR-AST syntactic | `well_formed.rs:1049-1793` | `query.rs:509` |
| "invariant block might exit early" | VIR-AST syntactic | `early_exit_cf.rs:19-28` | `well_formed.rs:641-642` |
| Mode checking (spec/proof/exec) | VIR-AST type-system-like | `modes.rs` (4,406 lines), `check_function` `4350` | `query.rs:535` |
| Prophecy-dependence tracking | part of modes | `Proph`, `ProphReasonKind`, `NoProphReason` (`modes.rs:57-127`) | same |
| Atomicity ("at most one atomic op in an atomic invariant block / atomic fn; no loops; no non-atomic calls") | syntactic collector inside modes | `AtomicInstCollector` (`modes.rs:836-931`); calls counted at `2046-2064`; validated at `3382`, `3439`, `4246-4252` | same |
| `atomic` function must not be recursive | call-graph | `vir/src/context.rs:731-736` | `GlobalCtx::new` |
| `decreases_by` cycle check | call-graph | `context.rs:715-730` | `GlobalCtx::new` |
| Recursive types / strict positivity | datatype graph | `recursive_types.rs:433` | `well_formed::check_crate_merged` (`query.rs:667`) |
| Trait/impl cycles | call-graph | `recursive_types::check_traits` (`874`) | `verifier.rs:2095` |
| Dyn-compatibility | VIR | `well_formed.rs:133-184` | `query.rs:598-603` |
| Resolution inference (`has_resolved`) | VIR-AST dataflow | `resolution_inference.rs` (4,285 lines) | `query.rs:665` |
| Trait-impl conflicts | generates synthetic Rust, runs a child rustc | `trait_conflicts.rs`, `trait_check.rs:267-374` | `verifier.rs:3248-3294`; driver arm `main.rs:37-45` |
| Borrow checking of proof + exec code | rustc `mir_borrowck` on MIR from forked `rustc_mir_build` with spec erased | `erase.rs` (ctx setup), `rustc_mir_build_additional_files/verus*.rs` | `verifier.rs:3301-3303,3360-3388`; queries overridden `3103-3125` |
| "Time-travel prevention" (no non-prophetic spec read of a mutably borrowed place) | shadow variables injected into THIR, enforced by borrowck | `rustc_mir_build_additional_files/verus_time_travel_prevention.rs:1-70` | via `VarErasure::Shadow` (`erase.rs:117-128`) |
| Implicit-drop check (no_unwind / atomic / invariant-block contexts) | whole-crate pass over `tcx.mir_drops_elaborated_and_const_checked` | `mir_drops.rs:204-436` | `verifier.rs:3314-3342`; flag `--no-check-drops` (`config.rs:394-396`) |
| Erasure check | second rustc run on macro-erased source | `driver.rs:183-219` | `driver.rs:347-354` |
| check-api-safety (syntactic part) | VIR-AST | `safe_api.rs:14-114` | `verifier.rs:2839-2841` (`-V check-api-safety`) |
| Invariant mask / `opens_invariants` | **VC**, driven by lowering state | `inv_masks.rs:16-373`; call sites `ast_to_sst.rs:1500-1515` (callee mask subset of caller mask), `3007-3025` (open: namespace in mask, then removed) | `state.mask` initialised in `ast_to_sst_func.rs:865-870` |
| Unwind (`no_unwind`, `no_unwind when`) | **VC** per call | `sst_to_air.rs:1911-1965`; inside invariant block `2461-2465` | `UnwindSst` in `FuncCheckSst` |
| Termination | **VC**: SST rewrite inserting `StmX::Assert` before recursive calls, plus loop `decreases` asserts | `recursion.rs:386-519`; loops `sst_to_air.rs:2364-2396,2804-2821` | `ast_to_sst_func.rs:202-211,1011-1023`; spec functions get their own `QueryOp::SpecTermination` (`commands.rs:228-231`) |
| Recommends | extra query re-lowering the same function with `checking_spec_preconditions` | `ast_to_sst_func.rs:1092-1104` | `Style::RecommendsFollowupFromError/RecommendsChecked` (`verifier.rs:1807-1814`) |
| check-api-safety (ensures part) | extra query with body replaced by `ExprX::Nondeterministic` | `safe_api.rs:166-301`, `ast_to_sst_func.rs:770-771,1106-1113` | `Style::CheckApiSafety` |
| Index bounds, overflow, shift range, union variant | **VC** emitted at the operation | `ast_to_sst.rs:4195-4242,4647-4669` | inline |

Verbatim signature of the MIR precedent (`rust_verify/src/mir_drops.rs:152-211`):
```rust
pub(crate) struct DropFinding { pub span: rustc_span::Span, pub msg: String }

pub(crate) fn check_drops<'tcx>(
    tcx: TyCtxt<'tcx>,
    krate: &Krate,
    crate_items: &CrateItems,
    verus_items: &VerusItems,
    def_id_to_vir_path: impl Fn(DefId) -> vir::ast::Path,
    verbose: bool,
) -> Vec<DropFinding>
```
and its call site reports each finding as `vir::messages::error(&spans.to_air_span(f.span), f.msg)`
with `MessageLevel::Error`, sets `encountered_vir_error`, and returns `Compilation::Stop` before
SMT verification starts (`verifier.rs:3333-3341`). It selects functions from VIR (`krate.functions`,
`f.x.mode`, `f.x.attrs.atomic`, `f.x.unwind_spec`) and reads their MIR basic blocks, finding
invariant-block extents by matching `TerminatorKind::Call` to `VerusItem::OpenInvariantBlock`
items (`mir_drops.rs:161-202`).

Verbatim rationale for the atomicity collector (`modes.rs:836-858`): "an invariant block needs to
have *at most one* atomic instruction in it ... What we're really interested in is *calls*. Any call
can either be "atomic" (if it is marked as such as its definition) or "non-atomic" (anything else).
Any non-atomic call at all is an error. It's also an error to have >= 2 atomic calls. We disallow
loops entirely."

---------------------------------------------------------------------------------------------------

## 3. `external_body`, `assume_specification`, `#[verifier::external]`, external trait specs

Classification (`rust_verify/src/external.rs:1-37, 227-236, 278-296`):
- Default state of an item is "external" unless it opts in. `opts_in_to_verus` = `verify ||
  verus_macro || external_body || external_fn_specification || external_type_specification ||
  external_trait_specification || sets_mode || size_of_global`.
- `#[verifier::external]`: item and everything nested is ignored; cannot be overridden from inside.
  Attr doc: "don't parse function; function can't be called directly from verified code"
  (`attributes.rs:259-260`).
- `#[verifier::external_body]`: "parse function to get header, but don't verify body"
  (`attributes.rs:257-258`). The item is VerusAware, nested items are external
  (`external.rs:371-379`). Allowed on fn, struct, enum, union, const, foreign fn, impl fn/const,
  trait fn (`external.rs:602-626`). In VIR: `body: None` (`rust_to_vir_func.rs:2187-2188,2466`),
  `attrs.is_external_body = true` (`1597`). Borrow checking skips such bodies (`verifier.rs:3374-3381`).
- Calling something with no VIR function: error "`{path}` is not supported (note: you may be able to
  add a Verus specification to this function with `assume_specification`)" or "cannot use function
  `{}` which is ignored because it is either declared outside the verus! macro or it is marked as
  `external`" (`vir/src/well_formed.rs:357-378`).
- Unsound opt-out: `#[verifier::assume(externals_available_without_declaration)]`
  (`attributes.rs:768-777`) makes unknown callees `CallTarget::AssumeExternal`: "unsoundly allow
  calls to exec functions with no specs, and treat them as requires true, ensures true"
  (`vir/src/ast.rs:1055-1057`); lowered to just a typing-invariant assume on the result
  (`sst_to_air.rs:2037-2050`).

`assume_specification` (guide: `docs/guide/src/reference-assume-specification.md`):
- Grammar (guide lines 27-37): `visibility? assume_specification generics? [ function_path ]
  (args...) ( -> exec_return_type )? where_clause? requires_clause? ensures_clause? returns_clause?
  invariants_clause? unwind_clause? ;`
- Expansion (`builtin_macros/src/syntax.rs:2223-2376`): a proxy
  `#[verus::internal(external_fn_specification)] unsafe fn _verus_external_fn_specification_..(args)
  -> ret { <spec header stmts>; unsafe { path(args) } }`. "We wrap the function call in an 'unsafe'
  block, since the user might be applying a specification to an unsafe function" (`2362-2363`).
  Erased entirely outside verification (`2200-2203`).
- Front end (`rust_to_vir_func.rs:1035-1288`, `handle_external_fn`): resolves the callee from the
  proxy body; the VIR `FunctionX.name` is the *real* function's path and `proxy` records the proxy
  (`vir/src/ast.rs:1736-1738`). Constraints, each with an error message in the code: must be `exec`
  (`1059-1064`, `2094-2096`); not also `external_body` (`1066-1071`); not on Verus builtins
  (`1097-1107`); signature must match exactly after equalizing early/late-bound lifetimes
  (`1208-1223`); trait bounds must match (`1247-1258`); "must be at least as visible as the function
  it provides a spec for" (`1260-1265`); cannot specify generic trait methods ("consider using
  `external_trait_specification` instead", `3326`). One spec per function: duplicate names are a
  `func_conflict_error` (`query.rs:252-266`).
- May live in a different crate than the function (guide lines 20-23).
- Foreign items (`extern { fn f(..); }`) inside verified code must be `#[verifier::external_body]`
  and then get an EMPTY spec, otherwise: "extern function cannot be checked ... either mark this
  function `#[verifier::external_body]` and use an empty specification; or mark it
  `#[verifier::external]` and use `assume_specification` to provide a spec"
  (`rust_to_vir_func.rs:3732-3752`). `assume_specification` cannot be attached to the foreign item
  itself (`3680-3682`).
- The fn ABI is ignored by the VIR translation: `FnHeader { safety, constness: _, asyncness: _,
  abi: _ }` (`rust_to_vir_func.rs:1891`). `unsafe` is allowed only on exec functions
  (`1897-1901`) and recorded as `attrs.is_unsafe`.

Types: `#[verifier::external_type_specification] struct ExT(T);` makes an external type known; add
`#[verifier::external_body]` to keep it opaque (`docs/guide/src/calling-unverified-from-verified.md:93-115`).
Caveat stated there (line 111): "Verus assumes that no type has a destructor which can panic."

External traits (`docs/guide/src/external_trait_specifications.md`):
`#[verifier::external_trait_specification] trait ExT { type ExternalTraitSpecificationFor: T; fn
m(..) -> (r: R) requires .. ensures ..; }` and
`#[verifier::external_trait_extension(SpecTrait via SpecImplTrait)]` to add spec helper functions
(attribute parsing `attributes.rs:713-733`). The guide warns that all present and future impls are
assumed to satisfy the spec, and documents the `obeys_*` pattern vstd uses.

Trust accounting: `external_body`, `assume_specification`, `assume`, `admit` are rejected by
`--no-cheating` unless under `#[verus::trusted]` (`config.rs:390-392`, `no_cheating.rs:1-6`).

Things verified code cannot contain at this commit (found while reading, relevant to intrinsics):
`static mut` ("static mut" unsupported, `rust_to_vir.rs:346-348`); inline asm ("inline-asm
expressions", `rust_to_vir_expr.rs:3971`); defining lang items (`verifier.rs:2710-2734`);
`#[panic_handler]` must be outside `verus!` or `#[verifier::external]`
(`rust_to_vir_func.rs:1766-1771`); `global_asm!` items are silently skipped (`rust_to_vir.rs:383-387`).

---------------------------------------------------------------------------------------------------

## 4. Erasure and compilation

### 4.1 Three macro expansion modes

`builtin_macros/src/lib.rs:50-81,140-163`:
```rust
enum EraseGhost { Keep, /* keep all ghost code */
                  Erase, /* erase ghost code, but leave ghost stubs */
                  EraseAll /* erase all ghost code */ }

#[cfg(verus_keep_ghost)]
pub(crate) fn cfg_erase() -> EraseGhost {
    // expands ::core::cfg!(verus_keep_ghost_body) and ::core::cfg!(verus_keep_ghost) in the user crate
    match (bool_ts.as_str(), bool_ts_stubs.as_str()) {
        ("true", "true" | "false") => EraseGhost::Keep,
        ("false", "true") => EraseGhost::Erase,
        ("false", "false") => EraseGhost::EraseAll, ...
    }
}
#[cfg(not(verus_keep_ghost))]
pub(crate) fn cfg_erase() -> EraseGhost { EraseGhost::EraseAll }
```
- Pass 1 (`verus_keep_ghost` + `verus_keep_ghost_body`) -> `Keep`.
- Pass 2, Verus's own compile (`verus_keep_ghost` only) -> `Erase`: ghost bodies gone, public
  spec/proof fns kept as stubs with `panic!()` bodies (`syntax.rs:1971-1998`).
- Any ordinary rustc/cargo build (neither cfg) -> `EraseAll`: spec/proof/axiom fns and ghost consts
  removed at item level (`syntax.rs:1947-1965`), `verus::`/`verifier::` attributes stripped
  (`syntax.rs:604-613`), requires/ensures statements dropped (`syntax.rs:1517-1526`),
  `assume_specification` items become nothing (`2200-2203`). Ghost datatypes are kept: "We can't
  erase ghost datatypes D, because they can be used as Ghost<D> or Tracked<D>" (`1966-1967`).
- So yes, `verus!` expands to plain Rust under an ordinary compiler. Supporting evidence: guide
  `docs/guide/src/cargo_verus.md:66-67` "you can still use normal `cargo` commands (e.g., `cargo
  build`) on crates and projects that include Verus annotations"; `vstd/Cargo.toml:1-4` "it may
  optionally be used for compiling an erased vstd library for linking with non-Verus Rust code"; CI
  job `../.github/workflows/ci.yml:320-331` builds vstd with plain `cargo build --manifest-path
  source/vstd/Cargo.toml --no-default-features [--features alloc]` after `cd ..` "to disable the
  source/.cargo/config.toml" (that config is what sets `--cfg verus_keep_ghost`,
  `.cargo/config.toml:4-9`).
- All unstable features in `builtin`, `builtin_macros`, `vstd` are behind `cfg_attr(verus_keep_ghost,
  feature(..))` (`builtin/src/lib.rs:3-17`, `builtin_macros/src/lib.rs:1-7`, `vstd/vstd.rs:13-36`);
  the one exception is `feature(allocator_ext)` when vstd feature `allocator` is on (`vstd.rs:16`).
- `Ghost<A>` and `Tracked<A>` are real zero-sized structs in compiled code
  (`struct Ghost<A> { phantom: PhantomData<A> }`, `builtin/src/lib.rs:502-514`), constructed by
  `Ghost::assume_new()` (`591-596`); ghost parameters therefore remain in compiled signatures as ZSTs.
- `cfg(verus_only)` is on in both Verus passes and off otherwise; the guide warns that using it for
  conditional compilation of code "can introduce **unsoundness**" (`docs/guide/src/erasure.md:32,53`).
- **Gap worth knowing**: the `EraseAll` expansion that a foreign toolchain would compile is a third
  expansion that neither Verus pass type-checks or borrow-checks (pass 2 checks `Erase`). [verified
  from the cfg logic above; consequence is my inference]

### 4.2 Erasure for borrow checking (pass 1) is not macro-based

`erase.rs:240-467` converts mode-checking results into a per-function `VerusErasureCtxt`
(`rustc_mir_build_additional_files/verus.rs:104-141`): `locals/binders: HashMap<HirId, VarErasure
{Erase, Keep, Shadow}>`, `calls: HashMap<HirId, (CallErasure, bool)>`, `bodies`, `loop_erasure`,
`local_invariant_bodies`, `no_drop_vars`. The forked THIR/MIR builder erases spec nodes, keeps proof
and exec nodes, and emits no drops for ghost variables. `docs/internal/modes.md:86-90`:
```
spec  ---> type checker ---> SMT verifier
proof ---> type checker ---> SMT verifier ---> lifetime checker
exec  ---> type checker ---> SMT verifier ---> lifetime checker ---> compiler
```

### 4.3 Targets, `no_std`, cargo-verus

- Verus has no `--target` option of its own: the complete option set is `VerusCli`
  (`rust_verify/src/config.rs:331-493`) plus `-V` keys (`125-153`). Unknown arguments are forwarded
  to rustc unchanged (`split_verus_args`, `config.rs:626-699`: `None => rustc_args.push(arg)`), and
  the same `rustc_args` feed both passes (`driver.rs:305,351`). So `--target T`, `--cfg ...`,
  `-C ...`, `-Z ...` reach rustc. [verified that they are forwarded; whether a non-host target then
  works is **unverified**]
- Standalone `verus` adds `-L dependency=<verus_root>` and `--extern verus_builtin=<root>/
  libverus_builtin.rlib`, `--extern vstd=<root>/libvstd.rlib` (`externs.rs:34-77`), i.e. host-built
  rlibs. Via cargo, "verus_builtin, vstd, etc. must be rebuilt for each via_cargo crate"
  (`main.rs:30-31`), so cargo would build them for whatever `--target` cargo is given; cargo-verus
  appends the user's extra cargo args to the `cargo build`/`check` it spawns
  (`cargo-verus/src/subcommands.rs:467-548`, `args.extend(opts.cargo_args.iter().cloned())` at 548).
  No test, CI job, or doc in the tree exercises a non-host target (grep for `--target`, `wasm32`,
  `thumbv`, `riscv` outside vendored syn/prettyplease found nothing).
- The verifier's model of the machine does not come from the target: `usize`/`isize` width is
  `ArchWordBits::Either32Or64` unless the crate says `global layout usize is size == 4|8;`
  (`rust_to_vir.rs:557,594-596`; `rust_to_vir_global.rs:111-131`; guide `reference-global.md`
  lines 54-56 "Verus assumes that the size is either 4 or 8"). Layout facts must be stated with
  `global layout T is size == n, align == m`; their static check "_only_ happens when codegen is
  run" (`reference-global.md` lines 23-30). The one place the target layout is read is constant
  sign-extension (`rust_to_vir_expr.rs:2416`, `tcx.data_layout.pointer_size()`).
- `cfg(target_*)`-conditional code is resolved by rustc before Verus sees HIR, so Verus verifies the
  configuration of the target it was run with (host by default). [likely]
- `no_std`: `verus_builtin` is `no_std` (`builtin/src/lib.rs:1`); vstd is
  `#![cfg_attr(not(feature = "std"), no_std)]` with features `default = ["std"]`, `std = ["alloc"]`,
  `alloc`, `allocator`, `strict_provenance_atomic_ptr`, `allow_panic` (`vstd/vstd.rs:5`,
  `vstd/Cargo.toml:27-33`). Modules gated on `std`: `future`, `hash_map`, `hash_set`, `thread`;
  on `alloc`: `simple_pptr` (`vstd.rs:54-98`). CI smoke-tests both `--no-default-features --features
  alloc` and `--no-default-features` builds through cargo-verus and through plain cargo
  (`../.github/workflows/ci.yml:270-331`); `vstd_build` has `--no-std`/`--no-alloc`
  (`vstd_build/src/main.rs:48-51,144-151`). `--no-vstd` exists ("Do not load or link against the
  vstd library", `config.rs:422-424`). A user crate with `#![no_std]` appears in a test
  (`rust_verify_test/tests/reserved_crate_names.rs:120-135`).
- cargo-verus (`docs/CARGO-VERUS.md`): "a thin wrapper that translates Cargo metadata and user
  arguments into environment variables, then invokes `cargo build` with the `RUSTC_WRAPPER`
  environment variable set to the `verus` binary" (lines 13-16). Crates opt in with
  `[package.metadata.verus] verify = true`; other crates are passed straight to rustc
  (`rust_verify/src/cargo_verus.rs:30-105`, `main.rs:91-101`). Dependencies' specs travel as
  `lib*.vir` next to the rlib (`CARGO-VERUS.md` lines 181-207).

### 4.4 What is pinned to 1.100.0

- `rust_verify` is a rustc driver: `#![feature(rustc_private)]` and `extern crate rustc_driver,
  rustc_hir, rustc_middle, rustc_mir_build, rustc_trait_selection, ...` (`rust_verify/src/lib.rs:1-27`);
  it sets `RUSTC_BOOTSTRAP=1` (`main.rs:150`).
- It links forked copies of `rustc_mir_build`, `rustc_hir_analysis`, `rustc_const_eval`
  (workspace deps `rustc_mir_build_verus`, `rustc_hir_analysis_verus`, `rustc_const_eval_verus`,
  `Cargo.toml:96-98`), plus files copied from `rustc_hir_typeck` (`upvar.rs`,
  `expr_use_visitor.rs`) and `rustc_mir_transform` (`ctfe_limit.rs`, `promote_consts.rs`,
  `required_consts.rs`). A full copy of `rustc_hir_typeck` is vendored (commit c30b787a) but I found
  no `verus` edits in it and no workspace dependency on it [verified by grep; its role is
  **unverified**]. Updating requires `tools/update-rustc-forks.sh <rust-repo> <old> <new>` and
  resolving conflicts (`docs/internal/version-bumping.md`).
- Verus-recognized items use rustc internals: `rustc_diagnostic_item`, `register_tool`,
  `-Zcrate-attr`, and nine unstable features injected into every verified crate (`config.rs:542-555`).
- Release toolchain manifests are per-release (`cargo-verus/toolchain-manifests/*.toml`); CI pins
  `toolchain: 1.100.0` (`../.github/workflows/ci.yml:36,67,133,153,193,252,294,360`); solver versions are checked against
  `cargo_verus_toolchains::external_deps::{Z3_VERSION, CVC5_VERSION}` (`verifier.rs:1380-1389`;
  BUILD.md says Z3 4.16.0).
- Consequences for another toolchain or backend [likely, not executed]:
  - Verification (pass 1) cannot run under any other rustc: the driver and the forks are compiled
    against 1.100.0's `rustc-dev`.
  - Pass 2 codegen runs in the same process with the same `rustc_driver`; a `-Zcodegen-backend=`
    dylib would be forwarded as a rustc arg but would have to be built against exactly this rustc.
  - Because of `EraseAll`, the same source can be compiled by a different toolchain without Verus,
    provided that toolchain can compile `verus_builtin`, `verus_builtin_macros` (and its deps
    `verus_syn`, `verus_prettyplease`, `synstructure`), `verus_state_machines_macros` and `vstd` in
    erased form. Whether a given GPU toolchain accepts those crates is **unverified**.
  - rustc 1.100's own `extern "gpu-kernel"` ABI is visible in the vendored typeck:
    `CanonAbi::GpuKernel` -> "functions with the "gpu-kernel" ABI cannot be called" / "must be
    launched on the GPU by the runtime" (`rustc_hir_typeck/src/callee.rs:215-216`,
    `rustc_hir_typeck/src/diagnostics.rs:1289-1295`). Verus's VIR translation ignores the ABI
    (`rust_to_vir_func.rs:1891`); whether such a function verifies end to end is **unverified**.

---------------------------------------------------------------------------------------------------

## 5. Relational properties, other threads' state, prophecy, logical atomicity

### 5.1 Relational / two-run / hyperproperties
None. Case-insensitive grep over the whole repository (excluding build output and `.git`) for `hyperpropert`, `two-run`, `product program`, `noninterference`,
`non-interference`, `self-composition`, `2-safety`, `constant-time`, `information flow` returned no
file; `relational` occurs only in two URLs to Leaf's `protocol_relational.v`
(`vstd/resource/storage_protocol.rs:19`, `vstd/resource/trusted/protocol.rs:21`). Every query is
about one execution of one function body (`sst_to_air.rs:3220-3229`). What exists that can state a
property of two *values* is ordinary quantification in spec code (`forall|i, j| ...`) and spec
functions; there is no construct that names two executions of the same exec code.

### 5.2 Spec-level access to another thread's state
None directly. The concurrency model is ownership of ghost permissions:
- `vstd/thread.rs`: `spawn<F, Ret>(f: F) -> JoinHandle<Ret>` with `requires f.requires(())`,
  `ensures forall|ret: Ret| handle.predicate(ret) ==> f.ensures((), ret)` (`106-116`);
  `JoinHandle::join` (`27-33`); `ThreadId`; `tracked struct IsThread` (`!Send`, `!Sync`) with
  `axiom fn agrees(tracked self, tracked other: IsThread) ensures self@ == other@` (`147-178`);
  `thread_id() -> (ThreadId, Tracked<IsThread>)` (`199-207`); `ThreadShareable<V>` (`215-271`).
  The whole module is `#[cfg(feature = "std")]` (`vstd/vstd.rs:96-97`).
- Shared mutable state is reached through `AtomicInvariant<K, V, Pred>` / `LocalInvariant<K, V, Pred>`
  (`vstd/invariant.rs:123,164`) opened with `open_atomic_invariant!` / `open_local_invariant!`,
  permission-carrying atomics `PAtomicU64` etc. whose operations are `#[verifier::atomic]
  #[verifier::external_body]` and take `Tracked<&mut PermissionU64>` (`vstd/atomic.rs:150-260`),
  `PCell`/`PointsTo` (`vstd/cell/`, `vstd/raw_ptr.rs`), and tokenized state machines
  (`state_machines_macros`, `vstd/tokens.rs`).
- A thread-local program counter, "the other thread's local i", or a scheduler is not expressible
  in spec code; there is no builtin thread-index.

### 5.3 Prophecy
- Language level: `#[verifier::prophetic]` on spec fns (`attributes.rs:746`,
  `FunctionAttrsX.prophecy_dependent`, `ast.rs:1614`); `DeclProph::{Default, Prophetic,
  DelayedInfer}` on ghost lets (`ast.rs:1488-1495`); builtins `mut_ref_future`, `final_`,
  `after_borrow`, `has_resolved` (`builtin/src/lib.rs:2643-2686`). Mutable references are encoded
  with a prophesied final value (`TypX::MutRef`, `UnaryOp::MutRefCurrent/MutRefFuture`,
  `ast.rs:349,481-482`; `vstd/proph.rs:106-145`).
- Mode checker tracks prophecy dependence (`modes.rs:57-127`) and forbids prophetic values in:
  non-prophetic spec fn bodies, returns, exec/proof fn call arguments, `decreases`, non-spec decls,
  assignments to non-prophetic places, mutable borrows, indices, loop conditions, `Ghost`/`Tracked`
  wrappers, let-else, open-invariant arguments (`NoProphReason`, `modes.rs:91-108`).
- Commit c9018735 (2026-11-27) "Make call_ensures (etc.) all prophetic": a
  `CallTarget::BuiltinSpecFun` (`call_requires`, `call_ensures`, `call_opens_invariants`,
  `default_ensures`) now yields `Proph::Yes(ProphReasonKind::ClosureSpecFun(name))` instead of
  `Proph::No` (`modes.rs:2134-2147`); `FnWithRequiresEnsures::{requires, ensures,
  opens_invariants}`, `cloned`, `strictly_cloned`, `obeys_clone_eq` are marked
  `#[verifier::prophetic]` in `vstd/pervasive.rs`.
- Library (`vstd/proph.rs`, 295 lines): `Prophecy<T: Structural>` with `uninterp spec fn view`,
  `exec fn new()`, `exec fn resolve(self, v: &T) ensures self@ == v` (all `external_body`, exec-only
  resolution, value not tracked as prophetic; `166-192`); `tracked struct ProphecyGhost<T>` with
  `#[verifier::prophetic] uninterp spec fn value`, `axiom fn new`, `axiom fn resolve(tracked self,
  value: T) ensures self.value() == value`, `resolve_dependent{,_2,_3}` (`208-260`);
  `ProphecySeq<T>` with `resolve_cons`, `resolve_nil` (`262-293`). The module doc (`1-146`) explains
  the two soundness issues (cyclic resolution; unbounded prophecies vs. termination).

### 5.4 Logically atomic specifications
Two generations coexist:
- Library-only, HOCAP style: `vstd/logatom.rs` (140 lines): traits `ReadOperation`, `MutOperation`,
  `ReadLinearizer<Op>`, `MutLinearizer<Op>` with `proof fn apply(tracked self, op, tracked r: &mut
  Op::Resource, new_state, e) -> (tracked out: Self::Completion) requires self.pre(op),
  op.requires(..) ensures op.ensures(..), self.post(..) opens_invariants self.namespaces()`
  (`99-138`). Added by commit 764f5c48 (2025-04-22), 148 lines, no compiler change.
- Built into the language, TaDA/Iris style (commit af0dcbef, 2026-07-15; guide `logatom*.md`, marked
  "**This feature is experimental**"): function signature clause
  ```
  exec fn function(px: PX) -> (py: PY)
      atomically (atomic_update) {
          type PredType,
          (ax: AX) -> (ay: AY),
          requires atomic_pre(px, ax),
          ensures atomic_post(px, ax, ay),
          outer_mask [...], inner_mask [...],
      },
      requires private_pre(px),
      ensures private_post(px, ax, ay, py),
  ```
  (`docs/guide/src/logatom-spec.md` lines 6-22). Pieces: `vstd::atomic::AtomicUpdate<X, Y, Pred>`
  with prophetic `resolves()`, `input()`, `output()` and `req/ens/outer_mask/inner_mask`
  (`vstd/atomic.rs:764-830`); `Resolution<X, Y, Pred>` and `axiom fn agree` (`848-878`);
  `trait UpdatePredicate<X, Y>` (`916-932`); `UpdateControlFlow {Commit, Abort}`, `UpdateTry`,
  `Commit<T>` (`935-1008`); macros `try_open_atomic_update!`, `open_atomic_update!`,
  `peek_atomic_update!` (+ `_in_proof`) (`1066-1213`); call syntax `f(args) atomically |update| {
  ... }`. Compiler support: `HeaderExprX::AtomicSpec`, `AtomicCallLoop` (`ast.rs:848-851`);
  `ExprX::{TryOpenAtomicUpdate, AtomicUpdateInitDummy, Atomically(AtomicallyKind, VarIdent, Expr),
  Update}` (`ast.rs:1269-1276`); `ExprX::Call.body` "Executed *inside* the function call, between
  the pre- and postcondition" (`ast.rs:1161-1164`); `FunctionX.atomic_update` (`1793-1795`);
  `StmX::Call.body` and `StmX::Loop.au_branch_bool` (`sst.rs:229-231,299`); VCs "cannot show the
  atomic update was committed/aborted" (`sst_to_air.rs:1781-1806`).
- Physical atomicity: `#[verifier::atomic]` on (in practice `external_body`) exec fns
  (`FunctionAttrsX.atomic`, `ast.rs:1593-1594`), consumed by the atomicity collector (2.4).

---------------------------------------------------------------------------------------------------

## 6. Cost of a compiler change versus a trusted library, from repository history

Measured with `git show --stat` on this checkout (insertions include tests and docs):

| Change | Commit | Files | +lines | What it needed |
|---|---|---|---|---|
| Prophecy variables as a library | f2bf563b (2024-10-01) | 4 | 123 | `vstd/proph.rs` 49 lines of `external_body` fns + tests |
| Logical atomicity as a library | 764f5c48 (2025-04-22) | 2 | 148 | `vstd/logatom.rs` only |
| RwLock library | 274c75e3 (2024-10-09) | 8 | 940 | `vstd/rwlock.rs` 685 + small macro/front-end fixes |
| New function attribute + wf rule (`impls_cannot_extend_spec`) | e9941180 (2026-08-17) | 6 | 340 | ~50 non-test lines: `attributes.rs` +8, `rust_to_vir_func.rs` +2, `ast.rs` +5, `recursion.rs`, `well_formed.rs` +25 |
| New per-function query kind (check-api-safety trait support) | b32f1f61 (2025-04-25) | 17 | 512 | `safe_api.rs` +225, `commands.rs` +39, `ast_to_sst_func.rs` +49, small edits in 13 other files |
| New MIR-level whole-crate analysis (implicit drops) | 835af2ff (2026-11-27) | 5 | 681 | `mir_drops.rs` 436, `verifier.rs` +30, `config.rs` +9, tests 205; no VIR/SST/AIR change |
| New function-signature clause + per-call VC (`no_unwind`) | 1dfbbcf9 (2024-07-26) | 46 | 1,282 | forked `syn` (14 files), `builtin`, `builtin_macros/syntax.rs`, `verus_items.rs`, `fn_call_to_vir.rs`, `vir/{ast,headers,ast_visitor,ast_to_sst_func,sst,sst_to_air,sst_to_air_func,poly,modes,well_formed,traits}.rs`, vstd specs |
| Observer interface | 060d715d (2026-10-28) | 22 | 3,403 | new traits in `vir` and `air`, hooks in `sst_to_air.rs`, `smt_verify.rs`, `var_to_const.rs` |
| New syntax + new VIR nodes + mode rules + lowering (logical atomicity) | af0dcbef (2026-07-15) | 67 | 9,910 | forked `syn` (~2,200, mostly generated), `builtin_macros/syntax.rs` +638, `rust_to_vir_expr.rs` +303, `fn_call_to_vir.rs` +180, `ast_to_sst.rs` +821, `modes.rs` +269, `prune.rs` +90, `vstd/atomic.rs` +445, plus small edits to 14 other `vir` files; followed by at least five fix/extension commits (a2e5e484, 44e26f1f, 32d8a8f3, c8211490, 8cac2118) |

Fan-out of one existing `ExprX`/`StmX` variant (grep counts over rust_verify/src, vir/src, air/src):
- `ExprX::OpenInvariant`: 12 occurrences in 9 files (`prune.rs, early_exit_cf.rs, mir_drops.rs,
  ast_visitor.rs, resolution_inference.rs, modes.rs, rust_to_vir_expr.rs, well_formed.rs,
  ast_to_sst.rs`). `ExprX::Atomically`: 10 in 7. `ExprX::Nondeterministic`: 7 in 6.
- `StmX::OpenInvariant`: 13 occurrences in 6 files (`sst_to_air.rs, poly.rs, sst_visitor.rs,
  expand_errors.rs, sst_vars.rs, ast_to_sst.rs`). `StmX::DeadEnd`: 14 in 6.
- `UnwindSpec::`: 31 occurrences in 11 files. `MaskSpec::`: 51 in 10.
Matches over these enums are written exhaustively (e.g. `sst_vars.rs:68-85`,
`early_exit_cf.rs:51ff`), so a new variant produces compile errors at every site.

CODE.md's own recipe for a new form (`CODE.md:347-353`): "1. Add variant to `vir::ast::ExprX` or
`StmtX` 2. Add corresponding SST variant in `vir::sst` 3. Handle in `ast_to_sst.rs` conversion 4.
Handle in `sst_to_air.rs` conversion 5. Add tests". The history above shows the real list also
includes `ast_visitor.rs`, `modes.rs`, `resolution_inference.rs`, `prune.rs`, `early_exit_cf.rs`,
`well_formed.rs`, `poly.rs`, `sst_visitor.rs`, `sst_vars.rs`, `expand_errors.rs`, and, if there is
new surface syntax, `dependencies/syn`, `builtin`, `builtin_macros/syntax.rs`, `verus_items.rs`,
`erase.rs::full_erasure_erases_call`, and possibly the `rustc_mir_build` fork (any new construct
whose erasure differs from an ordinary call).

Layers a change may touch, cheapest first:
1. vstd-style library only (trusted `external_body` / `assume_specification` / `axiom fn` /
   `uninterp spec fn`): no compiler change; ordinary Verus users can do it in their own crate.
2. New `#[verifier::...]` attribute carried to `FunctionAttrsX` and read by an existing pass.
3. New analysis pass at an existing hook (table in 2.3) with no IR change.
4. New `VerusItem` (builtin fn recognized by diagnostic item) mapped onto existing VIR nodes.
5. New per-function query kind (`FuncCheckSst` + `Style`).
6. New VIR/SST node, mode rule and lowering.
7. New surface syntax (forked `syn`) and/or changes in the forked rustc crates.

---------------------------------------------------------------------------------------------------

## 7. Other facts noted while reading (possibly useful to the design stage)

- Mode lattice and erasure rules are specified in `docs/internal/modes.md:206-331` (typing rules)
  and `357-493` (`ERASE(m_keep, m_expect, e)`).
- Loops in exec code need invariants; with `loop_isolation` (default `true`,
  `rust_verify/src/rust_to_vir_expr.rs:2535-2542`, unless `#[verifier::loop_isolation(false)]` on
  the loop or an enclosing item) the loop body is verified in a separate query that knows only the
  invariants (`sst_to_air.rs:2614-2631`).
- Permission-carrying atomics: `PAtomicU64` / `PermissionU64` (`vstd/atomic.rs:640-641`); e.g.
  `#[verifier::external_body] #[verifier::atomic] pub fn store(&self, Tracked(perm): Tracked<&mut
  $p_ident>, v: $value_ty) requires equal(self.id(), old(perm).view().patomic), ensures
  equal(final(perm).view().value, v) && .., opens_invariants none no_unwind` (`vstd/atomic.rs:178-189`).
  Raw pointers: `ptr_mut_write<T>(ptr: *mut T, Tracked(perm): Tracked<&mut PointsTo<T>>, v: T)`
  (`vstd/raw_ptr.rs:579`), `ptr_ref` (`620`); cells: `PCell<T>` + `tracked struct PointsTo<T>`
  (`vstd/cell/pcell.rs:83,101`).
- Recursive exec functions and exec loops are termination-checked by default; opt-outs are
  `#[verifier::exec_allows_no_decreases_clause]` and `#[verifier::assume_termination]`
  (`recursion.rs:393-403` "recursive function must have a `decreases` clause";
  `vir/src/ast_to_sst.rs:2807-2817` "loop must have a `decreases` clause"; `attributes.rs:759-767`).
- Bit-vector, nonlinear and Singular provers are per-assert/per-function modes with separate solver
  processes (`verifier.rs:1557-1561`); integers are mathematical `Int` with `Clip`/range typing
  invariants (`ast.rs:443-446`, `752-756`); IEEE floats and uninterpreted float ops both exist
  (`ast.rs:712-736`).
- Arrays and slices are SMT values updated functionally (`sst_to_air.rs:2246-2276`); there is no
  global heap in the encoding. Raw-pointer and cell accesses are calls to trusted vstd functions
  taking tracked permissions (`vstd/raw_ptr.rs`, `vstd/cell/pcell.rs`).
- Counterexample values are not shown to the user by the CLI (`verifier.rs:927`, model ignored);
  the only programmatic access is the observer callback (2.3).
- `--log vir`, `--log vir-simple`, `--log vir-poly`, `--log vir-sst`, `--log air`, `--log smt`
  write the IRs to `.verus-log/` (`config.rs:71-89`, `verifier.rs:2098-2101,2010-2018`).
- Parallelism: buckets are verified on `--num-threads` worker threads, each with its own solver
  (`verifier.rs:2149-2243`).

## 7b. Factual consequences for checking WarpDRF in Verus

1. Specs for GPU intrinsics need no compiler change: `assume_specification` (also for `unsafe`
   functions and functions of other crates) or `external_body` wrappers. A primitive that must be
   treated as something other than "call with requires/ensures" needs edits to `verus_items.rs`,
   `fn_call_to_vir.rs` and `erase.rs`, because recognition is a closed table (2.2).
2. A new `#[verifier::...]` marker (e.g. for kernels) cannot come from a library: unknown
   `verifier::` attributes are a hard error (`attributes.rs:790`).
3. Every Verus query is about one execution of one function body, arrays are functional SMT values,
   and there is no thread index or heap in the encoding (1.3, 5.1, 5.2). A condition over two
   threads has no native form; what the tree offers is spec-level quantification inside ordinary
   single-run obligations, permission/ownership reasoning, or a new pass/query kind.
4. Three levels have working precedents for a whole-function analysis: VIR-AST after mode checking
   (keeps exec/ghost distinction, `Place`/`Index` structure and spec expressions), SST (statement
   normal form with `Loc`/`Index` l-values and `StmX::Assert/Assume`, but no ghost tags), and rustc
   MIR after borrowck (spec already erased, exact exec semantics, no spec expressions) (2.3).
5. An SST pass must live in the `vir` crate (no rustc access); a MIR pass lives in `rust_verify`,
   needs lifetime checking enabled, and sees only current-crate bodies because exported `.vir`
   drops exec bodies (2.3).
6. Memory accesses are not uniform: array/slice elements are `PlaceX::Index` places with a
   per-access bounds obligation; `Vec`, raw-pointer, cell and atomic accesses are calls to trusted
   vstd functions carrying tracked permissions (2.3, 7).
7. GPU code generation does not have to go through Verus's pinned rustc, since an ordinary
   toolchain sees plain Rust (`EraseAll`); but that expansion is not the one pass 2 checks, and the
   target's cfg/layout are not part of the verifier's model (`usize` is 32-or-64 unless
   `global layout` says otherwise) (4.1, 4.3).
8. Restrictions typical GPU Rust code would hit in verified items: no inline asm, no `static mut`,
   no lang items, `no_mangle`/`export_name`/`link_section`/`target_feature` rejected unless
   `assume_unsupported_attributes` (itself banned under `--no-cheating`), exec loops and recursion
   need `decreases` or an opt-out attribute, loops need invariants (2.1, 3, 7).
9. Faial-style concrete race witnesses are not available from the CLI: models are discarded; only
   the compiled-in observer interface exposes `model_defs` and `eval_bool_expr` (1.3, 2.3).
10. Any compiler-side extension is tied to Verus's rustc pin and fork-rebase cycle
    (`docs/internal/version-bumping.md`); a library-only extension is not (4.4).
11. Cost scale from history: trusted library ~10^2 lines; attribute + wf rule ~50 non-test lines;
    a new pass at an existing hook ~500-700 lines in <=17 files; a new signature clause ~1.3k lines
    in 46 files; new syntax + VIR nodes ~10k lines in 67 files plus follow-up fixes (6).
12. Verus checks loop bodies against stated invariants; the only automatically added loop facts I
    saw are the for-loop desugaring's synthetic decreases/ensures (`Attr::AutoDecreases`,
    `Attr::AutoLoopEnsures`, `attributes.rs:326-329`). There is no loop summarisation to reuse.

## 8. Things I could not confirm

- Whether `verus --target <non-host>` or `cargo verus build --target <non-host>` works at all
  (not run; no in-tree test or doc).
- Whether a function declared `extern "gpu-kernel"` (or any non-Rust ABI) passes VIR translation,
  borrow-check erasure and pass 2.
- Whether `-Zcodegen-backend=...` can be combined with `verus --compile` in practice.
- Whether third-party GPU toolchains can compile the `EraseAll` output plus erased
  `verus_builtin`/`vstd` (depends on their Rust version and `no_std`/`no_core` constraints).
- The role of the vendored-but-unreferenced `source/rustc_hir_typeck/` copy.
- Exact behaviour of `Vec`/slice indexing calls (`VstdItem::VecIndex`, `SliceIndexGet`) in the
  front end; I only confirmed that they are calls, not `PlaceX::Index`.

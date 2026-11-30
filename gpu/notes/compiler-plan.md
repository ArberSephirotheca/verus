# Compiler-side plan for "Verus for GPU kernels" (WarpDRF as the driving example)

Checkout: upstream Verus at `bfffda99` (2026-11-27), Rust 1.100.0. All `path:line` references
are to that tree. Paths that start at a crate directory (`vir/`, `rust_verify/`, `air/`,
`builtin_macros/`, `state_machines_macros/`, `vstd/`), and `Cargo.toml`, are relative to
`source/`; paths that begin with `source/`, and `CONTRIBUTING.md`, `rust-toolchain.toml` and
`dependencies/syn`, are relative to the root of the repository.
The checkout was not modified. Prototypes were built in a separate clone (changes uncommitted),
which was not kept. What came of the prototype is `source/vir/src/warp_participation.rs`.

Evidence labels: **[RAN]** I executed it and quote the output; **[READ]** I read the cited lines;
**[EST]** an estimate, with its basis stated; **[NOT TESTED]** stated but not exercised.

Disclosure: the prototype patches were written by an AI agent. `CONTRIBUTING.md:33-39`
requires such code to be disclosed in any upstream PR, with a human-written PR description.

---------------------------------------------------------------------------------------------------

## 0. Conclusions

1. **A structural check for Condition 2 is a 382-line compiler change, and none of it touches the SMT
   pipeline.** I built a prototype (no soundness proof yet, limitations in 2.5): a structural pass over SST (`vir/src/warp_participation.rs`, 337 lines) plus
   45 lines of plumbing in 6 files (34 for the attribute, 10 for the call site, 1 to register the module). The semantic half of the obligation ("this guard is
   warp-uniform") is the ordinary precondition of a library identity function, so it reaches the solver
   as a normal precondition check. The pass rejects all 18 negative kernels I wrote, in 17 shapes (lane-dependent
   `if`, early `return`, loop bound, `&&`, `break` after the primitive, `continue`, labelled `break`,
   `?`, closure, helper under divergence, unmarked caller, ghost divergence, deferred init, mutable
   flag, function value, primitive in a loop condition, `for` loop), accepts all 8 positive ones, and
   12 existing Verus test suites (636 tests) still pass. [RAN]
2. **Recommended placement: SST, inside `func_def_to_sst`** (`vir/src/ast_to_sst_func.rs:998-1025`).
   Reasons, all measured: the statement language has 19 variants with every desugaring already done;
   `StmX` changed in 9 commits in the last 12 months against 38 for `ExprX`; the last three toolchain
   bumps changed 0 files under `source/vir` against 26-128 under `source/rustc_*`. Costs: the check
   runs when a bucket is verified (not at type-check time) and is skipped under `--no-verify`. [RAN]
3. **Of the three ways to deliver the uniformity obligation, use (1) user witness + (3) a minimal
   syntactic rule, and do not build (2).** A generated two-copy query needs relational loop
   invariants and a determinism model that Verus does not have: two calls with equal arguments, and
   two `f32` additions of equal operands, are not provably equal today. [RAN]
4. **A witness must be closed, and Rust can enforce that for free.** A witness given as a spec closure
   can capture `tid` and makes the obligation vacuous (verifies). A witness given as an associated
   spec function of a marker type cannot mention locals (`error[E0425]`). [RAN]
5. **The two compiler-supplied components of an instance identifier took 58 lines** (a per-loop ghost
   counter and a per-call-site constant, read through two library spec functions; no new builtin, no
   change to `verus_items.rs` or `erase.rs`). The call path and the rule that such arguments must be
   the compiler's values are designed but not built (3.3). With conclusion 1 in place identifiers are **not needed for the
   complete-warp (CUDA) configuration**: once every guard of a primitive is uniform, phase counters
   kept by the library are already truthful. They are needed for trace-style specifications and for
   partial-participation configurations. [RAN]
6. **The automatic two-thread race query needs no new query kind to start with.** Its output is
   ordinary single-run Verus: "copy 1 may log one access and stop; copy 2 asserts each of its accesses
   does not conflict with the log". Written out by hand, the unmodified verifier proves a two-phase
   stencil, a loop with owned slices, and a `__syncwarp` hand-off race-free, and rejects the versions
   without the barrier, with stride 3, with a shuffle instead of `__syncwarp`, and across warps, in
   1.4 s per file. It uses only the user's single-thread loop invariants. [RAN]
7. **Out-of-tree routes exist and work, with limits.** An unknown `#[verifier::...]` attribute is a hard
   error; a third-party tool attribute is accepted and ignored. The upstream `contrib-hooks` seam lets
   an external 89-line file rewrite every item inside `verus!` with no compiler source change (I
   rebuilt `verus_builtin_macros` with it in 15.8 s; it instrumented the `if` expressions of marked
   kernels and the verifier then rejected the two divergent ones). A macro
   cannot resolve names and is opt-in: the same kernel without the marker verifies. [RAN]
8. **What should not go in the compiler**: the semantic obligations, the GPU model, value-taint
   inference for exec code, a relational mode, new surface syntax, new diagnostic-item builtins,
   anything in the forked rustc crates, and invariant/footprint inference. Section 8.

---------------------------------------------------------------------------------------------------

## 1. What was run

The files named below (test inputs, the hook provider, patches) were not kept. "upstream" = the unmodified binary
`source/target-verus/release/verus`; "fork" = the same binary built in the clone.

| Id | File | Binary | Result |
|---|---|---|---|
| e1 | `e1_unknown_attr.rs` | upstream | `error: unrecognized verifier attribute` |
| e2 | `e2_tool_attr.rs` | upstream | `#![register_tool(gpu)]` + `#[gpu::kernel]`: `1 verified, 0 errors`; attribute absent from `--log vir` |
| e3 | `e3_uniform_witness.rs` | upstream | two uniform guards proved (one mentions `tid` through `tid / 32`), divergent guard fails with the library's custom message |
| e4 | `e4_nested_witness.rs`, `e4b_capture.rs`, `e4c_closure_witness.rs` | upstream | witness item nested in the kernel verifies (`5 verified`); capturing `tid` in it is `E0425`; a spec-closure witness capturing `tid` verifies (`2 verified`), i.e. is vacuous |
| e5 | `e5_fabricated_ids.rs` | upstream | two kernels that violate Condition 2 verify with user-written instance ids (`3 verified`) |
| e6 | `e6_library_blind.rs` | upstream | four divergent kernels verify with a library-only model (`5 verified`) |
| e7 | `e7_two_copy_obstacles.rs` | upstream | equal-argument calls and equal-operand float adds are not provably equal (`0 verified, 2 errors`) |
| e8 | `e8_internal_attr.rs` | upstream | hand-written `#[verus::internal(proof)]` accepted (`2 verified`) |
| A | `proto/p1_pos.rs`, `p1_neg.rs`, `p2_edge.rs`, `p3_holes.rs`, `p5_ghost_uniform.rs`, `priv/p4_private.rs` | fork | prototype pass, section 2.5 |
| B | `instance/b1_instance_ids.rs` | fork | compiler loop counter and call-site id, section 3 |
| C | `twothread/c1_handexpanded.rs`, `c2_warp_phase.rs` | upstream | hand-expanded two-thread queries, section 4 |
| D1 | `macro/d1_macro_expanded.rs` | upstream | hand-expanded macro instrumentation, section 5.3 |
| D2 | `hooks/hooks_provider.rs`, `hooks/h1_kernels.rs` | fork built with `contrib-hooks` | external hook instruments `verus!` items, section 5.2 |
| T | logs of two test runs | fork | `rust_verify_test` suites loops 88, atomic_lib 36, breakable_block 7, loops_havoc 18, loops_no_spinoff 61, loop_isolation_boundary 5, control_flow 35, iterators 55, exec_termination 25, logatom 46, recursion 114, modes 146: all passed, 0 failed |

Build facts [RAN]: a full build of the clone took 2 min 29 s
(ending in `verification results:: 2357 verified, 0 errors` for vstd). Rebuilding after
a change in `vir` took 44 s for `rust_verify` + `vir` and about 1.5 min including vstd.

Patches: `proto/warp_participation_prototype.patch`,
`instance/instance_ids_prototype.patch`,
`prototype_full.patch` (both: 8 files, +440/-2).

---------------------------------------------------------------------------------------------------

## 2. (A) Participation as a check

### 2.1 What the library cannot do [RAN]

`e6_library_blind.rs` models a shuffle as a trusted function and writes four kernels that violate
Condition 2: a primitive under `if tid < 16`, after `if tid >= 16 { return x; }`, in a loop whose bound is
`if tid < 16 { 2 } else { 4 }` (the shape of the paper's Figure 5), and on the right of `tid < 16 && ...`.
Upstream Verus: `verification results:: 5 verified, 0 errors`. Nothing in a function contract sees the
enclosing control.

### 2.2 Where the pass belongs

Four candidate levels, with the facts that decide between them.

| Level | Hook and precedent | For | Against |
|---|---|---|---|
| HIR visitor | `rust_verify/src/rust_to_vir.rs:599-601` calls `no_cheating::check_trust` (537-line file) | rustc spans; can read any attribute, including third-party tool attributes, with no plumbing | runs before mode checking; sees rustc's and the `verus!` macro's desugarings and would have to repeat what `rust_to_vir_expr.rs` (5,465 lines) knows about ghost blocks; cannot emit a VC; rustc API |
| VIR-AST after mode checking | per function at `rust_verify/src/query.rs:535-545`; precedents `vir/src/early_exit_cf.rs:19-136` and the atomicity collector `vir/src/modes.rs:860-931`, `2046-2064`, `4211-4215`, `4246-4252` | structured tree; ghost regions explicit; callee attributes through function stubs (`modes.rs:2013-2019`); reported with the type errors; runs even with `--no-verify` | `ExprX` has 59 variants and changed in 38 commits in 12 months; `Match`, patterns, `&&`, let-else are still present; the natural home (`modes.rs`, 4,406 lines) had 40 commits in 6 months |
| **SST** | `vir/src/ast_to_sst_func.rs:998-1025`, next to `recursion::check_termination_stm` (called at `:1015`), which rewrites call statements at `vir/src/recursion.rs:420-476` | 19 statement variants (`vir/src/sst.rs:213-328`); all desugaring done; evaluation order and early exits explicit; conditions are pure expressions; `ctx.func_map` (`vir/src/context.rs:115`) gives callee attributes; inferred mutability of locals is available from `state.finalize()` (`:1025`); `StmX` changed in 9 commits in 12 months | runs per bucket during verification; skipped under `--no-verify`; no ghost/exec tag on statements (not needed, see 2.4); `sst_visitor` is private so the pass must live in `vir` (`vir/src/lib.rs:75`) |
| rustc MIR after borrow checking | `rust_verify/src/verifier.rs:3314-3342` calls `mir_drops::check_drops` (`rust_verify/src/mir_drops.rs:204-211`, 436 lines, merged 2026-11-27) | exact CFG of exec code; the natural IR for a dataflow taint analysis | a CFG, so "enclosing conditions" need post-dominators and loop analysis, while the paper's contract is stated on structured control; no spec expressions; current crate only and only with lifetime checking on (`verifier.rs:3314`); it is Verus's erased MIR, not the optimized MIR that a GPU backend compiles; rustc API |

Facts behind the table.

- What SST looks like for the four kernels of e6 [RAN, `--log vir-sst`, abbreviated here]: `tid < 16 && shfl(x) > 0`
  becomes `Stm If (tid < 16) { Stm Call shfl ...; tmp2 := tmp1 > 0 } else { tmp2 := false }`; the early
  return is `Stm If (...) { ... Stm Return }`; the `while` is `Stm Loop :cond (tuple (Stm Block ()) (i < bound)) :body ...`.
  `Match` and `Ghost` do not exist at this level: `vir/src/ast_simplify.rs:567` and `:654` remove them, and
  `vir/src/ast_to_sst.rs:2683-2685` and `:3755-3756` panic if they survive.
- Churn of the definitions a pass matches on, from `git log -L` over the last 12 months [RAN]:
  `enum ExprX` 38 commits (15 in the last 6 months), `enum StmX` 9 (6), `struct FunctionAttrsX` 13,
  `enum Attr` 25.
- Toolchain bumps [RAN]: 12 in the last 12.5 months (`git log -- rust-toolchain.toml`). The bumps to 1.98,
  1.99 and 1.100 (`4de0f158`, `555159b8`, `439c01c7`) changed 0 files under `source/vir`, 9 / 7 / 14 files
  under `source/rust_verify/src`, and 26 / 61 / 128 files under `source/rustc_*`. The 1.100 bump changed 58
  lines of `attributes.rs`. `vir` does not depend on rustc (`vir/src/lib.rs:27`).
- `--no-verify` [RAN]: `verify_crate` only builds SST when `!self.args.no_verify || self.args.build_sst`
  (`rust_verify/src/verifier.rs:2655`). With `--no-verify` the fork reports none of the findings of
  `p1_neg.rs` and exits 0. This is consistent with what `--no-verify` means (no VC is checked either), but it
  must be documented.

**Decision: SST.** It is the smallest and most stable description of exactly the control structure the
contract talks about, and the prototype's match over `StmX` is exhaustive in about 100 lines. If reporting
before verification ever matters more than rebase cost, the same rules port to the mode checker using the
atomicity collector as the template.

A MIR-level pass should not be added to Verus for this. What Verus contributes is semantic
uniformity under caller preconditions and loop invariants.

### 2.3 How the obligation reaches the solver

Verus has no relational facility (fact sheet `verus-pipeline.md` section 5.1), so "all lanes of a warp
agree on `c`" has to become a single-run statement.

**(1) User supplies a lane-independent witness; the obligation is `c == witness`.** This is what I
recommend, in the following form, which needs no VC generation in the pass at all:

```rust
#[verifier::warp(uniform)]                       // marks the RESULT as warp-uniform for the pass
pub fn uniform<T: Copy, W: Witness<T>>(c: T, Tracked(w): Tracked<&Warp>) -> (r: T)
    requires
        #![verifier::custom_err("this value must be warp-uniform: cannot prove it equals its lane-independent witness")]
        c == W::eval(*w),                        // the semantic obligation, an ordinary precondition
    ensures r == c,
{ c }
pub trait Witness<T> { spec fn eval(w: Warp) -> T; }   // closed: a function of the warp-shared state only
```

- It reaches the solver through the existing call rule `assert req%f(args)` (`vir/src/sst_to_air.rs:1877-1909`).
- The error text is the library's: `#![verifier::custom_err(...)]` on a `requires` clause is the mechanism the
  state-machine macros use (`vstd/state_machine_internal.rs:35-43`, `vstd/pervasive.rs:14-22`).
- Upstream output for a guard `tid < 16` with a false witness [RAN, e3, where the message text is worded
  slightly differently]:
  ```
  error: this control condition must be warp-uniform: cannot prove it equals its lane-independent witness
    --> e3_uniform_witness.rs:74:8
     |
  74 |     if uniform::<bool, TidLt16Claim>(tid < 16, Tracked(w)) {   // EXPECT: precondition not satisfied
     |        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  ```
  In the same file `uniform::<bool, WarpIsZero>(tid / 32 == 0, ..)` is proved from the trusted fact
  `tid / 32 == w.warp`: the guard mentions `tid` and is still uniform, which is the paper's "uniformity is
  semantic".
- A loop guard works with a witness over an iteration counter and a single-run invariant [RAN, e4 and
  `p1_pos.rs::uniform_loop`]: `while uniform::<bool, StrideBelowN>(stride < n, ..)` with witness
  `pow2(w.iter) < w.n` and invariant `stride == pow2(w.iter as nat)`.
- **The witness must be closed.** `e4c_closure_witness.rs` passes a `spec_fn(Warp) -> bool` closure
  `|w: Warp| tid < 16` that captures `tid`: upstream says `2 verified, 0 errors`, so the obligation is
  vacuous. A witness that is an item cannot do this: the same attempt inside a nested `impl Witness` gives
  `error[E0425]: cannot find value 'tid' in this scope` (e4b). Verus accepts witness items declared inside
  the kernel body (e4: `5 verified`). So closedness costs nothing in the compiler. The variant "the pass
  asserts equality with an arbitrary user spec expression" would need a lane-independence check of that
  expression, which is option (3) applied to ghost code.
- If the pass should emit the assertion itself (for example from a witness named by a marker statement
  placed before the guard), the mechanism is a `StmX::Assert(id, Some(message), exp)` inserted before the
  guard, as the termination pass does before recursive calls (`vir/src/recursion.rs:448`) and the
  invariant-mask check does at calls (`vir/src/ast_to_sst.rs:1500-1515`). I did not build this variant: the
  wrapper call yields the same verification condition with less machinery, and the closedness argument
  above is needed either way.
- What stays trusted: that the value of the `Warp` token is equal across the lanes of a warp. That holds
  if the token starts lane-independent and is changed only under uniform control. The second part is
  enforced by the same pass by marking its mutators as primitives (`next_iter` in `proto/gpu_lib.rs`;
  rejected under a lane-dependent ghost `if`, finding N8 below) and by keeping its fields private
  (`priv/p4_private.rs`: `error[E0616]: field 'iter' of struct 'gpu_lib2::Warp' is private`). With public
  fields a user can write `proof { w.iter = th.tid as int; }` and it verifies (`p3_holes.rs`, H3).

**(2) A generated two-copy query.** Duplicate the lane-local state, run both copies in lock step through
every construct that guards a primitive, assert `c#1 == c#2`. Three things stand in the way, all visible in
the code or reproduced:

- Calls are `assert req; havoc dest; assume ens` (`vir/src/sst_to_air.rs:1877-1909`, `1996-2005`, `2015-2019`),
  so two copies of one call with equal arguments get unrelated results. `e7` [RAN]:
  ```
  let s1 = reduce_sum(x, Tracked(w)); let s2 = reduce_sum(x, Tracked(w));
  assert((s1 > 0) == (s2 > 0));     ->  error: assertion failed
  let t1 = a + b; let t2 = a + b;   (f32)
  assert((t1 > 0.5f32) == (t2 > 0.5f32));   ->  error: assertion failed
  ```
  A product query would need a determinism model per callee and for float operations, or relational
  specifications for primitives ("a full-warp reduction returns the same value to every lane").
- Loops that guard primitives need relational invariants (`i#1 == i#2`). Verus has no syntax for them; the
  honest design is a new two-run predicate usable in `requires` / `ensures` / `invariant`, as in modular
  product programs (Eilers, Mueller, Hitz, ESOP 2018). That is a language feature: a builtin, a VIR node, a
  second lowering of every function and a query kind.
- Size [EST]: 1.5-2.5k lines in 20-25 files. Basis: the query-kind precedent (`4e6fccee`, 16 files, +481,
  and `b32f1f61`, 17 files, +512), a product construction comparable to `func_def_to_sst`
  (`ast_to_sst_func.rs:764-1055`), and a new builtin with a VIR node (the `no_unwind` clause `1dfbbcf9`
  touched 46 files, +1,282).

**(3) A type or taint discipline checked syntactically.** Sound and annotation-free where it applies
(`n >= 64`), blind where uniformity is semantic (`tid / 32`, a guard on a value read from shared memory as
in the paper's Figure 4, `i0 < n` under `n % 32 == 0`). Precedents and sizes:

- In Verus: prophecy-dependence tracking is a value-and-control taint analysis inside the mode checker
  (`vir/src/modes.rs:57-108`: `Proph`, `NoProphReason`, `OuterProphReason::{Loop, Return, Break, Continue, ...}`).
  The commit that made it precise, `d9fc10b0`, changed 15 files, +1,861/-353, of which `modes.rs`
  +1,223/-308 and `tests/prophecy.rs` +542 [RAN].
- The literature warns that syntactic uniformity arguments have been wrong more than once (fact sheet
  `web-prior-art.md` section 3 item 2).

**Recommendation.** (1) for the semantics, plus the smallest possible instance of (3) inside the pass:
only variables that are never mutated, initialized under uniform control from a `uniform(..)` result or
from pure operations on such variables, count as uniform. Extending (3) to mutable exec variables is an
optional later step (about +200-400 lines on the prototype [EST], with `&mut` borrows treated as taint);
it removes witnesses for syntactically uniform loop counters and makes `for` loops acceptable.

### 2.4 The pass

Roles, set by one attribute with an argument:

| Attribute | On | Meaning |
|---|---|---|
| `#[verifier::warp(primitive)]` | trusted functions, exec or proof | must be executed by the complete warp |
| `#[verifier::warp(convergent)]` | kernels and helpers | may call primitives and convergent functions; must itself be called in uniform control |
| `#[verifier::warp(uniform)]` | the witness function(s) | the result is warp-uniform; the precondition carries the obligation |

Rules, checked per function body on SST:

- **R0 containment.** A call to a `primitive` or `convergent` function is allowed only in a `convergent`
  function, not inside a closure body, and such a function is never used as a function value.
  This is the `atomic` design: the callee's attribute is declared, travels with the function, and is checked
  at each call (`vir/src/modes.rs:2046-2064`; the attribute is serialized with `FunctionAttrsX`, so it
  crosses crates although exported `.vir` files drop exec bodies, `rust_verify/src/import_export.rs:71-82`).
  It replaces "the kernel and its transitive callees" by a modular declaration.
- **R1 guards.** Walking the body in order with a state "control may be divergent because of X": the
  branches of an `If` whose condition is not uniform, and the body of a `Loop` whose condition is not
  uniform, are divergent. A sensitive call in a divergent region is a finding.
- **R2 early exits.** `Return` and `BreakOrContinue` executed in a divergent region are divergent exits.
  After a statement containing one, the rest of the enclosing block is divergent. A loop from which a
  divergent exit escapes (a `break` or `continue` of that loop, of an outer loop, or a `return`) is
  divergent as a whole, because its later iterations run with part of the warp; this is computed by
  iterating to a fixpoint over the set of divergent loops. Exits that target a loop are absorbed at that
  loop: control reconverges after it. A callee's internal divergence does not leak to the caller.
- **Uniform condition.** A pure expression built from constants, operators, spec-function calls and
  uniform variables. A variable is uniform if it is never mutated (kinds `StmtLet { mutable: false }`,
  `TempViaAssign`, `StmCallArg`, as inferred by `state.finalize()`), every initialization happens in
  uniform control, and each initializer is a `uniform`-role call result or a uniform expression.

How the items map onto this:

- *Helper functions*: marked `convergent`; checked in isolation; a call to them is a sensitive call (finding
  N6). A helper with no role cannot contain a primitive (N7) and may diverge internally
  (`p2_edge.rs::a2_plain_helper`).
- *Loops*: uniform condition and no divergent exit, or every sensitive call inside is a finding (N3 and N5
  in `p1_neg.rs`; `r1_divergent_continue`, `r2_divergent_outer_break` and `r6_primitive_in_condition` in
  `p2_edge.rs`). Divergent loops without primitives are fine and control reconverges after them
  (`p1_pos.rs::divergent_between_primitives`).
- *Ghost code*: SST has no ghost tag, and none is needed: a lane-dependent ghost `if` around a ghost
  primitive is the same finding (N8), and a proof-mode `uniform` function works for ghost guards
  (`p5_ghost_uniform.rs`: `5 verified`).
- *Error reporting*: `vir::messages::error(..).secondary_label(..).help(..)` (`vir/src/messages.rs:435`, `:511`,
  `:548`); primary span at the call, secondary labels at the guard and at the exit.

### 2.5 The prototype [RAN]

Size (`git diff --cached --stat HEAD`):

```
 source/rust_verify/src/attributes.rs       |  18 ++
 source/rust_verify/src/automatic_derive.rs |   1 +
 source/rust_verify/src/rust_to_vir_func.rs |   2 +
 source/vir/src/ast.rs                      |  13 ++
 source/vir/src/ast_to_sst_func.rs          |  10 +
 source/vir/src/lib.rs                      |   1 +
 source/vir/src/warp_participation.rs       | 337 +++++++++++++++++++++++++++++
 7 files changed, 382 insertions(+)
```

`warp_participation.rs` has 281 lines that are not blank or comment. It compiled without warnings; vstd
still verifies (`2357 verified, 0 errors`).

Accepted: `p1_pos.rs` (`10 verified, 0 errors`): uniform `if`, uniform `let` flag combined with `&&`, the
semantic `tid / 32 == 0` guard, divergent code and a divergent loop between primitives, a uniform early
return, the stride-doubling loop with a ghost primitive `next_iter`, a convergent helper. `p2_edge.rs`:
`match` on a uniform scrutinee, a role-less helper with a lane-dependent early return.

Rejected, `p1_neg.rs` (exit code 1; 9 structural findings, 2 solver failures). Three of the messages:

```
error: warp primitive `p1_neg::gpu_lib::shfl` may execute with only part of its warp
  --> p1_neg.rs:24:5
   |
23 |     if tid >= 16 { return x; }
   |        ---------   -------- some lanes may leave here before reaching the call
   |        |
   |        this condition guards the exit and is not known to be warp-uniform
24 |     shfl(x, Tracked(w))                                             // EXPECT
   |     ^^^^^^^^^^^^^^^^^^^
   = help: make the condition the result of a `#[verifier::warp(uniform)]` function, whose precondition proves it equal to a lane-independent witness

error: warp primitive `p1_neg::gpu_lib::shfl` may execute with only part of its warp
  --> p1_neg.rs:38:13
   |
34 |     while i < bound
   |           --------- this condition guards the call and is not known to be warp-uniform
...
38 |         y = shfl(y, Tracked(w));                                    // EXPECT

error: call to warp primitive `p1_neg::gpu_lib::shfl` in a function that is not marked `#[verifier::warp(convergent)]`
  --> p1_neg.rs:84:5
   |
83 | pub fn n7_unmarked(x: u32, Tracked(w): Tracked<&Warp>) -> u32 {
   | ------------------------------------------------------------- this function is not marked warp-convergent
```

The two solver failures are the false witnesses (`N5`, `N9`), reported with the library's message.
`p2_edge.rs` adds: lane-dependent `continue`, labelled `break 'outer` from an inner loop, deferred
initialization in a divergent branch, a primitive in a closure, `?`, a primitive in a loop condition, and a
`for` loop: 8 findings, all expected.

Holes found by probing, and their status:

- H1, H2 (`p3_holes.rs`): a convergent function bound to a variable or passed to a generic function and called
  under divergence was accepted (`8 verified, 0 errors`). Fixed in the prototype by rejecting
  `ExpX::ExecFnByName` of a function with a role (+17 lines):
  `error: 'p3_holes::helper' has a warp role and cannot be used as a function value`.
- H3: public ghost fields of the warp-shared token. A library matter; private fields close it.
- Role attributes are trusted. Anyone can write `#[verifier::warp(uniform)]` on a function without the
  precondition. A production version must restrict `primitive` and `uniform` to trusted items under
  `--no-cheating`, as `assume_unsupported_attributes` already is (`rust_verify/src/attributes.rs:1758-1764`;
  policy in `rust_verify/src/no_cheating.rs`). Not implemented.

Known limitations of the prototype:

- `for` loops are always findings (`p2_edge.rs::r7_for_loop`). The desugaring is `loop { match iter.next() { None => break, .. } }`
  (`builtin_macros/src/syntax.rs:4117-4183`) and the result of `next()` is not uniform for the pass. The span
  is the whole `for` expression. Use `while uniform(..)`, or add the mutable-variable rule of 2.3 (3).
- A lane-dependent `continue` marks the whole loop divergent, although only the rest of the iteration is.
- Findings are reported through `Diagnostics::report` without stopping, so one run lists all of them, but
  the summary line counts only solver failures (`verification results:: 14 verified, 2 errors` followed by
  `error: aborting due to 11 previous errors`).
- Trait methods with a role, and block-level uniformity for `__syncthreads` (a three-point lattice
  block-uniform / warp-uniform / divergent, [EST] +40 lines), are not implemented.
- Not run under `--no-verify` (2.2).
- Verus's exec float arithmetic is nondeterministic (e7), while the paper models pure computation as
  deterministic uninterpreted functions. A guard that depends on a float result cannot be proved equal to
  a witness unless the trusted library gives float operations functional specifications.
- No soundness proof. The argument is an induction over the reference execution: at every point the pass
  considers uniform, all lanes of the warp are present and agree on the token and on uniform variables. It
  should be checked against the Rocq development of the paper, which covers structured loops and early
  exits.

### 2.6 Size of a production version [EST]

| Item | Lines | Basis |
|---|---|---|
| attribute with roles | 34 | measured in the prototype; upstream precedent `e9941180`: `attributes.rs` +8, `rust_to_vir_func.rs` +2, `ast.rs` +5 |
| pass | 400-550 | prototype 337, plus block level, trait methods, precise `continue`, counted errors |
| trusted-role policy | 30-50 | `no_cheating.rs` checks |
| `for` loops via mutable-variable rule (optional) | 200-400 | 2.3 (3) |
| tests in `rust_verify_test` | 350-450 | `835af2ff` added 205 lines of tests for a 436-line pass; `e9941180` 290 |
| total without the optional row | about 800-1,100 lines in 9-10 files | |

---------------------------------------------------------------------------------------------------

## 3. (B) Dynamic-instance identifiers threaded by the compiler

### 3.1 Why a library cannot provide them [RAN]

`e5_fabricated_ids.rs` lets the primitive record `(site, iteration)` into a per-lane trace and states
Condition 2 as "the trace is a lane-independent value". Two kernels verify (`3 verified, 0 errors`) although
no primitive instance has the whole warp: one passes the same site number at two different call sites, one
per half-warp; the other passes "number of primitives executed so far" instead of the loop iteration, so
even lanes (iterations 0 and 2) and odd lanes (1 and 3) produce the same trace.

### 3.2 Feasibility: prototype [RAN]

Two library functions, which are ordinary uninterpreted spec functions for an unmodified Verus:

```rust
#[verifier::warp(loop_iteration)] pub uninterp spec fn loop_iteration() -> int;
#[verifier::warp(call_site)]      pub uninterp spec fn call_site() -> int;
```

The fork replaces calls to them during AST to SST lowering (`instance/instance_ids_prototype.patch`:
`vir/src/ast_to_sst.rs` +51/-2, `vir/src/ast.rs` +5, `rust_verify/src/attributes.rs` +2):

- one ghost `int` per loop, declared in the `ExprX::Loop` case next to the loop id
  (`vir/src/ast_to_sst.rs:2712-2713`), set to 0 before the loop and incremented on body entry. The pattern
  already exists there: the atomic-call case declares a temporary and prepends a statement to the body
  (`vir/src/ast_to_sst.rs:2819-2831`, `:2913`);
- at the point where a spec call becomes `ExpX::Call` (`vir/src/ast_to_sst.rs:1817-1825`), a call to the
  `loop_iteration` function becomes the innermost counter and a call to the `call_site` function becomes a
  constant taken from the span id of the call node (`rust_verify/src/spans.rs:290-297` assigns a fresh id per
  VIR node).

No new `VerusItem`: recognition is by the callee's attribute, so `rust_verify/src/verus_items.rs` (closed
table, panics on unknown names at `:832-835`) and the exhaustive match in `rust_verify/src/erase.rs:608-670`
are untouched.

`b1_instance_ids.rs` on the fork: `6 verified, 1 errors`, the one error being the expected one.

- `while i < 4 invariant i <= 4, i == loop_iteration() { assert(loop_iteration() == i + 1); i = i + 1; }`
  verifies with no ghost variable in the source.
- `let a = call_site(); let b = call_site(); assert(a != b);` verifies.
- The fabricated-iteration kernel of e5, now passing `Ghost(loop_iteration())`, can no longer prove a
  lane-independent trace: `error: postcondition not satisfied ... final(th).trace[0].1 == 1`.

Every loop gets a counter in the prototype; vstd and the 12 test suites are unaffected, and two example
files verify in the same time with both binaries (1.45 s / 1.43 s and 1.11 s / 1.14 s). A production
version should create the counter only for loops that mention it.

### 3.3 What is still missing for full identifiers, and where it goes

- *Arguments must be the compiler's values.* Today the user could pass a stored value. Rule: an argument
  of the instance type in a call to a function with a role must be syntactically the builtin expression.
  This is a shape check on `StmX::Call` arguments in the pass of section 2 ([EST] 60 lines). Verus already
  checks macro-generated shapes this way: `check_proof_with_callee`
  (`rust_verify/src/rust_to_vir_expr.rs:1335-1347`) and `invariant_block_to_vir` (`:1605`).
- *Call path.* A helper needs its caller's context. Do not synthesize parameters: VIR parameter lists
  feed the `req%` / `ens%` predicates and erasure. Instead the helper declares a ghost parameter of a
  library context type, and the argument at each call must be `here(ctx)`, which the lowering rewrites to
  a library spec function applied to `ctx`, the enclosing counters and a site index. Building a pure spec
  call at SST level is easy (the tree does it by path at `vir/src/ast_to_sst_func.rs:300-310`); building a
  `&mut` call is not, because rustc's borrow checker never sees inserted VIR and resolution inference has
  its own invariants. For that reason identifiers should be values, not mutations of the user's token.
- *Site numbers the user can name.* A compiler-chosen constant cannot appear in a specification. If
  specifications must name sites, let the user write literals and have the pass check that each literal is
  used at one call site per function.
- Size of the full version [EST]: 200-300 lines plus 150 of tests.

### 3.4 When it is needed

Not for the complete-warp configuration once section 2 is in place. If every guard and exit that can
affect a primitive is uniform, every lane executes the same primitive instances, so a per-lane count of
`__syncwarp` calls is the warp's count and the phase comparison of Condition 1 is meaningful with
library-kept counters. Any lane-independent ghost state changed only under uniform control is enough for
witnesses; a truthful iteration number is a convenience. Identifiers are needed for (a) stating
Condition 2 as a trace property instead of checking guards, (b) configurations that admit partial
participation (the paper's SMR and FMR), where the participant set is the set of lanes of one dynamic
block, and (c) diagnostics.

A macro can thread a counter too; the in-tree precedent is the `for` desugaring, which wraps the iterator
in `VerusForLoopWrapper` with a ghost `index` (`builtin_macros/src/syntax.rs:4117-4183`,
`vstd/std_specs/iter.rs:1282-1287`). What only the compiler adds is that the value cannot be fabricated.

---------------------------------------------------------------------------------------------------

## 4. (C) An automatic two-thread race query

### 4.1 The encoding, and evidence that it needs nothing new downstream [RAN]

For a kernel body `S` with thread token `th`:

```
log := no access
'copy1: { S[th := t1], where before each shared access a:
              if nondet() { log := a; break 'copy1 } }
S[th := t2], where before each shared access b:
              assert(!conflict(log, b))
```

with `t1.tid != t2.tid` assumed and `conflict` the WarpDRF test: same cell, one write, equal block phase,
and different warps or equal warp phase. Shared reads return unconstrained values, as in GPUVerify's
adversarial abstraction. This is a sequential composition, so nothing relational is needed: copy 2 only
reads the log.

Written out by hand as ordinary Verus and checked by the unmodified binary:

- `twothread/c1_handexpanded.rs`: `2 verified, 2 errors`, 1.44 s.
  - two-phase stencil `b[tid] = tid; __syncthreads(); v = b[(tid+1) % n]; b[n+tid] = v`: verified, with no
    footprint and no invariant;
  - the same without the barrier: both expected assertions fail;
  - a `while` loop writing `b[4*tid + j]` for `j` from 0 to 3: verified using the user's invariant `j <= 4` in both copies and
    one mechanical invariant `log == no_acc()` in copy 1's loop (copy 1 stops as soon as it logs, so the
    log is untouched at every loop head);
  - stride 3 instead of 4: the assertion fails.
- `twothread/c2_warp_phase.rs`: `1 verified, 2 errors`, 1.40 s.
  - lane 0 of each warp writes the warp's slot, `__syncwarp`, every lane reads it: verified;
  - a shuffle in place of the barrier (the shape of the llama.cpp bug in the paper's Figure 1): fails;
  - every lane reading slot 0: fails (the barrier does not order different warps).

Why it is cheap for the solver: the weakest-precondition lowering names the continuation once for
`Breakable` and `Switch` (`air/src/block_to_assert.rs:31-46`, `:59-76`), so copy 2 is not duplicated per exit
of copy 1. Breakable blocks exist since `779af3bd` (2026-10-29). Loops in copy 1 must not be isolated,
because a `break` out of an isolated loop is rejected (`vir/src/ast_to_sst.rs:2732-2745`).

Because phases are ghost values, a barrier inside a loop is handled by the user's invariant relating the
phase to the iteration; there is no static phase tag to get wrong.

### 4.2 What stands in the way

- *Arrays are functional values, there is no heap.* Not an obstacle for races: only access events
  (buffer, index, mode, phases) matter and shared buffers are reached through library calls. It is an
  obstacle for precision: an index or guard that depends on a loaded value is unconstrained in both
  copies. The remedy in a deductive tool is a precondition or a functional specification of the read.
  Such facts are what a deductive tool has to work with: the WarpDRF paper classifies 49 of its 70
  alarms as false positives or caller-discharged (Table 5).
- *Loops need invariants.* The single-thread invariants the user writes anyway, plus the mechanical one.
  No inference exists in Verus.
- *Helper functions.* The hard one. Verus never inlines exec calls; a callee is `assert req; havoc;
  assume ens` (`vir/src/sst_to_air.rs:1847-2036`), so accesses inside helpers are invisible to the caller's
  query. Either accesses stay in the kernel body, or helpers carry access summaries in their contracts
  (the footprint approach), or an exec-inlining pass is written ([EST] 300-500 lines, no precedent).
- *Aliasing of buffers* must be excluded by preconditions (the paper's SSM false positive).
- *Witnesses.* Verus discards the model (`rust_verify/src/verifier.rs:927`). To name the other access, use
  the observer interface (`air/src/query_result_observer.rs:18-59`: `model_defs`, `eval_bool_expr`), or split
  the query per logged site.

### 4.3 Vehicle and size

Start with a macro that emits the companion function next to the kernel: section 4.1 is its output. The
two copies live in separate blocks, so only the token identifier is renamed; accesses are found by name.
[EST] 300-500 lines of macro.

Move it into the compiler when name resolution, helpers or diagnostics demand it. Then a query kind is
the right vehicle, by the check-api-safety precedent:

- a third body in `FunctionSstX` beside `safe_api_check` (`vir/src/sst.rs:464-466`), built in
  `function_to_sst` (`vir/src/ast_to_sst_func.rs:1106-1113`) by lowering the body twice in one `State`,
  which already renames colliding locals (`vir/src/ast_to_sst.rs:88-99`);
- a lowering mode in `State` that adds the log step or the assertion at access calls, at the place where
  the invariant-mask check adds its assertions (`vir/src/ast_to_sst.rs:1500-1515`; state field `:119`);
- `Style` and the op generator (`rust_verify/src/commands.rs:23-30`, `:129-134`, `:146`, `:246-294`), the
  result level (`rust_verify/src/verifier.rs:1526-1529`), a `-V` key (`rust_verify/src/config.rs:122`, `:145`, `:892`).

[EST] 800-1,200 lines in 15-18 files. Basis: `4e6fccee` (16 files, +481) and `b32f1f61` (17 files, +512),
which together are check-api-safety.

---------------------------------------------------------------------------------------------------

## 5. (D) Attribute and item plumbing; out-of-tree routes; macro or compiler

### 5.1 Adding a `#[verifier::...]` attribute [RAN]

The set is closed: `parse_attrs` ends in `_ => return err_span(span, "unrecognized verifier attribute")`
(`rust_verify/src/attributes.rs:790`; the same for `verus::internal` at `:943-945`). e1:

```
error: unrecognized verifier attribute
 --> e1_unknown_attr.rs:3:1
  |
3 | #[verifier::gpu_kernel]
```

Edit points for one function attribute, as done in the prototype:

1. `enum Attr` variant (`rust_verify/src/attributes.rs:245-419`);
2. a parse arm (`:468-791`);
3. a `VerifierAttrs` field (`:1317-1381`), its initializer (`:1523-1585`), its fold arm (`:1587-1678`);
4. a `FunctionAttrsX` field (`vir/src/ast.rs:1577-1652`; the struct is serialized, so the attribute is
   exported with the crate);
5. three struct literals: `rust_verify/src/rust_to_vir_func.rs:279` and `:1576`,
   `rust_verify/src/automatic_derive.rs:479`.

Measured: 34 lines for one attribute with three roles (`attributes.rs` +18, `ast.rs` +13,
`rust_to_vir_func.rs` +2, `automatic_derive.rs` +1); two more roles cost 7 lines. One attribute with an
argument is cheaper to carry in a fork than several attributes.

### 5.2 Can an out-of-tree crate avoid compiler changes?

| Route | Works? | Evidence | Limit |
|---|---|---|---|
| library with `external_body` specs and tokens | yes | experiment; e3, e4 | cannot see control flow (e6) or stop fabricated ids (e5) |
| third-party tool attribute | accepted, ignored | e2: `#![register_tool(gpu)]`, `#[gpu::kernel]`, `1 verified`; `attr_to_tree` returns `Ok(None)` for other paths (`rust_verify/src/attributes.rs:206`); `#![feature(register_tool)]` must not be repeated, Verus injects it and rustc reports "the feature `register_tool` has already been enabled" | nothing reads it; a fork could, from HIR, without touching the attribute enum |
| function-like macro over `verus!` | yes | `state_machines_macros` (11,600 lines) parses with `verus_syn` and emits `vstd::prelude::verus!{..}` (`state_machines_macros/src/to_token_stream.rs:474`, `:483`, `:1185`); it depends only on `verus_syn`, `quote`, `proc-macro2`, `indexmap` | no name resolution; code must be inside the macro |
| `contrib-hooks` provider | yes | below | needs `verus_builtin_macros` rebuilt with the feature, and vstd rebuilt against it |
| external tool over `--log vir` | plausible | the log is an S-expression dump of name-resolved, mode-checked VIR with spans, e.g. `(@ "e2_tool_attr.rs:5:1: 5:28 (#0)" (Function :name (Fun :path e2_tool_attr::k) ...` | read-only, unstable format, not in Verus's diagnostics [NOT TESTED beyond inspecting the log] |
| observer | no, without a fork | `-V observer=vir-only` runs and receives every function body (`vir/src/context.rs:887-894`, `vir/src/vir_observer.rs:38-44`), but observers are a compiled-in table (`rust_verify/src/observers.rs:8-44`) and can only emit notes (`:56-69`) | a fork needs one file and one match arm |
| diagnostic item | no | closed table, `panic!("unexpected verus diagnostic item {}", name)` (`rust_verify/src/verus_items.rs:832-835`) for `verus::` names; other names are ignored | |

The `contrib-hooks` seam [RAN]. `builtin_macros/src/contrib/hooks.rs:1-133` (commit `89690b39`, 2026-07-20, an
external contribution of 142 lines) describes "a stable seam that lets out-of-tree tooling observe and
rewrite the `verus_syn` item lists that flow through `contrib` before `verus!` processes them". The provider is
a file named by `VERUS_CONTRIB_HOOKS_FILE` and `include!`d when the crate is built with feature
`contrib-hooks`; it is called from `visit_items_prefilter` (`builtin_macros/src/syntax.rs:1943-1944`).

- I enabled the feature in the clone (one line in `builtin_macros/Cargo.toml`; `vargo` has no flag for it)
  and pointed the variable at `hooks/hooks_provider.rs`, 89 lines, which instruments each `if` of a function
  marked `#[gpu_kernel]` with updates of a ghost flag. `verus_builtin_macros` rebuilt in 15.78 s; vstd was
  re-verified by the build.
- `hooks/h1_kernels.rs` on that build: `5 verified, 2 errors`; the two kernels with a primitive under or after
  lane-dependent control are rejected at the primitive, the kernel with divergent code between primitives
  is accepted.
- The same file on the upstream binary: `error: cannot find attribute 'gpu_kernel' in this scope`.
- With the feature on and the variable unset the build fails with the documented message (reproduced:
  the log of a rebuild without the variable shows "the `contrib-hooks` feature is enabled, but
  the VERUS_CONTRIB_HOOKS_FILE environment variable ... is not set").
- The same kernel body without the marker is accepted. A macro is opt-in.
- The route for cargo-verus projects (`[patch.crates-io]`, `hooks.rs:65-74`) is [NOT TESTED].

### 5.3 Could a proc macro do A and B instead of the compiler?

Yes as instrumentation, no as enforcement.

`macro/d1_macro_expanded.rs` [RAN, upstream] is what the macro would emit: a ghost flag `div` in the lane's
token, `proof { __diverge(c); }` at the head of each branch of a non-uniform `if`, a restore after it, and
`true` instead of the saved value when a branch contains an exit; primitives `requires !c.div` with a custom
message. Result: `4 verified, 2 errors`, the two errors being the expected rejections. The same file shows
the limit: a user who calls `__restore(c, false)` inside a divergent branch is accepted.

| | Compiler pass (section 2) | Proc macro |
|---|---|---|
| finds primitives | by the callee's attribute, through aliases, re-exports, methods, generics | cannot; it instruments all control flow and lets `requires !div` do the rest |
| code it does not see | none: any call to a primitive from any function is checked (R0) | functions outside the macro, macro-generated code inside it |
| forged state | not applicable | reserved operations are callable by name; protection is by convention |
| helper functions | attribute travels in `.vir` | each helper must also be wrapped; the flag is threaded through contracts |
| instance ids (B) | cannot be fabricated | counters work (the `for` desugaring is the precedent) but can be fabricated |
| error messages | compiler diagnostics with labels | the library's `custom_err` at the primitive; no pointer to the guard |
| build | fork, or upstream hook | rebuilt `verus_builtin_macros` or a wrapper macro crate |

"By convention" is also how Verus protects its own macro-to-compiler interface: a hand-written
`#[verus::internal(proof)]` is accepted (e8: `2 verified, 0 errors`). And Verus's pattern for closing such gaps
is a small compiler check that the macro's output has exactly the generated shape
(`rust_verify/src/rust_to_vir_expr.rs:1335-1347`). The same split fits here: the macro instruments, a small
pass enforces R0 and the shape.

### 5.4 Maintenance cost

- Compiler side: Verus follows every Rust release (12 bumps in 12.5 months). The forked rustc crates are
  where bumps land (26 / 61 / 128 files in the last three); `source/vir` was not touched by any of them. A
  pass in `vir` plus attribute plumbing meets (a) changes to `StmX` (9 commits a year), (b) `attributes.rs`
  (19 commits in 6 months, one of them the 1.100 bump), (c) three struct literals. A HIR or MIR pass sits
  in the bump path every six weeks.
- Macro side: no rustc API at all. It follows `verus_syn`, which the workspace pins exactly
  (`Cargo.toml:101`, `=0.0.0-2026-11-01-0251`), and the `verus!` surface syntax
  (`builtin_macros/src/syntax.rs`: 33 commits in 6 months). In the bumps to 1.98, 1.99 and 1.100,
  `builtin_macros` and `dependencies/syn` changed in 2, 0 and 1 files.
- Both must match the Verus release they are used with; neither depends on the toolchain that compiles
  the kernel.

---------------------------------------------------------------------------------------------------

## 7. (F) Staged roadmap

Effort is for one person who knows Verus's internals moderately well. [EST] throughout.

| Stage | Content | Compiler change | Effort | Main technical risk |
|---|---|---|---|---|
| 1. Library only | trusted primitives, tokens, phase counters, footprints or the hand-written two-thread function, `uniform` with closed witnesses | none | 1-2 weeks on top of the prototypes | Condition 2 is unchecked: divergent kernels verify (e6); user-written ids can be fabricated (e5). Anything proved at this stage is conditional on a manual participation review |
| 2. Proc macro | `#[gpu_kernel]` instrumentation (flag for participation, loop counters), generated two-thread companion function; delivered through `contrib-hooks` or a wrapper macro like `state_machines_macros` | none (rebuild of one proc-macro crate) | 3-5 weeks; [EST] 600-1,000 lines for full control flow, against 89 for `if` only | no name resolution; opt-in (an unmarked kernel is accepted); reserved operations by convention; pinned to one `verus_syn`; the hook route under cargo-verus is untested |
| 3. Small compiler hooks | role attribute; SST participation pass with R0-R2; trusted-role policy; tests; optionally the loop counter and the argument-shape rule | 800-1,100 lines in 9-10 files (382 exist) | 2-3 weeks to harden, then a rebase roughly monthly | soundness of syntactic rules: two holes were found in the first hour of probing; `for` loops; trait methods; no mechanized argument yet |
| 4a. Automation: two-thread query in the compiler | query kind, access roles, diagnostics through the observer | 800-1,200 lines in 15-18 files | 4-6 weeks | helper functions (no exec inlining in Verus); read values are unconstrained, so data-dependent kernels need user facts |
| 4b. Automation: fewer witnesses | mutable-variable uniformity rule; uniform `for` loops | 200-400 lines | 2-3 weeks including review | a second syntactic uniformity analysis; `&mut` aliasing |
| 4c. Automation: inferred footprints and invariants | Faial as a suggestion engine whose output Verus checks | none | open | Faial has no Rust front end |
| 4d. Relational mode | two-run predicate, product construction | 1.5-2.5k lines | months; research | determinism model, relational invariants |

Stages 2 and 3 are alternatives for participation, not a sequence that must be followed: the prototype of
stage 3 already exists and is smaller than a complete stage 2 macro. The macro is still the right vehicle
for the two-thread companion function and for anything that must work on an unmodified Verus.

---------------------------------------------------------------------------------------------------

## 8. What should not go in the compiler

1. **The semantic obligations.** Keep them as preconditions of library functions. The pass stays purely
   structural, the error text stays in the library, and no new VC kind is needed.
2. **The GPU model.** Intrinsic specifications, `ord(p)` / `req(p)`, full-mask requirements, phase counters,
   the memory model, launch facts. All of it is `external_body` and `requires` / `ensures` in an external
   crate.
3. **Uniformity inference for exec values.** It is not needed for soundness of the witness approach, it is
   the error-prone part historically.
4. **A relational or two-run facility.** Section 2.3 (2).
5. **New surface syntax.** `af0dcbef` needed 67 files, about 2,200 lines of them in the forked `syn`; the
   `no_unwind` clause needed 46 files. Everything above uses attributes and ordinary calls.
6. **New builtins recognized by diagnostic item.** The table is closed and erasure matches on it
   exhaustively. Role attributes on library functions do the same job (section 3.2).
7. **Anything in the forked rustc crates, and HIR or MIR passes.** That is where every toolchain bump lands.
8. **Synthesized parameters or inserted `&mut` calls.** Inserted VIR is never seen by rustc's borrow checker.
9. **Loop-invariant and footprint inference.** Verus has none; Faial does this well.
10. **Code generation and target conformance.** `source/docs/project-goals.md:15`. The structural rules are
    about the source program; the guarantee still assumes a conforming target, and the paper has not tested
    a Rust front end.
11. **Counterexample extraction.** Use the observer's query-result interface.

---------------------------------------------------------------------------------------------------

## 9. Not established

- No soundness proof of rules R0-R2; the prototype was only tested on the 26 kernels above (18 rejected,
  8 accepted, plus the two false-witness cases) and on 12 of
  Verus's own test suites. The full `rust_verify_test` suite was not run.
- Trait methods, async code and `#[verifier::loop_isolation(false)]` loops were not exercised with roles.
- Verification-time cost of the per-loop counter on large crates was not measured beyond vstd and two
  examples.

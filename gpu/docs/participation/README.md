# The participation check for SIMT (GPU) kernels

The participation pass (commit "Participation pass for GPU kernels" on this branch) makes Verus enforce the part of the WarpDRF contract that no
library precondition can express: every primitive is executed by its complete group (WarpDRF
Condition 2, complete-group configuration). There are three nested groups: the warp, the
thread block, and the cluster of thread blocks. With it, kernels can be written per thread,
CUDA-style, and checked by Verus alone; `gpu/lib/gpu.rs` is the library that uses it.

The cluster level was added on 2026-11-28, after the independent review below. It is the
same check with one more level: a third value of the level and a fourth point in the
divergence order. It has its own tests and has not been reviewed by anyone else.

- Base: Verus `bfffda99` (2026-11-27, Rust 1.100.0). The patch applies cleanly there.
- Size: 13 files, 2,592 inserted lines: 1,096 in the compiler (853 of them the new file
  `vir/src/warp_participation.rs`) and 1,496 of tests
  (`rust_verify_test/tests/warp_participation.rs`, 80 tests, 22 of them for the cluster
  level).
- No change to the SMT pipeline, the surface syntax, the forked rustc crates, or vstd.
- It does not apply to the release `0.2026.10.18.7d82994`: most of the touched files have
  moved. Porting it there means redoing the attribute plumbing; the pass file itself is new.

## Build, test

```
cd source && source ../tools/activate && vargo build --release
vargo test --release -p rust_verify_test --test warp_participation
gpu/tests/model/run.sh                       # 121 hand-encoded kernels
gpu/docs/participation/audit/check.sh        # the review's reproductions
```

## The kernel profile

The guarantee below holds for code checked like this, and only then:

```
verus --no-cheating --no-external-by-default <crate root>
```

with the kernel code below an item marked `#[verus::untrusted]` and `#[forbid(unsafe_code)]`,
and the device library in a `#[verus::trusted]` module (or another crate). The library's
harness (`gpu/tools/harness.py`) generates such a root. A crate that kernel code
calls into must be checked the same way, or be trusted.

## What a library writes

One attribute with a level and a role, on exec functions:

| Attribute | On | Meaning |
|---|---|---|
| `#[verifier::warp(primitive)]` | trusted functions | must be executed by the complete warp (`__syncwarp`, shuffles, warp reductions, `mma.sync`) |
| `#[verifier::block(primitive)]` | trusted functions | must be executed by the complete thread block (`__syncthreads`) |
| `#[verifier::cluster(primitive)]` | trusted functions | must be executed by the complete cluster of thread blocks (the cluster barrier) |
| `#[verifier::warp(convergent)]` | kernel helpers | may call warp primitives; must be called with the warp together |
| `#[verifier::block(convergent)]` | kernel helpers | may call block and warp primitives; must be called with the block together |
| `#[verifier::cluster(convergent)]` | kernel bodies and helpers | may call any primitive; must be called with the cluster together |
| `#[verifier::L(uniform)]` for a level `L` | trusted functions | any threads of one group of level `L` that execute one dynamic instance of the call get the same result; the function's own precondition must make that true |
| `#[verifier::L(primitive, uniform)]` | trusted functions | both, e.g. a guard that also advances shared ghost state |

The levels are ordered `cluster < block < warp`. A launch without cluster dimensions has
clusters of one block, so for it "the cluster is together" and "the block is together" say
the same thing.

For a trait method the role is declared on the method in the trait and inherited by every
implementation. An implementation cannot add or change a role. A role is an error on a spec,
proof or async function, on anything that is not a function, and when given twice.

The semantic obligation ("the lanes agree on this value") stays in the library: it is the
precondition of the `uniform` function and reaches the solver as an ordinary precondition
check. The pass itself proves nothing semantic.

## The rules

Per function body, on SST. The pass tracks how far control may have diverged: not at all
(the cluster is together), between blocks (each block is together), between warps (each warp
is together), or between lanes.

- **R0, containment.** A call to a `primitive` or `convergent` function is allowed only in a
  `convergent` function, never inside a closure, and such a function is never used as a
  function value. Its type arguments must pin down the code that runs: none of them may
  mention a `dyn` type (a `dyn` receiver, a generic function instantiated with `dyn`) or an
  associated type (which may stand for `dyn`).
- **R1, guards.** Inside a branch or loop, control has diverged as far as its condition may
  differ between threads. A condition is uniform for a group if it is built from constants,
  pure operations, spec function calls and uniform variables. A variable is uniform if it is
  bound by `let` with an initializer (not `let mut`, not initialized later), under uniform
  control, from a `uniform` result or a uniform expression. A `uniform` result counts only
  if the call's type arguments pin down the callee. A guard evaluated in a loop condition is
  checked like a call at the loop head.
- **R2, early exits.** After a `return`, `break` or `continue` that only some threads take, the
  rest of the enclosing blocks has diverged accordingly. A loop that some threads can leave or
  cut short before others has diverged as a whole. Control reconverges at the end of a
  branch or labeled block, after a loop, and when a callee returns.
- A `warp` primitive or convergent function may be called where control has not diverged
  between lanes; a `block` one where it has not diverged between warps; a `cluster` one only
  where it has not diverged at all.

Per crate, on VIR, in a crate that has convergent functions:

- **Checked code only.** Every implementation of a convergent trait method must be code that
  Verus checks. So must every implementation that a call relies on in code reachable from a
  convergent function: the implementations of a trait called generically, and the ones that
  satisfy the trait bounds of a callee. No call may rely on an implementation that Verus has
  dropped from its records.
- **Termination.** Code reachable from a convergent function, and every checked `Drop::drop`,
  cannot switch termination checking off: no `exec_allows_no_decreases_clause` (on the
  function, module or crate), no `assume_termination` on a function or a loop, no call to a
  function that carries either. Reachability follows calls, function values, inherited
  default methods and the implementations named by a call.

Trust policy added to `--no-cheating`, for untrusted code:

- the roles `primitive` and `uniform` are not allowed, also not when an implementation gets
  them from a trait declared in trusted code;
- `#[verifier::exec_allows_no_decreases_clause]` and loop-level
  `#[verifier::assume_termination]` are not allowed;
- `#[verifier::external]` on a trait implementation is not allowed for a type that verified
  code can use (verified code could run it through the trait: a generic call, an operator, a
  drop). An implementation for a type that is itself marked external is left to Verus's
  existing rules for making such a type usable.

Errors of the pass are reported together and stop the run before anything is sent to the
solver, like type and mode errors. The crate-level rules stop at their first error.

## Why the rules give Condition 2

Say a group (a warp, a block or a cluster) is *together* at a program point if all its
threads reach that point in the same dynamic instance: the same activation of the enclosing function and
the same iterations of the enclosing loops. The claim, by induction along the reference
execution of a launch:

> At every point the pass treats as uniform for a group, that group is together, and its
> threads agree on every variable the pass treats as uniform for the group.

- *Entry.* A kernel body is `cluster(convergent)` and the launch starts every thread of the
  cluster at its entry. A convergent function is called only where its group is together (R0
  and the call rule), so the group enters it together.
- *Straight-line code.* Threads that are together stay together. An initialization from a
  uniform expression gives every thread of the group the same value; one from a `uniform`
  function does so by that function's (trusted) contract.
- *Branches.* If the condition is uniform, the group takes one branch and stays together.
  If not, nothing is claimed inside the branches, and the threads meet again at the join,
  unless some left early, which R2 accounts for.
- *Loops.* If the condition is uniform and no thread can leave or cut an iteration short
  under divergence, then by induction on the iteration count the group is together at every
  loop head, evaluates the guard together, and leaves together. Otherwise nothing is claimed
  inside the loop, and the threads that entered it meet again after it, unless some returned
  or broke out of an outer loop (R2).
- *Calls.* A function without a role contains no primitive (R0), so its internal divergence
  does not matter; its callers are together again when it returns. A call whose type
  arguments pin down the callee reaches the same function in every thread; other calls to
  functions with roles are rejected.

A primitive is called only at points that are uniform for its group, so each of its dynamic
instances is executed by the complete group.

The argument needs three things, and this is where the kernel profile comes in:

1. *Every thread terminates*, so that "meet again" is true. Supplied by Verus's decreases
   checking, the termination rules above, and the policy that untrusted code cannot opt out.
   The library also restricts what kernel code may call (`opens_invariants none`); that
   restriction is required, not optional: it is what keeps blocking library functions out.
2. *No thread runs code that the checks have not seen.* Supplied by the checked-code rules,
   `--no-external-by-default` for code outside `verus!`, the policy on external trait
   implementations, and `--no-cheating` for `unsafe`, `assume` and trusted roles.
3. *The `primitive` and `uniform` roles are put on the right functions* (trusted library).

It is an argument on paper. It has not been checked against the Rocq development of the
WarpDRF paper, whose mechanised theorem covers one warp.

## Independent review

A reviewer who had not written the pass looked for programs it wrongly accepts
(`audit/findings/`, 58 commands, with `audit/before_fixes.txt` as first observed). The
per-function rules (guards, early exits, the loop fixpoint, uniform variables) held up in
about 120 attempts. Eleven kinds of hole were found around them, and five of them were
reproduced on the real library under the full profile, as accepted kernels that race, run
unchecked code, or leave half a warp short of a `__syncwarp`:

| Finding | Fixed by |
|---|---|
| an unchecked implementation that Verus drops from its records | calls may not rely on unrecorded implementations; external trait implementations rejected in untrusted code |
| an inherited default method hides what it calls | reachability follows inherited default bodies |
| `dyn` behind an associated type | associated types rejected among the type arguments of calls to functions with roles |
| unchecked or non-terminating `Drop` | external trait implementations rejected in untrusted code; checked drops are treated as kernel code; termination opt-outs rejected in untrusted code |
| function values, and implementations passed through type arguments (`Option<S>::clone`, `==`, `?`) | reachability follows function values and the implementations a call names, and requires them to be checked |
| the crate-level rules stop at crate boundaries | the profile: a crate that kernel code calls into is checked the same way |
| a `uniform` result obtained through `dyn` | not treated as uniform |
| an untrusted implementation inherits `uniform` from a trusted trait | rejected with `--no-cheating` |
| a role on an `async fn` | rejected |
| two role attributes, roles on modules or impl blocks, on broadcast lemmas, ghost primitives | rejected: one role, on exec functions only |
| a hand-written `#[verus::internal(external_trait_blanket)]` | that flag no longer exempts an implementation |

`audit/check.sh` re-runs the reproductions. Nine are still accepted, each listed with its
reason in `audit/expected_accepted.txt`: two were false alarms of the pass (labeled blocks),
two are library crates, one is a role on a function outside `verus!` (ignored, with a
warning), and four are outside the kernel profile (an unchecked `Drop` implementation without
`--no-external-by-default` or `--no-cheating`; a callee crate not checked with `--no-cheating`).

The fixes were not reviewed a second time. The cluster level came after the review and was
not part of it.

## Limits

- `for` loops: the exit depends on an iterator, which is not uniform for the pass, so a `for`
  loop cannot contain a primitive. Use `while` with a guard.
- A lane-dependent `continue` makes the whole loop divergent, like a `break`.
- Only a `let` with an initializer makes a uniform variable. A flag that is reassigned, or
  initialized after its declaration, is not uniform.
- An associated type cannot appear among the type arguments of a call to a function with a
  role, even where it is harmless.
- A function with a role cannot be mentioned as a value, also not in a specification.
- `--no-verify` skips the pass together with verification, and `--verify-module`,
  `--verify-only-module`, `--verify-root` and `--verify-function` skip the per-function rules
  for what they do not select.
- Outside the kernel profile the checked-code rules have known gaps: an unchecked `Drop`
  implementation is not visible in VIR at all.
- Not policed: `#[verus::internal(..)]` attributes written by hand; `cfg`-dependent code
  (Verus checks the configuration it is run with).
- Exec floating-point results are not deterministic in Verus, so a guard on a float cannot be
  proved uniform unless the library specifies the operation.
- The compiler that produces PTX must keep each primitive where the source put it. The pass
  says nothing about that.

## Results

See `REGRESSION.txt` for the numbers of the last run.

## Maintaining it

The pass lives in `vir`, which no Rust toolchain bump touched in the three bumps before
`bfffda99`. A rebase meets: changes to `sst::StmX` and `ExpX` (the pass matches on them
exhaustively, so the compiler points at what moved), `FunctionAttrsX` struct literals in
`rust_to_vir_func.rs` and `automatic_derive.rs`, the attribute parser in
`rust_verify/src/attributes.rs`, the item classifier in `rust_verify/src/external.rs`, and
the function checks in `vir/src/well_formed.rs`.

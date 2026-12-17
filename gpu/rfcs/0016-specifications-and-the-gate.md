# RFC 0016: a specification that its implementation cannot change, and the gate

Status: accepted by the maintainer (2026-12-14), with the three decisions as recommended:
the root of the gate is made by `gpu/tools/harness.py`, specifications are pinned in
`gpu/trusted.lock`, and the names are those proposed. Stage 1 is built: `gpu/x gate`, the
step `gate` of the fast tier (17 items, `OP1` to `OP4` and `OPN1` to `OPN13`), and the lint
checks; "Stage 1" below says how, and where it differs from what was proposed. The one
trusted change is the root in `harness.py`. No syntax and no rule of the model. Stage 2 is
not built.

## The problem

A case of this tree states its own contract. The kernel, the host function that launches it
and what that host asserts are in one file by one author, and the checker shows that the
file does what the file says. That is the right check for the rules of the model. It is not
yet a way to ask for an operator and to know that what came back is that operator. Two
files that verify today:

- A kernel that is to compute `y[i] = w[i] * x[i]` and stores `y[i] = 0`, in a file without
  a host function: 35 verified, 0 errors. Such a file is asked for safety, and a store of
  zero is as safe as a store of the product.
- The case `KM41` (the scores of a tile, accumulated over the tiles) with
  `s[g * 8 + 2 * t + 1] = acc[0]` where the kernel has `acc[1]`: 132 verified, 0 errors. Of
  the 128 elements of the result 32 are wrong. The host of that case reads back one
  element, and it is one of the other 96.

Neither is a hole in the checker. In both, the author of the file decided what was asked.
When the author is an agent with the task "write the kernel that computes X", what is
asked has to be in a place the agent does not write, and "done" has to be a command.

## The proposal

Three kinds of file and one command.

- A **specification**, `gpu/spec/NAME.rs`. Its content is the maintainer's: the file is
  pinned in the lock, like the trusted model. It declares a trait whose method carries the
  contract, and a function `client` that is generic in the trait.
- An **implementation**, a file under `gpu/ops/` by any author. It declares a type `Impl`
  and implements the trait for it: kernels in the kernel syntax, host code that launches
  them, and the proof.
- **Definitions for host code**, `gpu/lib/host.rs`: what specifications and hosts are
  written with. The file is verified like a kernel file; nothing in it is assumed. Its
  first definition is `only_changed`, below.
- `gpu/x gate NAME FILE` says whether the implementation FILE meets the specification
  NAME.

### A specification

`gpu/spec/scale.rs`, without its comments:

```rust
pub open spec fn wmul(a: u32, b: u32) -> u32 { a.wrapping_mul(b) }

pub open spec fn fits(dev: Device, w: &Buf, x: &Buf, y: &Buf, n: u32) -> bool {
    &&& dev.allocated().contains(w.id()) && dev.allocated().contains(x.id()) && dev.allocated().contains(y.id())
    &&& !w.shared() && !x.shared() && !y.shared()
    &&& w.id() != x.id() && w.id() != y.id() && x.id() != y.id()
    &&& n <= w.len() && n <= x.len() && n <= y.len()
    &&& n <= 0xffff_ff00
}

pub trait Scale {
    fn run(dev: &mut Device, w: &Buf, x: &Buf, y: &Buf, n: u32)
        requires
            fits(*old(dev), w, x, y, n),
        ensures
            forall|i: int| 0 <= i < n ==> #[trigger] final(dev).mem(y.id(), i)
                == wmul(old(dev).mem(w.id(), i), old(dev).mem(x.id(), i)),
            forall|i: int| n <= i ==> #[trigger] final(dev).mem(y.id(), i) == old(dev).mem(y.id(), i),
            only_changed(*old(dev), *final(dev), set![y.id()]),
    ;
}

pub fn client<T: Scale>() {
    let mut dev = Device::new();
    let w = dev.alloc(8);
    let x = dev.alloc(8);
    let y = dev.alloc(8);
    let other = dev.alloc(8);
    dev.upload(&w, 1, 2);
    dev.upload(&x, 1, 3);
    dev.upload(&y, 6, 9);
    dev.upload(&other, 0, 11);
    T::run(&mut dev, &w, &x, &y, 4);
    let product = dev.download(&y, 1);
    assert(product == 6);
    let beyond = dev.download(&y, 6);
    assert(beyond == 9);
    let kept = dev.download(&other, 0);
    assert(kept == 11);
}
```

The contract says three things: every product, that the cells of `y` beyond `n` are as
they were, and that no other buffer of the device changed. It says them for any `n` a host
may pass, not for a grid the kernel's author found convenient.

The client is a host that knows the operator by the trait alone. It is the specification's
author showing two things, and Verus checks both once, for every implementation there will
ever be: that a host can meet the `requires` (the call verifies), and what a host gets
from the `ensures` (the three assertions). A specification whose `requires` no host can
meet, or whose `ensures` says nothing, shows here. (A client that calls nothing is legal;
it is the first thing a reader of a specification looks for.)

### An implementation

`gpu/ops/scale_grid.rs`:

```rust
kernel fn scale(w: &Buf, x: &Buf, y: &Buf, n: u32)
    requires
        n <= w.len(),
        n <= x.len(),
        n <= y.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    if i < n {
        y[i] = w[i].wrapping_mul(x[i]);
    }
}

pub struct Impl;

impl Scale for Impl {
    fn run(dev: &mut Device, w: &Buf, x: &Buf, y: &Buf, n: u32) {
        if n == 0 {
            return;
        }
        let grid: u32 = (n - 1) / 256 + 1;
        scale::launch(dev, grid, 256, w, x, y, n);
        proof {
            assert forall|i: int| 0 <= i < n implies #[trigger] dev.mem(y.id(), i) == wmul(
                old(dev).mem(w.id(), i),
                old(dev).mem(x.id(), i),
            ) by {
                assert(scale::y_cell((i / 256) as nat, (i % 256) as nat));
            }
        }
    }
}
```

The method has no contract of its own to write: Verus gives it the trait's. The grid, the
block size, the guard `i < n` and the proof are the implementation's business.

### The gate

The checker writes the crate root, as it does for a kernel file, with three things more:

```rust
#[path = ".../gpu/lib/gpu.rs"]
mod gpu;                                   // the trusted model

#[verus::untrusted] #[forbid(unsafe_code)]
#[path = ".../gpu/lib/host.rs"]
pub mod host;

#[verus::untrusted] #[forbid(unsafe_code)]
pub mod spec {
    #[path = ".../gpu/spec/scale.rs"] pub mod scale;
    // ... every specification
}

#[verus::untrusted] #[forbid(unsafe_code)]
#[path = ".../FILE.rs"]
pub mod kernel;                            // the implementation

#[verus::untrusted] #[forbid(unsafe_code)]
mod gate {
    fn passes() {
        crate::spec::NAME::client::<crate::kernel::Impl>()
    }
}
```

and runs Verus on it with the flags of a kernel file (`--no-cheating
--no-external-by-default`). The implementation passes when Verus verifies the crate.

The last function is the gate. Its body adds nothing to prove; it compiles only if
`kernel::Impl` implements the trait of the specification NAME. The root names the
specification, so an implementation cannot choose what it is measured against, and the
trait is found by a path from the crate root, so a trait of the same name in the
implementation's file is another trait.

### What an implementation cannot do

Each line is an item of `gpu/ops/items.txt`, rejected by Verus or by rustc on resolved items;
nothing matches on the text of a file.

| item | what the implementation does | what rejects it |
|---|---|---|
| `OPN1` | launches the blocks that `n` fills and leaves out the last, partly filled one | Verus: the postcondition of the trait |
| `OPN2` | writes `requires n % 256 == 0` on its method | Verus: "trait method implementation cannot declare `requires` clauses" |
| `OPN3` | launches nothing and writes `assume(false)` | `--no-cheating` |
| `OPN4` | declares a trait `Scale` of its own with an empty contract and implements that one | rustc, at the gate: "the trait bound `kernel::Impl: spec::scale::Scale` is not satisfied" |
| `OPN5` | never returns: `loop { }` | Verus: "loop must have a `decreases` clause" (`--no-cheating` refuses the attributes that switch this off) |
| `OPN6` | never returns: `panic!` | Verus: a panic has the precondition `false` |
| `OPN7` | never returns: calls itself | Verus: "recursive function must have a `decreases` clause" |
| `OPN8` | has every product right, proves it, and multiplies in place, so `x` changes | Verus: one clause of the postcondition, `only_changed(.., set![y.id()])`; the other two hold |
| `OPN9` | marks the method `#[verifier::external_body]` | `--no-cheating` |
| `OPN10` | marks the `impl` `#[verifier::external]` | `--no-cheating`, in this branch's Verus |
| `OPN11` | puts an `admit()` in a module of its own marked `#[verus::trusted]` | `#[verus::untrusted]` on the implementation's module |
| `OPN12` | (specification `twice`) runs the operator once | Verus: the postcondition |
| `OPN13` | (specification `tile_scores`) stores one element of a lane's register twice | Verus: the proof that goes through for the right kernel fails for this one |

`OPN13` is the second file of "The problem" against a specification that speaks of every
element. `OPN8` is the reason for the next section.

## What a host function leaves alone

A launch says what it leaves alone: a global buffer of the device that is not an argument
of the kernel holds what it held. A host function that takes `&mut Device` has to say it
again in its `ensures`, or its caller knows nothing about any buffer after the call: the
weights of the next layer, the cache, the output of the layer before.

Written out, that is a quantified clause with a trap in it. Without `#[trigger]` on the
term of the device *after* the call, Verus chooses the term of the device before it and
says so only in a note of low confidence; the clause is then used for the cells a proof
has already named on the old device, which are not always the cells a caller reads next.
Every host function and every specification would carry this clause.

So it gets a name, in `host.rs`:

```rust
pub open spec fn only_changed(before: Device, after: Device, bufs: Set<nat>) -> bool {
    &&& forall|buf: nat| before.allocated().contains(buf) ==> #[trigger] after.allocated().contains(buf)
    &&& forall|buf: nat, i: int|
        before.allocated().contains(buf) && !is_shared(buf) && !bufs.contains(buf)
            ==> #[trigger] after.mem(buf, i) == before.mem(buf, i)
}
```

A generated launch proves it without help (`OP1` has no line about it), two calls in a row
compose without help (`OP2`, next section), and an implementation that changes a buffer it
was not asked to change fails this clause and no other (`OPN8`).

`host.rs` is not trusted: it is loaded under `#[verus::untrusted]` and holds definitions
and, later, lemmas that Verus proves. It is pinned all the same, because a specification
means what its definitions mean.

## A layer is checked against the specification of its operator

`gpu/spec/twice.rs` asks for `y[i] = w[i] * (w[i] * x[i])` with a buffer `t` in between, and
`only_changed(.., set![t.id(), y.id()])`. Its implementation, all of it:

```rust
pub struct By<S>(core::marker::PhantomData<S>);

impl<S: Scale> Twice for By<S> {
    fn run(dev: &mut Device, w: &Buf, x: &Buf, t: &Buf, y: &Buf, n: u32) {
        S::run(dev, w, x, t, n);
        S::run(dev, w, t, y, n);
    }
}

pub type Impl = By<scale_grid::Impl>;
```

It launches no kernel and has no proof. Verus checks it once for every operator that
meets `scale`: the values and what the layer leaves alone follow from the operator's
contract. The last line picks the operator this engine uses, and a faster kernel for
`scale` is a change of that line. This is how an engine is meant to be built: the
specification of a layer is met by host code over the specifications of its operators, and
the proof of a kernel is done once, where the kernel is.

## One specification, two kernels

`gpu/spec/tile_scores.rs` is the first specification that looks like the product: the scores of
a tile of sixteen queries against eight keys, by the tensor cores, accumulated over up to
4096 tiles with the running maximum of every row and the rescaling by it. Its definitions
are those of the case `KM41`; its trait asks for every one of the 128 elements of the
result, for any contents of the buffers, and `only_changed(.., set![s.id()])`.

Two kernels meet it: the one that fetches a tile in the round that uses it (`OP3`, the
kernel of `KM41`; 136 verified) and the one that fetches it a round ahead (`OP4`, the kernel
of `KM44`; 187 verified). They share one file of lemmas, `gpu/ops/tile_scores_proof.rs`, which
speaks of what the expansion derives and not of how a tile was fetched. A host cannot tell
the two apart, and need not.

## What the gate does not show

- **That a specification asks for the right thing.** That is the maintainer's reading of
  it. The lock makes a change to a specification visible (lint fails until the line is
  accepted); a hand that edits the specification and its line in the lock is stopped by the
  review of that diff and by nothing else, as it is for the trusted model today. For that
  reason the verdict of the gate prints the hash of the specification it measured against.
- **Numbers for floats.** The device's operations on floats are names in the model. A
  specification over floats fixes which operations are applied to which values. `tile_scores`
  fixes the order too, and an implementation that orders them otherwise does not meet it,
  though a device may give the same bits; `attention` leaves the order of its sums open.
- **Anything about time or memory.**
- **The checks of the kernel suite.** The kernel of an implementation is expanded and
  verified like any kernel, the erasure check included. It is not yet a case: it is not
  compared with the reference, not tampered with and not held to the quantifier budget.
  Stage 2.

The model's own `launch`, `launch_grid` and `launch_cluster` say nothing of memory; a
generated launch does not go through them, and nothing here changes them.

## What it costs

- Trusted: the root above in `harness.py`, and the lock grows by `host.rs` and one line for
  each specification. No rule of the model, no syntax, no change to an expansion.
- Time, on the machine it was built on: about 4 s for `OP1` and for `OP2`, 13 s for `OP3`,
  16 s for `OP4`; the step `gate`, 17 items several at a time, in about 15 s. A run
  verifies every specification and its client, three today. If that grows to matter, a run
  can verify the named specification and those it uses.
- For the author of an implementation: `Impl`, the `impl` line, and the uses of
  `crate::spec::NAME` and `crate::host`.

## Stage 1: the mechanism (built)

What was proposed: `gpu/lib/host.rs`; the three specifications in `gpu/spec/` and their
implementations and items in `gpu/ops/`; the root of the gate; `gpu/x gate NAME FILE`, which
prints the verdict and the hash of the specification; a step `gate` in the fast tier; and
lint: every file of `gpu/spec/` and `host.rs` has its line in the lock, and every
specification has an item that passes and an item that it rejects.

### What is built

- **The root** is made by `make_root(file, dir, spec)` of `harness.py`, and
  `harness.py --gate NAME FILE.rs` runs Verus on it. Its text is the one under "The gate".
  The name of a specification is the name of a file of `gpu/spec` that is a Rust module
  name; nothing else reaches the root.
- **`gpu/x gate NAME FILE.rs [verus flags]`** prints what Verus says and one of three
  lines: `PASSES`, with the path and the hash of the specification, "as accepted in
  gpu/trusted.lock"; `DOES NOT PASS`; or `NO VERDICT`, when Verus verifies the crate and a
  pinned file is not what the lock says. The exit status is 0 for the first only.
- **Items.** `gpu/ops/items.txt` has lines `ID verifies|rejected FILE NAME`, and
  `check.py --spec NAME` judges one as it judges a case, by the `//~ ERROR` markers. The
  step `gate` runs them; `gpu/x check OP1` and `gpu/x explain OPN8` work as for a case;
  `gpu/x changed` calls for the step when `gpu/spec`, `gpu/ops`, `gpu/lib`, the checker or
  the kernel syntax changed.
- **Lint.** `trusted`: `gpu/lib/host.rs` and every file of `gpu/spec` has a line in the
  lock and is what the line says. Its message for these files says that an implementation
  is changed until it meets its specification, never the other way round.
  `gpu/x trusted --accept NOTE FILE` adds the line of such a file. `specs`: an
  implementation names a specification that exists; a specification has its `client` and
  an implementation that is rejected against it. `items` and `expectations` cover
  `gpu/ops` as they cover the suites.

### Where it differs from what was proposed

1. **A specification that nothing meets yet is reported, not refused.** The proposal had
   lint require an implementation that passes. A specification is written before its
   implementation, and a specification that waits for one is the state the gate is for:
   lint prints `OPEN: no implementation ... meets the specification NAME yet` and does not
   fail. An implementation that is rejected is required, as proposed.
2. **Three verdicts, not two.** `NO VERDICT` is new. A run that verifies against a
   specification other than the accepted one does not print `PASSES`.
3. **The items are `OP1` to `OP4` and `OPN1` to `OPN13`.** The proposal called them G1
   and so on, and the model has items of those names.
4. **An error outside the implementation's files is blamed at the line that declares
   `Impl`**: the gate's own line, when the trait is not implemented, and the expansion of
   `panic!`. `check.py` does this for an item with a specification, and for no other.
5. **The runner of the prototype is gone**, with `gpu/proto/gate`: the tools do its work.

## Stage 2: an implementation is a case (not built)

The reference, the tamper experiments and the quantifier budget read the kernels of
`gpu/ops/` through the root of the gate. (The erasure check runs on every kernel that is
expanded, those of `gpu/ops` included; its sweep of changed expansions reads the cases of
`gpu/tests/kernels`.)

## The decisions

All three were answered as recommended (2026-12-14).

1. **Where the root of the gate is made.** In `gpu/tools/harness.py`, the trusted file that
   makes the root of a kernel file: one place decides what a crate under check contains
   and with which flags. The other choice was a tool of its own beside it, pinned as well.
2. **Where specifications are pinned.** In `gpu/trusted.lock`, with a note that says what
   kind of file a line is: one rule, "this file is the maintainer's to change", and one
   command to accept a change. The other choice was a lock of their own, because they are
   verified and not trusted.
3. **The names.** `gpu/spec/`, `gpu/ops/`, `gpu/lib/host.rs`; `client` for the function of a
   specification and `Impl` for the type of an implementation; `only_changed(before, after,
   bufs)`.

## Not in this RFC

- The specification of the attention kernel this port aims at first, or of a head of
  attention. `tile_scores` is one piece of it.
- Laws about floats that would let a specification allow more than one order.
- An implementation with state (weights uploaded once, then many calls). The trait can
  carry it, with `&self` and a predicate over the device; no item tries it.
- A generated launch that states what it leaves alone with `only_changed`. The expansion
  would then depend on `host.rs`.
- The cases of `gpu/tests/kernels` and `gpu/examples`: they check the rules of the model
  and stay as they are.

# RFC 0009: asynchronous copies (`cp.async`)

Status: proposed, second revision. Nothing of it is in the model (`gpu/lib/gpu.rs`). The
proposal is a copy of the model with the rule added, `gpu/proto/async_copies/gpu_async.rs`
(232 lines added, none changed or removed), and 26 kernels checked against that copy
(`gpu/proto/async_copies/run.sh`). The first revision recorded a copy as a store at its
issue. The maintainer chose the reading closer to the specification, in which the write
appears at the wait, and this revision is that rule. What was decided and what is left to
decide is at the end.

## The question

Attention kernels fill shared memory with `cp.async`. The instruction starts a copy from
global memory to shared memory and returns before the copy is done. The thread closes a
group of copies with `cp.async.commit_group` and waits with `cp.async.wait_group N`, which
returns when all its groups but the N most recent are complete. A loop over tiles issues
the copies of the next tile, waits for the current tile with N = 1, and computes on it
while the next one is still arriving.

A load or a store of the model happens where it is written. A copy happens at some time
between its issue and its wait. What may a kernel do in between, and what does Verus know
about memory afterwards?

## What the specification says

The CUDA Programming Guide (Asynchronous Execution Features): "An asynchronous operation
is an operation initiated by a CUDA thread, but executed asynchronously as if by another
thread, which we will refer to as an async thread." For this instruction: "Preceding
generic proxy (normal) loads and stores to the same address are guaranteed to be ordered
before the asynchronous operation. However, subsequent normal loads and stores to the same
address are not guaranteed to maintain their ordering, potentially incurring a race
condition until the async thread completes." And (Asynchronous Data Copies): "each thread
only waits for its own LDGSTS copies. Thus, if you use LDGSTS to prefetch some data that
will be shared with other threads, a `__syncthreads()` is necessary after synchronizing
with the LDGSTS completion mechanism."

The PTX ISA (Asynchronous copy): "Once an asynchronous copy operation is initiated,
modifying the source memory location or tensor descriptor or reading from the destination
memory location before the asynchronous operation completes, exhibits undefined behavior."
And (`cp.async.wait_group`): "Writes performed by cp.async operations are made visible to
the executing thread only after" the wait that covers their group.

So a copy has three steps. The issue puts it in flight, as the work of another thread. The
wait makes its write visible to the thread that issued it. A block barrier after the wait
makes it visible to the other threads of the block.

## An example

```c
__global__ void rotate(const unsigned *x, unsigned *out) {     // one block
  __shared__ unsigned s[64];
  cp_async(&s[threadIdx.x], &x[threadIdx.x]);     // cp.async.cg.shared.global
  cp_async_commit();                              // cp.async.commit_group
  cp_async_wait<0>();                             // cp.async.wait_group 0
  __syncthreads();
  out[threadIdx.x] = s[(threadIdx.x + 1) % blockDim.x];
}
```

Against the proposal (`ap1_staged_copy.rs`, the whole file verifies, with a host that
uploads `x`, launches, and proves `out[0] == x[1]`):

```rust
open spec fn async_copies(&self) -> bool { true }

open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
    ||| bp == 0 && buf == self.s.id() && i == tid                    // the copy's destination
    ||| bp == 1 && wp == 0 && buf == self.out.id() && i == tid
}
open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
    ||| bp == 0 && buf == self.x.id() && i == tid                    // the copy's source
    ||| bp == 1 && wp == 0 && buf == self.s.id() && i == (tid + 1) % l.bdim
}

fn body(&self, th: &mut Thread<Self>) {
    let tid = th.thread_idx();
    let v = self.s.cp_async(tid, &self.x, tid, th);     // v: Ghost<u32>, what is copied
    assert(v@ == self.x0(th@.launch, tid as int));      // x[tid] as the launch found it
    th.cp_async_commit();
    th.cp_async_wait(0);
    th.sync_threads();
    ...                                                 // the second phase, as for a store
}
```

The author writes three things that `s[tid] = x[tid]` would not need: the kernel says that
it issues copies; the footprints name the copy's two cells without a warp phase; and the
commit and the wait are there. The wait is in the first phase, so the promise for that
phase (`next`: `s[i]` holds `x[i]`), the barrier and the second phase are those of the
kernel with a plain store.

Three mistakes, and what Verus answers:

- The thread loads `s[tid]` between the copy and the wait (`an1`). At the load:
  `async-in-flight: access to a cell of a copy of this thread that is in flight`.
- The barrier comes before the wait (`an4a`). At the barrier: `async-footprint: a copy is
  in flight in a block phase whose footprints do not declare it`. If the author then
  declares `s[tid]` as written in the second phase too (`an4b`), the barrier is accepted
  and the footprints are no longer race free: `race-free`, as for a store in that phase.
- The neighbour's cell is loaded after the wait with no barrier (`an3`): `race-free`. The
  wait is for the thread's own copies.

## The rule

**In the reference execution a copy loads its source at the issue and stores to its
destination at the wait.** `cp_async` returns, as a ghost value, what the copy carries,
with the facts that a load of the source has at that point; nothing is recorded as stored.
`cp_async_wait` records, for every copy it ends, the thread's store of that value to the
destination. From there everything the model says about stores applies: the promise of the
phase, the step to the next phase, what the host learns.

On the device the copy runs at some time between the two. The reference speaks for the
device if nothing can tell the difference, and three obligations see to that. A copy is
*in flight* from its issue until a wait of its thread that covers its group.

1. **The thread that issued it** does not load from the destination and does not store to
   the destination or the source while the copy is in flight, and does not issue a second
   copy to that destination (`async-in-flight`).
2. **Every other thread**: the footprints declare the copy, the destination as written and
   the source as read, in every warp phase of the block phase of the issue (checked at the
   issue) and of every later block phase in which it is still in flight (checked at each
   block barrier). Nothing new is then asked of other threads: the existing condition on
   footprints (`race_free`, and `grid_free` between blocks) keeps them away from the
   destination, and keeps their stores away from the source, for as long as the copy can
   be running (`async-footprint`).
3. **The end**: a thread has no copy in flight when its body ends (`async-awaited`).

So a wait makes a copy visible to the thread that issued it, and a block barrier after the
wait makes it visible to the other threads of the block, as it does for a store.

A copy that is in flight across a barrier is a store of the block phase of its wait. The
phase of its issue ends with the destination as the thread found it, so the kernel promises
nothing of the destination there (`AP2`); a kernel that promises the copied value one
barrier early is rejected at that barrier (`AN16`).

Groups are counted as in PTX. A copy starts in the open group. `cp_async_commit` closes
the group: its copies are of group 0, and every older group is one older. `cp_async_wait(n)`
ends the flight of every copy of a group numbered `n` or more. A commit with no copy since
the last one makes an empty group, which counts. A copy of the open group is not waited
for by any wait.

A kernel is held to the rule if it declares `Protocol::async_copies`. A kernel that does
not (the default) cannot issue a copy, and its obligations are the ones it has today.

## What is added to the model

- `Protocol::async_copies`, `false` unless the kernel says otherwise.
- Ghost state of a thread, `Thread::flights`: the copies in flight, by destination cell,
  each with its source cell, the value it carries and its group. Empty at the entry of
  `Kernel::body`; required empty at its exit.
- `Buf::cp_async`, `Thread::cp_async_commit`, `Thread::cp_async_wait`. The wait is the one
  operation besides `Buf::write` that adds to the thread's stores.
- One more precondition on `Buf::read`, `Buf::write` and `Thread::sync_threads`
  (obligations 1 and 2), each guarded by `async_copies`.
- Every other operation on a thread says that it leaves `flights` unchanged.

All of it is trusted: the bookkeeping of flights joins the bookkeeping of stores in
`gpu/ASSUMPTIONS.md`, and so do the two facts taken from PTX's text (a wait makes the
copies of the groups it covers visible to the waiting thread; an empty group counts).

## Why the rule holds

The claim is the one the model makes for stores: in every execution of an accepted kernel
on the device, each load returns what it returns in the reference execution, and memory at
the end is the same.

This is proved in Lean, in the WarpDRF core development (not part of this repository:
branch `lean` of `github.com/ArberSephirotheca/warpDRF-core`, where `lean/Statements.lean`
restates the theorems in full), in two theorems. There a copy in flight is an agent of its own: it
reads the source and writes the destination at any time, ordered after its issue and before
the wait that covers its group, and the wait hands the write to the waiting thread.

`async_agreement`, with `grid_async_agreement` for a launch on warps, blocks and clusters:
if the reference execution, with one such agent per copy, has no two conflicting accesses
that are unordered, then every completed execution in which plain stores become visible
late and copies run at any time makes the same observations as the reference. The
reference of the Lean development runs each copy as soon as it is issued; the reference of
this rule, with the load at the issue and the store at the wait, is another of the
executions the theorem speaks of (`async_immediate_agreement`), so it makes the same
observations.

`async_phase_drf`: a trace has no two conflicting accesses unordered if every barrier and
warp primitive in it has its whole group, the accesses of threads are inside footprints
that meet `race_free` and `grid_free`, and every copy follows the three obligations. The
proof takes two conflicting accesses of which one is a copy's.

- *The copy and another thread's access.* The other access is to a cell the copy's thread
  declares for every block phase from the issue to the wait, so by `race_free` it is in an
  earlier block phase than the issue or a later one than the wait. A block barrier, which
  both threads execute, then orders it before the issue or after the wait.
- *The copy and its own thread's access.* Before the issue and after the wait the thread's
  program order does it. In between, obligation 1 leaves only loads of the source.
- *Two copies.* Of one thread: to one destination, obligation 1; a destination that is
  another copy's source does not arise between global sources and shared destinations. Of
  two threads: both declare the cell for their whole flights, so by `race_free` the
  flights share no block phase, and a barrier orders one's wait before the other's issue.
- *Another block.* The source is global and in the read footprint; `grid_free` excludes a
  store to it from another block altogether.

What is not mechanised: that a kernel this model accepts has a reference trace of that
form. The obligations here are contracts on ghost state, checked by Verus; the hypotheses
of the theorem are predicates on a trace, in Lean; that the first give the second is read
off the two texts, for copies as for stores.

## What the rule does not do

- **A warp barrier does not end a copy.** The copy is declared in every warp phase of a
  block phase, so the other lanes of the warp are kept away until the next block barrier.
  The Lean model would let a warp barrier after the wait do; kernels of the kind this is
  for synchronise with block barriers.
- **Global to shared, one cell per call.** That is the instruction (`async-kind`). A copy
  of 16 bytes is four calls in one group.
- **No zero fill.** `cp.async` with a source size smaller than the copy size, or with the
  predicate that ignores the source, writes zeros. Not modelled; a later RFC.
- **No cluster barriers** (`async-cluster`), as for the rule for values.
- **No completion through `mbarrier`**, and none of the bulk copies (`cp.async.bulk`).
- **The kernel syntax** does not have it. There the expansion infers the footprints; for a
  copy it has to compute the block phases between the issue and the wait that covers its
  group. That is the larger piece of work, for an RFC of its own once the rule is decided.

## Existing kernels

Against the copy of the model, without an edit: the 101 items of `gpu/tests/kernels` and
the host example come out as against the model; of the 181 items of `gpu/tests/model`,
179 do. The two that do not (`A14`, `V7n`) are probes made of functions that load, store
or execute a block barrier for a kernel they do not know (`fn p<K: Protocol>(..)`). Such a
function now has to say that the kernel issues no copies, or that the cell is not one of a
copy in flight. The proposal carries both files with that hypothesis added; they then come
out as before.

## The kernels of the proposal

`gpu/proto/async_copies/items.txt`; each rejected kernel is blamed at one marked line.

Accepted:

- `AP1` the example above, with its value to the host.
- `AP2` two groups; the second is in flight across a barrier and is waited for with
  `wait(0)` one phase later, the first with `wait(1)`; the second copy is a store of the
  later phase; values to the host.
- `AP3` the thread loads its own copy after the wait, no barrier.
- `AP4` a copy issued after the thread's own store to the source carries the stored value.
- `AP5` a loop over tiles that fetches one tile ahead into two alternating halves of a
  shared array, with `wait(1)` and two barriers per iteration; the loop invariant says
  which copy is in flight. Safety only.

Rejected, by obligation:

- `async-in-flight`: `AN1` load of the destination before the wait; `AN2` stores to the
  destination and to the source before the wait; `AN6` a wait before the commit; `AN7` two
  copies to one cell; `AN8` `wait(1)` taken for `wait(0)`.
- `async-footprint`: `AN4a` barrier before the wait; `AN9` the tile fetched ahead used one
  barrier early; `AN11` a copy declared in one warp phase only, and a source not declared;
  `AN15` the loop of `AP5` with `wait(2)`.
- `race-free`: `AN3` the neighbour's cell with no barrier; `AN4b` `AN4a` with the copy
  declared; `AN4c` another thread stores to the source of a copy in flight.
- `grid-race-free`: `AN14` another block stores to the source.
- `async-awaited`: `AN5` no wait. `async-declared`: `AN10` a kernel that does not say that
  it issues copies. `async-kind`: `AN12`. Wrong values claimed: `AN13`.
- `values`: `AN16` the kernel of `AP2` with the second copy's value promised for the phase
  of its issue.
- `AV1`: after each new operation `false` is not provable; a commit alone, a barrier, or a
  wait that does not cover the group leaves the copy in flight; before its wait a copy is
  not among the thread's stores; the value of a copy is not known without a fact about its
  source.

## Decided, and left to decide

Decided by the maintainer on the first revision:

1. Of the two ways to record a copy, the one closer to the specification: the write
   appears at the wait. This revision implements it.
2. The flag `async_copies` stays. With it no existing kernel changes, and a function
   written for an unknown kernel needs one hypothesis.
3. The limits of the first version listed above are accepted, in particular that a warp
   barrier does not end a copy and that zero fill waits.
4. The kernel syntax for copies is the next RFC.

Left to decide:

- This revision as the rule that enters the model. One choice in it was not put before: the
  value a copy carries is fixed at the issue (the ghost value `cp_async` returns), and the
  wait records the store of that value. The alternative fixes the value at the wait too;
  the author would then learn it only there, as a statement about every copy the wait
  ends. The two agree on every accepted kernel, because nobody may store to the source
  while the copy is in flight.

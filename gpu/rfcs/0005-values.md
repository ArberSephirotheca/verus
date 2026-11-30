# RFC 0005: the values in memory

Status: proposal, with a prototype (`gpu/proto/values/`). Nothing of it is in the model
(`gpu/lib/gpu.rs`) or in the kernel syntax. It is for the maintainer's review: it adds to the
trusted model.

Decided by the maintainer on 2026-11-30, and the frame of this proposal:

- the goal is functional correctness as well as safety;
- the first target is flash attention, in the structure of the real kernel;
- "the result is correct" has two layers (*What "correct" means*, below);
- what the kernel leaves in memory at a barrier may be declared by the kernel author.

## What is missing

The model specifies safety. About a value it knows one thing: a cell that nobody may write
during an interval has one value there (`run.stable`, `block_stable`, `grid().stable`). It
does not say which. So

- a kernel cannot require anything of the contents of a buffer. A precondition about a
  loaded value can be written, and no host can discharge it: the launch rule asks it of every
  run (`gpu/tests/model/regress/completeness/a10_incomplete_memory_precondition.rs`);
- a thread that loads what another thread stored before a barrier knows nothing about it;
- the host learns nothing from a launch.

## The rule

For one block, let M(p) be the memory at the instant the block enters block phase p: all its
threads have executed p block barriers and none has executed more. M(0) is the memory at the
start of the launch. Under Condition 1 and complete participation:

- **Loads.** A thread in phase p that loads a cell gets its own last store of that phase to
  the cell if there is one, and M(p) of the cell otherwise.
- **Phases.** If exactly one thread of the block may write a cell in phase p, M(p + 1) holds
  there what that thread left: its last store, or M(p) if it did not store. If no thread may
  write the cell, M(p + 1) and M(p) agree on it.

Both follow from Condition 1 alone. A thread may load a cell in phase p only if no other
thread may write it concurrently, so what it sees is the memory at the start of the phase
plus its own stores; and two threads never write one cell concurrently. This is the
reference execution of the WarpDRF theorem read at the level of values: inside a phase the
threads do not see one another, and the phases follow one another as a function M(p + 1) =
step(M(p)).

It makes one mechanism of what could have been two. A thread proves, with the kernel body,
only that its own stores are what the kernel promised. Everything global (a sum, the function
the kernel computes) is a statement about the sequence M(0), M(1), ..., proved once, without
threads: this is "proving the postcondition on the sequential reference execution". It is the
shape of GPUVerify's barrier invariants and of the barrier contracts of VerCors.

## What a kernel declares, and who proves what

`Protocol::next(l, cp, bp, buf, i, v)`: `v` is a value cell (buf, i) may hold when the block
leaves block phase `bp`. It is pointwise, and may speak about the memory at the start of the
phase (`l.run.at(buf', i', cp, bp)`). The default promises nothing. It is to memory what
`operand_inv` is to the warp collectives.

| Who | Where | What |
|---|---|---|
| every thread | at `sync_threads` and at the end of the body | for every cell of its own write footprint of the phase: the value it leaves there is a promised one (`Thread::keeps_promise`) |
| a thread, after a barrier | `Thread::left_phase` | may rely on `step` for every phase it has left: the promise for a cell with a sole writer, no change for a cell nobody may write |
| the kernel author | lemmas, no threads | what the steps add up to |
| the host | `launch_v` | the `step` of every phase of the run that took place, the memory it started from and the memory it ended with |

The reduction of the prototype shows the division. The promise of a round is "s[i] becomes
s[i] + s[i + stride]" in terms of the memory at the start of the round; a thread proves it for
its own cell from the two values it loads and knows nothing about earlier rounds. That the
rounds compute the sum of x, in the order the tree adds it, is `sum8_post`, 40 lines without
a thread in them.

## The host

- `Device::mem(buf, i)`: what a global buffer holds between launches; `upload`, `download`.
- `launch_v` asks for the kernel's precondition only of runs that start from the device's
  contents (`starts_from`). A precondition about contents can then be discharged from what
  the host uploaded (`p3_index_from_contents.rs`: distinct, in-bounds indices), and fails
  when the contents do not have the property (`n11`).
- `launch_v` returns the run as a ghost value, and its postcondition is about that run.

## The additions to the trusted model, and why each is as it is

`diff gpu/lib/gpu.rs gpu/proto/values/gpu_values.rs` is the whole of it: 255 lines added, of
which 80 are comments, and one signature changed (`Buf::write`).

1. **`Run::at(buf, i, cp, bp)`**, the memory M. A name, like `stable`.
2. **`Thread::stores()`**: what the thread has stored since the block entered its block
   phase. `Buf::write` records the store, so it takes `&mut Thread` now; `sync_threads`
   empties the record; every other operation leaves it alone. Empty at the entry of the body.
3. **`Buf::read`** gains the rule for loads. The side condition `State::undisturbed` asks
   that no OTHER lane of the thread's warp may store to the cell in ANOTHER warp phase of
   the block phase: that is the one store Condition 1 does not exclude, because a warp
   barrier may order it before the load (`n10`).
4. **`Protocol::next`** and the obligation `keeps_promise` at `sync_threads` and at the end
   of `Kernel::body`. A cell that the footprint lets the thread write and that it did not
   store to counts with the value it had (`n2`): the footprint is a may-write, and the
   promise is about what is in the cell.
5. **`step`, `sole_writer`, `no_writer`**: the rule for phases. It is silent about a cell
   that two lanes of one warp may write in different warp phases of one block phase (`n5`).
6. **`Thread::left_phase`**: `step` for a phase the thread has left.
7. **`Protocol::last_phase`** and its check at the end of the body: the block phase every
   thread ends in. The host is told about every phase up to it.
8. **`Device::mem`, `upload`, `download`, `starts_from`, `launch_v`**.

Three points decide whether this is sound, and each has a kernel that must not verify:

- **Facts are released only about the launch that really runs.** `left_phase` speaks about
  `th@.launch`, `launch_v` about the run it returns. There is no lemma "for every `Launch`
  value `l`": proof code can build `Launch` values (the same run with another block size),
  and for those the steps are false, and two of them can contradict each other (`n6`).
- **Only about phases that took place.** A thread can ask about a phase it has left, not
  about the one it is in (`n4`). The host is told about the phases up to the declared last
  one, and every thread proves that it ends there (`n9`): a footprint may mention a phase
  the kernel never reaches, and a promise for it was proved by nobody.
- **A thread answers for the value it leaves, not for a value it stored once**: its last
  store, or the old value (`n1`, `n2`, `n3`).

`n7` and `n12` are the kernels that verify, with `assert(false)` added where every new fact is
in scope, in the body and in the host: nothing false follows.

## The prototype

`gpu/proto/values/run.sh` checks hand-written kernels against the copy of the model, with the
complete checker (the same locks as for every kernel file).

| Item | Shows |
|---|---|
| `p1_staged.rs` | a thread loads what another stored before the barrier; the host knows `out` in terms of the `x` it uploaded |
| `p2_reduction.rs` | a tree reduction in a barrier loop; the host downloads the sum (36 for 1..8) |
| `p3_index_from_contents.rs` | a store at an index loaded from memory; the kernel requires distinct, in-bounds indices, the host establishes it |
| `n1` to `n12` | the twelve rejections named above and in their headers |

The kernels written by hand against the model (`gpu/tests/model`) were also run against the
copy: see *State* at the end.

## Not in this proposal

- **Warp barriers.** A value that a warp stores and loads on the two sides of `sync_warp`
  inside one block phase. The same construction one level down: a memory per warp and warp
  phase for the cells the warp owns in the block phase. The flash-attention kernels have no
  `__syncwarp`.
- **Several blocks.** `launch_v` is for one block. With several, every global cell is read
  by all or written by one block (Condition 1 between blocks), every block has its own
  sequence of memories, and the run of the launch relates their first and last ones.
- **Cluster barriers.** The facts are stated for kernels without them.
- **Cells of other types.** Cells are `u32`. Flash attention needs `f32` accumulators and
  `bf16` or `f16` inputs.
- **Tensor cores.** `mma_bf16` has no specified result. For this proposal's purpose it gets
  one as an uninterpreted function of the three fragments, plus the layout of a fragment
  (which lane holds which elements), which is a table from the PTX specification.
- **The kernel syntax.** `ensures` on a kernel, a declaration at a barrier of what memory
  holds there, and their expansion into `next`, `last_phase` and the lemmas. A store whose
  value the inference already knows as an expression needs no declaration.

## What "correct" means

Decided: two layers.

1. The kernel's output is the output of a specification program: the same operations in the
   same order, over abstract scalar operations. No property of floating-point arithmetic is
   used; a tensor-core product is one more abstract operation. `tree8` in `p2_reduction.rs`
   is such a program for the sum.
2. A lemma of ordinary mathematics: over the real numbers that specification program is
   softmax(Q Kᵀ / √d) V. No claim is made about rounding.

## The first kernel

The structure of the real kernel, as read from `compute_attn_1rowblock` of flash-attn (the
other candidate is FlashInfer's batch prefill kernel over a paged key-value cache, which adds
indices loaded from a page table; which of the two the first kernel follows is open):

- one block per tile of query rows of one sequence and head;
- tiles of Q, K and V in shared arrays; a loop over the K/V tiles with two block barriers
  per iteration; one more barrier before the output tile leaves through a shared array;
- the number of iterations from the sequence lengths, which the host provides;
- Q Kᵀ and P V on the tensor cores;
- per row a maximum reduced inside the thread and then over four lanes with xor shuffles
  (offsets 2 and 1); the row sum the same way, once, at the end; rescaling by `exp2`.

What the framework has of this: barrier loops with a loaded trip count, shared arrays,
shuffles under uniform control. What it needs beyond this proposal: the points of the
previous section. What a first version may replace without changing the structure, each to
be said in the kernel's header: `cp.async` by ordinary loads and stores, the swizzled layout
of the shared tiles by a plain one, the three-dimensional grid by a one-dimensional one.

## The host's streams

What the host interface of an inference engine has to cover, beyond one synchronous launch
after another:

- **One stream, asynchronous launches, explicit synchronisation where the host needs a
  result.** This is what the launch rules already describe: a launch is one step on the
  memory of the device, and the host sees that memory only through operations queued on the
  same stream.
- **Recorded graphs** (a decode step recorded once and replayed). A replay runs the recorded
  launches with the recorded arguments on other contents, so a precondition about contents
  has to hold at every replay, not at the recording.
- **A page-locked host buffer in an asynchronous copy** is host memory that the device still
  reads: the host may not write it before the stream is synchronised.
- **Several streams**, if they come: every writable buffer belongs to one stream at a time,
  read-only buffers are shared, and a buffer changes its stream at a synchronisation point.

None of it changes a kernel's contract. They are rules of the host interface, for when the
host loop is written.

## Order of work

1. This proposal, reviewed and corrected.
2. The host's view of memory and contents in a kernel's precondition, in the model and in the
   syntax.
3. The rule for values in the model; `ensures` and declarations at barriers in the syntax;
   cells of type `f32`.
4. The flash-attention kernel, in the structure above.

## State

2026-11-30: three items verify and twelve are rejected where intended (`run.sh`).

The 128 kernels written by hand against the model, checked against the copy instead: 117
come out as before. The other 11 need an edit, of three kinds, which is what the proposal
costs existing code:

- 5 have a loop with stores and no invariant about the thread's state in it (the stores now
  change the handle, so the loop needs the line `th@ == ..` that loops with barriers
  already have; the expansion of the kernel syntax will have to write it);
- 5 are attacks whose code calls `write` with a handle that is not `&mut` (they are still
  rejected, for the new type error instead of the intended one);
- 1 is a probe that calls `sync_threads` on an arbitrary kernel without the new precondition.

# RFC 0005: the values in memory

Status: accepted by the maintainer on 2026-11-30, amended in two places after a review
(*Amendments after review*, below), and in the model (`gpu/lib/gpu.rs`) since that day. Not
in the kernel syntax yet. Its kernels are `gpu/tests/model/phase_memory/`.

Decided by the maintainer on 2026-11-30:

- the goal is functional correctness as well as safety;
- the first target is flash attention, in the structure of the real kernel, and the real
  kernel is FlashInfer's batch prefill kernel over a paged key-value cache;
- "the result is correct" has two layers (*What "correct" means*, below);
- what the kernel leaves in memory at a barrier may be declared by the kernel author;
- the additions to the trusted model of this document;
- a first version of the kernel may make the three replacements of *The first kernel*.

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

- **Loads.** A thread in phase p that loads a cell which no other thread may store to in
  phase p gets its own last store of that phase to the cell if there is one, and M(p) of the
  cell otherwise.
- **Phases.** If exactly one thread of the block may write a cell in phase p, M(p + 1) holds
  there what that thread left: its last store, or M(p) if it did not store. If no thread may
  write the cell, M(p + 1) and M(p) agree on it.

Both rest on Condition 1, and on reading it exactly. Two accesses of one block phase are
concurrent unless they are by two lanes of one warp in different warp phases. A thread that
may access a cell therefore shares it with no store of another warp, and with no store of
another lane of its warp in the same warp phase; a store of another lane of its warp behind
a warp barrier is not excluded, and is the one case in which "no other thread may store to
the cell" has to be asked for (`State::undisturbed`). With it, what the thread sees is the
memory at the start of the phase plus its own stores. This is the reference execution of the
WarpDRF theorem read at the level of values: inside a phase the threads do not see one
another, and the phases follow one another as a function M(p + 1) = step(M(p)).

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

The reduction (`p2_reduction.rs`) shows the division. The promise of a round is "s[i] becomes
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

The commit that put it into `gpu/lib/gpu.rs` shows the whole of it: 259 lines added, of
which 84 are comments, and one signature changed (`Buf::write`).

1. **`Run::at(buf, i, cp, bp)`**, the memory M. A name, like `stable`.
2. **`Thread::stores()`**: what the thread has stored since the block entered its block
   phase. `Buf::write` records the store, so it takes `&mut Thread` now; `sync_threads`
   empties the record; every other operation leaves it alone. Empty at the entry of the body.
3. **`Buf::read`** gains the rule for loads: a cell that is `undisturbed` holds what the
   thread `leaves` there (its last store, or M(p)). `State::undisturbed` asks that no OTHER
   lane of the thread's warp may store to the cell in ANOTHER warp phase of the block phase:
   that is the one store Condition 1 does not exclude, because a warp barrier may order it
   before the load. The guard is needed whether the thread has stored to the cell (`n13`) or
   not (`n10`). That it is all that has to be asked is proved (`j1`).
4. **`Protocol::next`** and the obligation `keeps_promise` at `sync_threads` and at the end
   of `Kernel::body`. A cell that the footprint lets the thread write and that it did not
   store to counts with the value it had (`n2`): the footprint is a may-write, and the
   promise is about what is in the cell.
5. **`step`, `sole_writer`, `no_writer`**: the rule for phases. It is silent about a cell
   that two lanes of one warp may write in different warp phases of one block phase (`n5`).
6. **`Thread::left_phase`**: `step` for a phase the thread has left. An operation of the
   handle (executable, no code), like the barriers and the loads.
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

Three more follow from how the launch rule is written, and have their kernels too:

- **The precondition is asked of every run that starts from the device's contents**, not of
  one run. A contract may name any memory of the run, also a later one (`l.run.at` is defined
  for every phase), and a host cannot choose a run that suits it: a precondition about what
  the kernel will leave cannot be established (`n17`). For the same reason a promise that
  names a later memory is harmless: the thread has to prove it for every run.
- **The facts of a run are about the kernel instance that ran** (`n15`).
- **What a run left is a fact about that run**, not about the device later (`n16`).

`n7` and `n12` are the kernels that verify, with `assert(false)` added where every new fact is
in scope, in the body and in the host: nothing false follows.

## Amendments after review

The proposal as first written was reviewed. Two things changed, both in the trusted part.

1. **The load rule was unsound for a thread's own store.** It gave "the thread's own last
   store" back without a guard, and asked for `undisturbed` only where the thread had not
   stored. Another lane of the warp can overwrite the store behind a warp barrier:

   ```c
   if (tid == 0) s[0] = 1;
   __syncwarp();
   if (tid == 1) s[0] = 2;
   __syncwarp();
   if (tid == 0) out[0] = s[0];      // loads 2
   ```

   This is race free, the rule as first written proved `s[0] == 1` at the load, and since `out[0]` has
   one writer the host would have been told that it holds 1. The guard is now on both cases
   (`n13`). The sentence that hid the mistake was "a thread may load a cell only if no other
   thread may write it concurrently, so it sees the memory at the start of the phase plus
   its own stores": not concurrent is not the same as not in this phase.
2. **`left_phase` was a lemma and is now an operation of the handle.** A lemma takes its
   receiver as a ghost value, and a ghost value of the handle's type is not evidence that a
   thread is in that state: proof code can name values of the type that no launch created
   (`choose`), and the state the handle will have later. No kernel was found that gets a
   false fact that way, because nothing in the model lets a proof show that such a value has
   a given state; that is a weaker reason than the one the other operations have, which need
   the handle itself. Proof code can no longer call it at all (`n14`).

## Why the rules hold

The model: as far as memory goes, one block phase of the reference execution is a sequence
of stores in the order in which they take effect, each inside the footprint of its thread,
and a load returns the memory at its place in the sequence. Nothing is assumed about the
order. On this model the two rules are proved
(`gpu/tests/model/phase_memory/j2_phase_composition.rs`, checked by Verus, no kernel in it):

- `load_rule`: a cell that no other thread may store to holds, at a load, the thread's own
  last store before the load, or the value at the entry of the phase; `guard_needed`: without
  the hypothesis that is false, also for a thread that has stored to the cell;
- `phase_composition`: if every thread leaves a promised value in every cell of its write
  footprint (its last store, or the old value where it did not store), then at the end of
  the phase a cell with one possible writer holds a promised value, and a cell with no
  possible writer is unchanged. A cell with several possible writers gets no conclusion.

`j1_guard_is_condition_1.rs` connects the hypothesis to the model's own definitions: for a
thread that may access a cell, `undisturbed` and the kernel's proof of Condition 1
(`race_free`) give that no other thread of the block may store to the cell in the whole
block phase.

The phases are put together by induction on the phase number. A thread proves its promise
for phase p from the loads of phase p and from `step` of earlier phases, which it can get
only after the barrier that ended them; so when the block leaves phase p, every fact a
proof could use was true, and the promises of phase p are.

What is not proved and stays an assumption of the model:

- **That the machine behaves like the reference execution.** The WarpDRF theorem is
  mechanised for a kernel of one warp whose reference execution terminates. The model applies
  its conclusion to a block of several warps with block barriers, here as in the rules for
  safety; for the values this is the statement that the memory of a block phase is a
  sequence of stores as above, and that the block enters phase p + 1 when every thread has
  executed p + 1 block barriers. (The phase is a count. That fits the machine: `bar.sync 0`
  is one barrier of the block whatever the place in the code, and the schedule makes every
  thread execute the same number of them.)
- **That a cell always holds a value**, also one that was never stored to (an uninitialised
  `__shared__` array): `M(0)` gives it one, and a thread that keeps a promise "with the value
  the cell had" relies on it. True of the machine's memory; a compiler that treats such a
  load as undefined would break it, so it is a requirement on the backend.
- **Partial correctness.** The facts are about a launch that has finished. `launch_v`
  returns when the kernel has; with asynchronous launches the facts about the final memory
  belong to the synchronisation, not to the launch.
- **The bookkeeping of `Thread::stores`** in the trusted operations (a store records, a block
  barrier empties, nothing else changes it) is the thread's part of the sequence of stores.

## The kernels that check it

`gpu/tests/model/phase_memory/`, items MP1 to MJ2 of the model suite
(`gpu/tests/model/run.sh`): kernels written by hand against the model, checked with the
complete checker like every other item. The file names are used below.

| Item | Shows |
|---|---|
| `p1_staged.rs` | a thread loads what another stored before the barrier; the host knows `out` in terms of the `x` it uploaded |
| `p2_reduction.rs` | a tree reduction in a barrier loop; the host downloads the sum (36 for 1..8) |
| `p3_index_from_contents.rs` | a store at an index loaded from memory; the kernel requires distinct, in-bounds indices, the host establishes it |
| `p4_skip_and_overwrite.rs` | a store that is overwritten and a store that is skipped: the promise is about the value left; the host knows that a cell nobody stored to is as it left it |
| `p5_two_launches.rs` | two launches, the second on what the first left; the host knows the result in terms of what it uploaded |
| `n1` to `n17` | the seventeen rejections named above and in their headers |
| `j1`, `j2` | the two proofs of *Why the rules hold* |

The kernels written by hand against the model (`gpu/tests/model`) were also run against the
copy: see *State* at the end.

## Not in this proposal

- **Warp barriers.** A value that a warp stores and loads on the two sides of `sync_warp`
  inside one block phase. The same construction one level down: a memory per warp and warp
  phase for the cells the warp owns in the block phase. FlashInfer's kernel has no
  `__syncwarp`; where it passes words between the lanes of a warp through a shared array
  (*The first kernel*, point 1), a kernel that verifies needs a barrier.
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

Decided: the first kernel follows FlashInfer's batch prefill kernel over a paged key-value
cache (`BatchPrefillWithPagedKVCacheKernel` in `include/flashinfer/attention/prefill.cuh`).
Its structure, as read in the public repository at commit `83cb8dac`, for head dimension
128, 16-bit Q, K, V and output, and no RoPE (the other configurations are compile-time
branches of the same template):

- **Launch.** Grid (work items, 1, key-value heads); block (32, warps along Q, warps along
  KV), always 128 threads. A work item is a request, a tile of query rows and a chunk of the
  key-value rows, and comes from a plan that the host computes. Tiles of 128 or 64 query rows
  use 4 x 1 warps, tiles of 16 use 1 x 4.
- **What the kernel loads from the plan and uses as bounds and addresses:** the request,
  tile and chunk of the block; the chunk size; the offsets of the requests in Q and in the
  output; the page table. Row r of a request's key-value cache is at page
  `indices[(indptr[request] * page_size + chunk_start + r) / page_size]`; the kernel checks
  only that this index is below the end of the table. That two blocks store to different
  output cells holds if the plan is consistent, and the kernel checks nothing of it: it is a
  precondition about contents, of the kind of `p3_index_from_contents.rs`.
- **Shared arrays** for the tiles of Q, K and V, in a swizzled layout, filled by all threads
  with `cp.async` and read with `ldmatrix`. Rows past the bounds are not filled and are
  read; what is computed from them is masked or not stored.
- **The loop over the key-value tiles** has four block barriers per iteration (K visible; K
  no longer read; V visible; V no longer read) with the copies of the next tile between
  them, one barrier after the loop and one at the end. The number of iterations comes from
  the lengths and the chunk. No barrier is under a condition; there is one early return,
  taken by a whole block. No `__syncwarp`, no atomics.
- **Q Kᵀ and P V** with `mma.sync` m16n8k16 into `f32`; per row a maximum, reduced inside
  the thread and then over the four lanes that share the row with xor shuffles (2 and 1);
  the row sum by a tensor-core product with ones; rescaling by `exp2`.
- **Tiles of 16 only:** every warp along KV keeps its own maximum, sum and output for its
  share of the key-value rows, and they are merged once, after the loop, through a shared
  array and one block barrier.
- **Output.** 16-bit values go through the shared array (stored as words, loaded and stored
  to global memory 128 bits at a time), and a logarithm of the sum per row. With a chunked
  key-value cache the results go to temporary arrays and a second kernel merges them.

Three places of that kernel do not satisfy Condition 1 as this port checks it, so a kernel
that verifies has to differ there:

1. *The output through the shared array* (`write_o_reg_gmem`, 16-bit branch). Each lane
   stores four words, then each lane loads 128-bit groups that contain words stored by other
   lanes of its warp, and there is no barrier between the two. (Where `stmatrix` is used the
   stores are one instruction of the whole warp; the loads still follow without a barrier.)
   A barrier is needed: a block barrier fits the rule of this document, a warp barrier needs
   the rule one level down.
2. *One cell stored by four lanes*, with the same value: the per-row logarithm (its index
   is computed from `lane / 4`), and the maximum and sum in the shared array of the merge.
   One lane has to store.
3. *Tiles of 16, the merge.* After its one barrier the warps along KV load the entries of
   the first of them from a shared array, while that warp can already be storing the output
   words of (1) into the same bytes (the two arrays are members of a union). What the
   loading warps compute there is not used. A barrier is needed, or separate arrays.

What the framework has: barrier loops with a loaded trip count, shared arrays, shuffles
under uniform control, a precondition about contents (in the model). What it needs beyond this
document: several blocks; cells of type `f32` and of the 16-bit types; the values of the
tensor-core products; the plan, as verified host code or as a precondition the host proves.

A first version takes the configuration with four warps along Q and one along KV (no merge
across warps), and may replace three things without changing the structure (accepted by the
maintainer), each to be said in the kernel's header: `cp.async` by ordinary loads and
stores, the swizzled layout of the shared tiles by a plain one, the three-dimensional grid
and block by one-dimensional ones.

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

Not on this path, and to be done when it is the cheapest way to more confidence: the proofs
of *Why the rules hold* stated on the model's own definitions (a reference execution of a
block in Verus, with `left_phase` and the load rule as its theorems), so that less of the
value rule is trusted.

## State

2026-11-30: in the model. The model suite has 152 items; the 24 of this document (MP1 to MP5,
MN1 to MN17, MJ1, MJ2) are five kernels and two proofs that verify and seventeen kernels that
are rejected where intended.

What the change cost existing code. Of the 128 items that were there before, 117 came out as
before without an edit. The other 11 needed one, of three kinds:

- 5 have a loop with stores and no invariant about the thread's state in it (a store now
  takes the handle mutably, so the loop needs the line `th@ == ..` that loops with barriers
  already had);
- 5 are attacks whose code called `write` with a handle that is not `&mut` (they were still
  rejected, for the new type error instead of the intended one);
- 1 is a probe that calls `sync_threads` on an arbitrary kernel and needed the new
  precondition. It also got probes for the new operations: after a store and a load, after
  `left_phase`, and after `launch_v` with uploads and downloads, `false` does not follow.

The kernel syntax writes the invariant about the thread's state into every loop now, with
or without events in the body. Nothing else in it changed: with the default `next` the new
obligations are trivial, and every kernel in the kernel syntax is checked as before.

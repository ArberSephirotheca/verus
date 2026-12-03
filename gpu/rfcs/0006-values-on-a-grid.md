# RFC 0006: the values in memory, on a grid of blocks

Status: accepted by the maintainer on 2026-12-02, and in the model (`gpu/lib/gpu.rs`) since
that day. It extends RFC 0005. Its kernels and proofs are `gpu/tests/model/grid_memory/`.

## What is missing

RFC 0005 gave the model the values in memory. Its rule for the host, `launch_v`, launches one
block. Real kernels are launched on a grid (the kernel that the first target follows has one
block per work item and head), and the kernel syntax launches every kernel on a grid. So the
host needs the same three things for a grid: a precondition about contents that it can
establish, the steps of every block, and what the device holds afterwards.

Inside the kernel nothing is missing. What a thread is told (`Buf::read`,
`Thread::left_phase`) holds on a grid as it stands, because of Condition 1 between blocks:
a store of one block conflicts with any access of another block to the same cell, so a block
that may access a global cell shares it with no store of another block.

## An example

```c
__global__ void rotate(const unsigned *x, unsigned *out) {      // launched <<<2, 2>>>
  __shared__ unsigned s[64];
  unsigned base = blockIdx.x * blockDim.x;
  s[threadIdx.x] = x[base + threadIdx.x];
  __syncthreads();
  out[base + threadIdx.x] = s[(threadIdx.x + 1) % blockDim.x];
}
```

The host uploads `x = [10, 11, 12, 13]` and wants `out == [11, 10, 13, 12]`. Block 0 stores
to `out[0..2)`, block 1 to `out[2..4)`, at times that have nothing to do with each other.
There is no instant at which "the memory after phase 0" exists for the launch: each block has
its own phases.

## The rule

**A block's own view.** For block b, let V_b(p) be the memory at the start of the launch
with the stores of block b's threads up to the moment the block enters its block phase p, and
without the stores of the other blocks. `Run::at` is this view. (For one block it is the
memory, as in RFC 0005.)

| | `x` | `out`, in the view of block 0 | `out`, in the view of block 1 | `out`, on the device |
|---|---|---|---|---|
| start | 10 11 12 13 | ? ? ? ? | ? ? ? ? | ? ? ? ? |
| after the launch | 10 11 12 13 | 11 10 ? ? | ? ? 13 12 | 11 10 13 12 |

- **In the kernel the view is memory.** A thread can load a global cell only if no other
  block may store to it, so what it loads is its block's view of the cell. The steps of a
  block (`step`) are statements about the view, and no longer mention the other blocks: a
  cell that no thread of the block may write in a phase is unchanged in the view, whatever
  the other blocks do.
- **Every view starts from the device's contents**, in every global cell, also in the cells
  the block stores to later and in the cells of other blocks.
- **The device ends with a block's view in every cell that no other block may store to**
  (`others_quiet`). For a cell a block stores to, that is Condition 1 between blocks, and the
  model has the lemma (`lemma_owner_alone`, proved from the kernel's `grid_free`).
- **A cell that no thread of the grid may write is as it was.**

The host puts the device's memory together cell by cell, each from the block that owns it.

## The host: `launch_grid_v`

```rust
pub fn launch_grid_v<K: Kernel + GridProtocol + Sync>(dev: &mut Device, k: &K, gdim: u32, bdim: u32)
    -> (run: Ghost<GridRun>)
```

- It asks for the kernel's precondition, for every block, of the runs that start from the
  device's contents (`starts_from`). `starts_from` gets a second clause: the value that a
  cell nobody writes has for the whole launch (`run.grid().stable`, the name under which two
  blocks load one array) is what the device held. `gp3_scatter_on_a_grid.rs`: the two-block
  obligation rests on "the entries of `idx` differ", which the host establishes.
- It returns the run of the launch. Its blocks are `block_of(run@, gdim, b, bdim)` for
  `b < gdim`. For each the host knows the kernel's precondition and `block_ran`: the view
  starts from the device's contents; the `step` of every block phase up to the block's own
  last one (`gp4_rounds_per_block.rs`: the number of barriers is loaded from memory and
  differs between blocks); and the device holds the last view in every cell that no other
  block may store to.
- A cell that no thread of the grid may write holds what it held (`launch_v` gets the same
  clause; it follows from the steps, phase by phase, and saves the host an induction when
  the number of phases is not a constant).

## The changes to the trusted model

The commit that put it into `gpu/lib/gpu.rs` shows the whole of it: 132 lines added, of
which 50 are comments, and 6 removed.

1. **`Run::at`** means the block's own view. No change for one block.
2. **`no_writer`** loses "and for a global cell no thread of another block at any time".
   The steps are about the view, which other blocks do not change.
3. **`GridRun::block(b)`**: the run of block b. **`GridRun::stable`** is said to be the
   content at the start of the launch.
4. **`others_quiet`**, **`never_writes`**: definitions. **`lemma_owner_alone`**: a proof,
   checked whenever the model is.
5. **`starts_from`**: the second clause.
6. **`launch_v`**: the clause for cells nobody may write.
7. **`block_of`**, **`block_ran`**, **`launch_grid_v`**.
8. **`Device::alloc`**, **`alloc_shared`**: an allocation does not change what the other
   buffers hold. (Without it a host that uploads and then calls a function that allocates
   the kernel's shared arrays, as the launch function of the kernel syntax does, has lost
   what it uploaded.)

## What decides whether it is sound, with the kernels that must not verify

- **A view is not memory where another block stores.** Block 0's view of `out[2]` is the
  content at the start; the device holds what block 1 stored. The host is told about the
  device only through a block that is alone with the cell (`gn1`), and a thread cannot load
  such a cell at all: that kernel fails Condition 1 between blocks (`gn8`).
- **Facts are about the blocks of the grid** (`gn2`: block 2 of a grid of 2), and a thread
  gets the steps of its own block only (`gn3`: a `Launch` value with the neighbour's index).
- **The precondition is asked of every block, for every run that starts from the device's
  contents** (`gn4`: an index uploaded twice, in the slices of two blocks). Every real block
  satisfies the hypothesis, by what a view is. Had `Run::at` been "the memory at the moment
  the block starts", the hypothesis would be false for a block that starts after another one
  has stored, it would need the guard "cells no other block stores to", and its truth would
  rest on an induction over the order in which the blocks start. The view avoids both.
- **"As it was" is said only of cells nobody may write** (`gn7`).
- **Nothing false follows** where every fact of a launch is in scope (`gn5`), and a wrong
  value is not provable (`gn6`).

## Why it holds

On a model in which a launch is a sequence of stores of all blocks, in the order in which
they take effect and each inside the footprint of its block
(`gpu/tests/model/grid_memory/gj2_blocks_interleaved.rs`, checked by Verus):

- `view_is_memory`: in a cell that no other block may store to, a block's view and memory
  agree after any number of the stores. So a load returns the view, and the device ends
  with it. `guard_needed`: in a cell that another block stores to they need not agree.
- `untouched`: a cell that no block may store to is as it was.
- `others_invisible`: a store of another block does not change a view. So a view is a
  function of the memory at the start and of the block's own stores, and inside one block it
  is the memory of the model of RFC 0005, on which the load rule and the phase composition
  are proved.

`gj1_reader_is_alone.rs` connects the hypothesis to the model's own definitions: for a block
that may load or store to a global cell, the kernel's `grid_free` gives `others_quiet`.

What stays an assumption is what RFC 0005 lists, read for a grid: that the machine's memory
during the launch is such a sequence for a kernel that satisfies both WarpDRF conditions, and
that every store of a real block is inside the block's footprint. The second is the
invariant of the whole execution, as before: a thread's store is checked against the
footprint by a proof that uses only facts that were true when the thread got them.

## Not in this proposal

- **Clusters.** `launch_grid_v` is for grids without cluster dimensions and kernels without
  cluster barriers, like every fact about values so far. A cluster barrier orders two blocks,
  so a block could load what another block of its cluster stored: the views would have to be
  per cluster and cluster phase.
- What RFC 0005 leaves out: values across warp barriers, cells of other types, tensor cores,
  the kernel syntax.

## A target for the kernel syntax

`gt1_expansion_target_rotate.rs` is the example in the form the expansion of the kernel
syntax is to write it, by hand: the author's part is the kernel body and its `requires`, and
a host that writes nothing about the kernel but the call `rotate::launch(..)` knows `out`
afterwards. The new parts have shapes that do not depend on the kernel:

- per store, the value it leaves as a function of the storing thread: the right-hand side
  of the assignment, with every load named by the memory it reads;
- `next`: "a cell this store may write holds the store's value";
- per store, a lemma that its thread is the only writer of the cell in the block phase,
  from the kernel's own race proof;
- in the body, before every barrier and at the end, the proof that the thread keeps the
  promise, and before a load from a cell stored to in the phase before, who stored to it;
- per store to a buffer argument in the last phase, a lemma for the cell on the device after
  the launch in terms of the device before, which follows the loads back through the stores
  of the earlier phases;
- the postcondition of `launch`, for every block and thread.

They verify without a hint that is about rotation, and a launch that claims another
function does not (`gt2`). This is evidence that the rule can be used from the kernel
syntax without the author writing `next`. The expansion itself is RFC 0007.

## State

2026-12-02: in the model. Items GP1 to GT2 of the model suite (`gpu/tests/model/run.sh`,
`grid_memory/`), 16 items. The file names are used below.

| Item | Shows |
|---|---|
| `gp1_rotate_on_a_grid.rs` | the example; the host knows `out` in terms of the `x` it uploaded |
| `gp2_in_place.rs` | a buffer the kernel loads and stores to; a buffer nobody stores to is as it was |
| `gp3_scatter_on_a_grid.rs` | indices loaded from memory; a precondition about contents that the two-block obligation uses and the host establishes |
| `gp4_rounds_per_block.rs` | a number of barriers loaded from memory, different in the two blocks; what the rounds add up to is an induction in a lemma without threads |
| `gn1` to `gn8` | the eight rejections named above and in their headers |
| `gj1`, `gj2` | the two proofs of *Why it holds* |
| `gt1`, `gt2` | the target for the kernel syntax, and a wrong one |

What it cost existing code: nothing. The 152 items that the model suite had before come
out as before.

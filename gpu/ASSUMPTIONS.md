# What is trusted, and what it assumes

A result of Verus about a kernel or a host means what it says only if the following holds.
No check can state these; whatever a check can state is a check (`gpu/x`). The trusted
files are pinned in `trusted.lock`.

## The machine behaves like the reference execution

The WarpDRF theorem: a kernel that meets Condition 1 (no data race under the phase rule) and
Condition 2 (complete participation) behaves like its sequential reference execution. It is
mechanised for a reference execution that terminates: with the paper for one warp, and in
Lean (`warpDRF-core:lean/Statements.lean`, on the branch `lean` of
`github.com/ArberSephirotheca/warpDRF-core`) also for blocks of several warps, grids of
blocks and clusters, for a block barrier that waits for the threads that have not exited, as
PTX has it, for asynchronous copies, and for a device on which a store becomes visible to
the other threads at any moment from the store to the barrier that orders it. The model
applies the conclusion to the kernels it accepts. That step is not mechanised: the contracts of the model are about ghost state, the
hypotheses of the theorems are about a trace, and that the first give the second is read
off the two texts.

For values the same assumption reads: as far as memory goes, a block phase is a sequence of
stores, each inside the footprint of its thread, in an order nobody chooses, and a load
returns the memory at its place in the sequence; a block enters phase p + 1 when every
thread has executed p + 1 block barriers; on a grid, the launch is such a sequence of the
stores of all blocks. On that model Verus proves the rules the model uses
(`tests/model/phase_memory/j1_guard_is_condition_1.rs`,
`tests/model/phase_memory/j2_phase_composition.rs`,
`tests/model/grid_memory/gj1_reader_is_alone.rs`,
`tests/model/grid_memory/gj2_blocks_interleaved.rs`).

Also assumed: a cell always holds a value, also one that was never stored to; and the facts
are about a launch that has finished (partial correctness).

## The GPU model (`lib/gpu.rs`)

- Its definitions say what the two conditions and a launch say. Read by the maintainer; the
  kernels that must not verify are items of `tests/model`.
- The bookkeeping of a thread's stores in the trusted operations: a store records, a wait
  for asynchronous copies records the copies it ends, a block barrier empties, nothing else
  changes it.
- Asynchronous copies. The bookkeeping of a thread's copies in flight: an issue adds one, a
  commit ages the groups, a wait takes out the copies of the groups it covers, nothing else
  changes it. In the reference execution a copy loads its source at the issue and stores to
  its destination at the wait; on the device it runs at some time between the two. Two facts
  are PTX's text: a wait makes the copies of the groups it covers visible to the waiting
  thread, and a group without a copy counts as a group.
- Floats and tensor cores. Each instruction is a function of the bits of its operands, the
  same in every warp, block and launch of one device; where PTX leaves a result unspecified
  (order and rounding of the multiply-accumulate, the approximations, the bits of a NaN)
  nothing more is assumed. An element of the product depends on its row of A, its column of
  B and its element of C. A float is its 32 bits. Which lane holds which element is PTX's
  text (`tests/model/tensor_values/tj1_layout.rs` has it as functions); it has not been
  probed on a device.
- 16-bit floats. The two conversions between `f32` and BF16 are each a function of its
  operand, and the result of the conversion to BF16 has 16 bits (`lemma_bf16_is_16_bits`,
  the one assumed lemma). No law relates the two conversions, and no pattern is computed.

## The participation pass and the kernel profile

`source/vir/src/warp_participation.rs` and `tools/harness.py`. The rules are in the header
of the pass. That they give Condition 2 is an argument on paper, by induction along the
reference execution; it has not been checked against the mechanised development. It needs:

1. every thread terminates: Verus's `decreases` checking, which untrusted code cannot opt
   out of, and a library that lets kernel code call nothing that blocks;
2. no thread runs code the checks have not seen: this is the kernel profile, `verus
   --no-cheating --no-external-by-default` on a root that marks kernel code untrusted and
   forbids `unsafe`. Outside the profile there are known gaps (an unchecked `Drop`
   implementation is not visible to the pass);
3. the roles `primitive` and `uniform` are on the right functions of the library.

`--no-verify` skips the pass, and the flags that select modules or functions skip its
per-function rules for what they do not select.

## A backend

There is none in this tree. One must keep every primitive where the source put it, turn a
float operation into the instruction it is named after without reassociation or
contraction, and not treat a load from a cell that was never stored to as undefined.

## Also trusted, and not trusted

Verus, rustc and Z3, and the changes this branch makes to upstream files
(`ci/upstream-files.txt`). Not trusted: the kernel syntax (`source/gpu_kernel`). Verus
checks everything it produces, and `gpu/x step tamper` checks that a wrong inference is
caught.

Comments cite the decisions behind the model and the kernel syntax as RFC 0001 to 0013. An RFC
is in `rfcs/` while it is a decision that is not yet code. When all of it is built it is
deleted: the code, the cases and this file say what holds, and the text is in the history
of this branch (`git log --diff-filter=D --name-only -- gpu/rfcs`).

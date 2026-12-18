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
  its destination at the wait; on the device it runs at some time between the two. Three
  facts are PTX's text: a wait makes the copies of the groups it covers visible to the
  waiting thread, a group without a copy counts as a group, and a copy with source size 0
  fills its destination with zeros. Such a copy still names a cell of its source, in bounds
  and declared as read: nothing is assumed about what the device does with the address.
- Copies of 16 bytes. One instruction is four copies of one cell each, issued together. A
  buffer starts at a multiple of 16 bytes, so an index that is a multiple of four cells is
  an address that PTX allows for the instruction. The runtime places every `__shared__` array
  so.
- Floats and tensor cores. Each instruction is a function of the bits of its operands, the
  same in every warp, block and launch of one device; where PTX leaves a result unspecified
  (order and rounding of the multiply-accumulate, the approximations, the bits of a NaN)
  nothing more is assumed. An element of the product depends on its row of A, its column of
  B and its element of C. A float is its 32 bits. Which lane holds which element is PTX's
  text (`tests/model/tensor_values/tj1_layout.rs` has it as functions). The square root is
  `sqrt.rn.f32`, of which PTX says that it rounds as IEEE 754 does; the model does not say
  it, and names the root like every other result.
- 16-bit floats. The two conversions between `f32` and BF16 are each a function of its
  operand, and the result of the conversion to BF16 has 16 bits (`lemma_bf16_is_16_bits`,
  the one assumed lemma). No law relates the two conversions, and no pattern is computed.
- One queue per device. The launches and the copies of a `Device` run one after the other, in
  the order in which the host calls them, and each finds what the one before left. A call may
  return before they have run: `Device::mem` is what the memory holds once everything queued
  so far has run. CUDA says this of the operations of a stream, with two exceptions that the
  runtime does not use: programmatic dependent launches, which let two kernels overlap, and
  the batched asynchronous copies. That the host cannot tell such a device from one that runs
  each operation inside the call is proved on a model of the queue
  (`tests/model/queue/qj1_the_queue_is_eager.rs`), given that the host does not touch a
  buffer that a queued copy holds. Rust checks that: the copy takes the `HostBuf` away.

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

## What is asked: specifications and the gate

`gpu/x gate NAME FILE` says that an implementation meets the specification `spec/NAME.rs`.
It rests on the root that `tools/harness.py` writes for it (the header of that file says
what each line buys) and on the profile above. A specification and the definitions it is
written with (`lib/host.rs`) are verified, not trusted: nothing in them is assumed. They
are pinned in `trusted.lock` all the same, because they are what is asked.

- Whether a specification asks for the right thing is its reader's judgement. Which cells
  it leaves open is not: `gpu/x unnoticed NAME` shows them, and
  `gpu/tests/unnoticed/items.txt` lists them for each specification. The lock
  makes a change to a specification visible. A change of the file together with its line
  in the lock is stopped by review and by nothing else, as for the trusted files; the
  verdict of the gate prints the hash of the specification it measured against.
- Over floats a specification fixes which operations of the device are applied to which
  values: the model gives them names, not numbers. `tile_scores` fixes the order too, and an
  implementation that orders them otherwise does not meet it, whatever bits a device would
  give. `attention` leaves the order of its sums and maxima open (each number once, two at a
  time), so several results meet it, and `gpu/x unnoticed` can call them neither fixed nor
  open. Neither says how far a result is from the one in real numbers.
- A specification says nothing about time or memory.
- The kernels of `ops/` are expanded and verified like any kernel, the erasure check
  included. They are not cases of `tests/kernels`: they are not compared with the
  reference and not held to the quantifier budget.

## Seen on one device

`gpu/x probe` runs the programs of `probes/` on the device of the machine and records what
they print in `probes/observed/`. A probe knows nothing of the model; `gpu/x step probes`
compares the records with the model as it is, on any machine. One device is evidence for an
assumption above, not a proof of it. The records are of a device of compute capability 11.0:

- the multiply-accumulate `m16n8k16` on BF16: a one in one place of A and a one in one place
  of B, for every pair of places, and a one in each place of C. Every result is where the
  model has it, and Verus proves that from the model's own functions. On random operands an
  element of D did not change by a bit when every place outside its row of A, its column of
  B and its element of C was given another value, and the same operands gave the same bits
  in another warp of another launch;
- an asynchronous copy with a source size, of 4 and of 16 bytes (`Buf::cp_async_zfill`,
  `Buf::cp_async16`): after the wait the destination holds what the source held, or zero
  when the size is zero. The device allocations and a shared array declared `alignas(16)`
  started at multiples of 16 bytes;
- the two BF16 conversions, on all 2^32 floats and all 2^16 patterns: an operand has one
  result, whichever thread converts it. The record also says which functions they are (to
  BF16: a NaN gives `7fff`, any other float is rounded to the nearest, a tie to the even
  pattern; from BF16: the pattern followed by sixteen zero bits). The model assumes neither;
- `sqrt.rn.f32` on all 2^32 floats: an operand has one result, whichever thread takes its
  root. The record also says which function it is: the result is the square root of the
  processor (`sqrtf`), bit for bit, wherever one of the two is a number, and a NaN of other
  bits for the negative floats and the NaNs. The model assumes neither.

Not probed: that the result of the conversion to BF16 has 16 bits (it is the size of the
register PTX gives the instruction), and everything about when a copy or a store becomes
visible (a device that shows a value late in one run says nothing about the next).

## Running on a device

`gpu/x run FILE.rs` verifies a program, builds it and runs it. rustc compiles the bodies of the
kernels to PTX; Verus verifies the program and compiles the host in the same run; the driver
loads the PTX. The bodies are the ones Verus checked: the same file, through the same macro.
What has to hold beyond the contracts:

1. rustc, LLVM and the driver that compiles the PTX keep the meaning of the body. The support
   for the target `nvptx64-nvidia-cuda` in rustc rests on unstable features, so this is said of
   the compiler that `rust-toolchain.toml` names.
2. The driver's compiler keeps a collective operation where the PTX has it. That the PTX has it
   where every thread that takes part reaches it is checked (`tools/ptx.py`), because the
   compilers before it do not always keep it: LLVM 23 moved a tensor-core product under a
   branch on the lane (`tests/device/product_between_branches.rs`), and rustc does not tell LLVM
   that an `asm!` may not be moved or copied.
3. The runtime does what the contracts say (`lib/rt_device.rs` on the device, `lib/rt_host.rs`
   on the host), and `tools/ptx.py` is right when it accepts. Where it cannot tell it refuses.
4. `tools/device.py` gives both compilers one program and packs the arguments of a launch in the
   order in which the kernel reads them. That a file cannot show the two compilers different
   programs is checked on its tokens (`source/gpu_kernel/src/one_program.rs`).

These files are pinned in `trusted.lock`. What the contracts asked of them, and where it is:

- a float operation is the one instruction that it is named after. LLVM would evaluate some
  itself, and its `inf - inf` is another NaN than the device's, so it does not get to see them
  (`tests/device/not_a_number.rs`). On the host a float operation of the model ends the program;
- an error of anything queued comes to light in `Queued::wait` and `Device::download`, which end
  the program: what they promise rests on everything before them;
- the arguments of a launch are copied at the call. A kernel object written by hand can refer to
  a variable of the host, which the host may change after the call
  (`tests/model/queue/qp3_arguments_at_the_call.rs`); it has no device code, and the launch
  refuses it;
- the memory of a `Queued` that the host drops or forgets is never freed;
- a `Device` and the buffers of the host may be shared between threads of the host, as Rust
  concludes from the model's types.

Clusters have no device code yet, and a kernel with one is refused by name. `gpu/x step device`
runs every accepted case of `tests/kernels` that has a host and compares the numbers that Verus
proved with those that the device gave. It is evidence for the list above, on one device.

## Also trusted, and not trusted

Verus, rustc and Z3, and the changes this branch makes to upstream files
(`ci/upstream-files.txt`).

Of the kernel syntax (`source/gpu_kernel`), what it infers is not trusted: the protocol, the
footprints and the values are stated to Verus, which checks them against the body the syntax
produces, and `gpu/x step tamper` checks that a wrong inference is caught.

That the body it produces does what the written body does is not trusted either. The syntax
rewrites the body it is given (an early `return` becomes an `if` with an `else`, a store and
a float operation become calls, a loop with copies becomes helper functions) and infers from
the result, so a mistake in a rewrite makes the body and what is inferred wrong together, and
Verus sees nothing. The syntax therefore compares the two itself, for every kernel it
expands (the erasure check, `source/gpu_kernel/src/erase.rs`): one interpreter reads the body
as written and the executable functions of the expansion, and the two have to do the same
operations of the device and the same calls of other functions, in the same order, with the
same operands, under the same conditions. An expansion that differs is an internal error. A
body with a form the interpreter has no rule for is rejected by name (capability `unchecked`),
as is what the syntax cannot rewrite (`gpu-kernel capabilities`).

What this leaves trusted is that interpreter: how it reads Rust (scopes, the order of
evaluation, assignment, conditionals, loops, calls) and its dictionary between the kernel
syntax and the model (`y[i] = v` is `y.write(i, v, th__)`). Its file is pinned in
`trusted.lock` with the other trusted files.
`source/gpu_kernel/tests/erasure.rs` tests both. Each point of the reading is stated as Rust,
where the compiler decides it, next to an expansion that respects it and one that does not. And the check as a whole is tried on
every expansion of `tests/kernels` with one thing changed in its executable code, in every
place (`gpu/x step erasure`): the check has to see the change, or the changed expansion has
to run as the unchanged one on a machine that shares nothing with the check. The mistakes of
rewriting that were found before the check existed (cases KB10, KB11, KU8 and KU9 of
`tests/kernels`) are among the expansions those tests have it refuse.

The check does not look at types (rustc types the expansion), at whether a loop ends, or at
the clauses of the launch contract. A clause that the author wrote (`requires`,
`ensures ... by`) is restated by the syntax in the terms of the model, and nothing compares
the two statements. A host is verified against the restated one (`gpu/x expand` shows it), so
what Verus proves of a host holds of the expansion whatever the author meant.

Comments cite the decisions behind the model and the kernel syntax as RFC 0001 to 0017. An RFC
is in `rfcs/` while it is a decision that is not yet code. When all of it is built it is
deleted: the code, the cases and this file say what holds, and the text is in the history
of this branch (`git log --diff-filter=D --name-only -- gpu/rfcs`).

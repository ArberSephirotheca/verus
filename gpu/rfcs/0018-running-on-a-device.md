# RFC 0018: running a verified program on a device

Status: proposed (2026-12-15). Nothing of it is in the trusted files. The prototype is
`gpu/proto/backend`: a copy of the model in which every operation has a body
(`diff gpu/lib/gpu.rs gpu/proto/backend/gpu_backend.rs` shows the 68 new lines), the two
halves of a runtime, a check of the PTX, and the command that builds a program and runs it.
That kernels go through rustc to PTX, and not through printed CUDA, is the maintainer's answer
(2026-12-15) to the question this started from, and so is that the same kernels in plain CUDA
stay next to them as a benchmark.

## The problem

A program that Verus accepts cannot be run. `gpu/tests/kernels/contents/gather.rs` with a `main`
that calls its host:

```
verification results:: 26 verified, 0 errors
thread 'main' panicked at gpu/lib/gpu.rs:1994:9:
not implemented
```

Every operation of the model is a contract and no code. What can be done today is to print the
kernel as CUDA (`gpu-kernel emit-cuda`, made for the comparison with the reference) and to write
the host a second time in C++, where nothing checks it. With a page table that names page 9 of 4,
which the verified host is not allowed to launch, the second host runs, reads 0 and reports no
error.

## What is proposed

```
$ build.py gpu/tests/kernels/contents/gather.rs --trace
verification results:: 26 verified, 0 errors
...
download [77] = 77
```

A file with the kernels and `pub fn host()` goes this way:

1. rustc compiles the bodies of the kernels to PTX (target `nvptx64-nvidia-cuda`). They are the
   bodies that Verus checks: the same file through the same macro, with the ghost code erased by
   Verus's own macros.
2. `ptx.py` reads the PTX and refuses it unless every collective operation is where all the
   threads that have to take part reach it.
3. Verus verifies the file, and the same run of Verus compiles the host, with the PTX inside.
4. The program loads the PTX through the CUDA driver and runs.

No case, no specification and no line of the expansion changes. In the model a body
`unimplemented!()` becomes a call, and no contract is touched.

**The device half**, `rt_device.rs`, has one short function for each operation of the model.

**The host half**, `rt_host.rs`, makes a `Device` one stream of the driver and meets the demands
that `ASSUMPTIONS.md` has under "A backend": launches and copies are queued in the order of the
calls; the arguments of a launch are copied out of the kernel object at the call; `wait` and
`download` look for an error of anything queued before them and end the program if there is one;
a buffer whose ticket is dropped is never freed. A kernel object that the tool has made no device
code for, which is any object that was not made by a `kernel fn`, is refused at the launch.

In the model a `Device` and the buffers of the host can be shared between threads of the host, and
so they can here (`tests/two_host_threads.rs`).

**One program.** The two compilers read the same copy of the kernels. `cfg` is refused, since it
could show them different programs. rustc has no `std` for the device, so a host that needs `std`
(`Vec`, `Arc`, threads) is a second file, which only Verus compiles.

## What went wrong on the way

Each of these is a program that Verus accepts and that a straightforward backend gets wrong.

**A tensor-core product that eight lanes execute.** In `tests/product_between_branches.rs` all 32
lanes perform a product, between two branches on the lane. rustc, through LLVM, gave

```
	setp.gt.u32 	%p1, %r1, 7;
	@%p1 bra 	$L__BB2_2;
	...
	mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 ...
```

LLVM marks a barrier and a shuffle as `convergent`, which forbids this. It has marked the product
so since 2026-12-07 (llvm/llvm-project#248297), which is after the LLVM 23.1.5 of rustc 1.100.1.
rustc does not mark an `asm!` so, on its main branch neither: a shuffle written with `asm!` was
split into one for each arm of a branch. This is the second condition of WarpDRF, proved of the
source and then broken by the compiler. Two answers. Collective operations go through
intrinsics, with a warp barrier in front of the product, which LLVM then leaves in place and
which costs nothing that we could measure; the barrier can go when rustc has the newer LLVM. And
`ptx.py` checks the result, whatever the compiler did.

**One operation with two results.** The model says that an operation on floats is a function of
the bits of its operands. `tests/not_a_number.rs` computes `inf - inf` twice, once with operands
that the compiler knows, and its host proves that the two results are the same. The device
returned `7fffffff` and `7fc00000`: the second was computed by LLVM, which has another NaN. Neither
LLVM nor Rust promises the bits of a NaN, so it is the model that asks for more. Float operations
are now single instructions that LLVM does not look into. On the host they are refused,
for the same reason.

**A product and a sum in one operation.** nvcc makes one operation of `a * b + c` unless told
otherwise, and the model says that there are two. rustc does not do it.

## The check of the PTX

For every entry `ptx.py` builds the control-flow graph, finds for every branch whether two
threads of a block, or two lanes of a warp, can go different ways, and refuses a barrier or a
warp operation that such a branch decides about. It has a list of the
instructions that it knows and refuses any other, and it refuses where it cannot tell. It accepts
every accepted case of `gpu/tests/kernels`, with the loops that LLVM unrolls, and refuses the two broken outputs above
and nine more written by hand. It does not look at anything else: that the PTX computes what the
body says is left to rustc.

## What it was tried on

On one device of compute capability 11.0:

- `gpu/proto/backend/suite.py`: all 153 accepted cases of `gpu/tests/kernels` compile and pass
  `ptx.py`. 115 have a host, and it runs without an error. 50 of them load numbers that Verus
  proved, 76 in all, and every one is the proved one. The other 65 load nothing that was proved to
  be a number, so they show that the program runs and no more.
- `gpu/proto/backend/run.py`: 23 items, among them the loop of an engine that stays one step
  ahead of the device (`QP2` of `gpu/tests/model`) for 20 steps with two pairs of host buffers.
- The suites of `gpu/tests/model` and `gpu/tests/kernels` come out against the copy of the model
  as they do against the model, 282 items and 284, with one exception: `QN8` makes a `HostBuf`
  by hand and names its private field, which has another name in the copy. `BN4` is that attack
  with the new name, and it is rejected.

## The same kernels in CUDA

`bench.py` takes the accepted cases that can be printed as CUDA, builds them with both compilers,
takes both through the same `ptxas`, and runs both on the same data. That is 88 cases with 91 kernels.
55 of the kernels have a host, and every buffer is the same bit for bit after every launch, with
nvcc's `-fmad=false`. The code from rustc has fewer instructions for 18 kernels, as many for 38 and
more for 35; in sum 3,464, and 3,581 from nvcc.

These launches are small. `speed.py` has three kernels at sizes at which time can be measured,
written once as a `kernel fn` and once in CUDA by hand. Median of 21 runs, nvcc with
`-fmad=false`:

| kernel | rustc | nvcc | results |
|---|---|---|---|
| `saxpy`, 16 million floats | 0.79 ms | 0.79 ms | the same bits |
| `rotate`, a remainder by `blockDim.x` | 0.62 ms | 0.60 ms | the same bits |
| `attend`, 2048 blocks over 256 tiles: the round of attention of `KM49` | 0.84 ms | 0.79 ms | the same bits |

With nvcc's default flags `attend` takes 0.80 ms, and one result in ten has other bits.

Where the difference comes from was found by changing only that place in the PTX of rustc:

- `rotate`: LLVM turns a remainder of 32 bits into one of 16 bits, because it knows that a block
  has at most 1024 threads. On the device the short one is the slower one. With `rem.u32` the
  time is nvcc's.
- `attend`: two BF16 values are put into one register with a shift and an `or`. If they are put
  together with one move, as a pair, `ptxas` makes one instruction of the two conversions before
  it, four times in the loop, and the time goes from 0.84 to 0.80 ms.

Both are for LLVM to improve, not for this tree. A third is a limit of rustc: it has no
`__shared__` array, only the memory that a launch asks for, whose size and use the compiler does
not know. A store to it that nobody reads has to stay (`KF17`: 56 instructions, and 2 from nvcc).

## What is assumed

New in `ASSUMPTIONS.md` if this is accepted:

1. rustc, LLVM, and the driver that compiles the PTX keep the meaning of the kernel's body. GPU
   support in rustc rests on unstable features, so the compiler is the one the tree is pinned to.
2. The driver's compiler keeps collective operations where the PTX has them. `ptx.py` sees the
   PTX and not what is made of it.
3. The two halves of the runtime do what the contracts say, and `ptx.py` is right when it accepts.
   They are trusted, and pinned like the model: 1,053 lines with the tool of decision 1.

## What it does not do

- Clusters: their operations have no device code, and a kernel that uses one is refused by name.
- Kernel objects written by hand.
- Freeing device memory: the model has no such call.
- Several devices, and devices of other vendors.
- Output. A host has no verified way to print. `--trace` shows what it loads from the device.

## Decisions for the maintainer

1. **What is trusted.** Proposed: the two halves of the runtime and the check of the PTX go into
   `trusted.lock`. The tool that writes the entry of a kernel and the list of its arguments does
   too, since a wrong order there is seen by nobody.
2. **When the check of the PTX cannot tell.** Proposed: the program is refused. The other way is a
   warning, and then the guarantee depends on who reads it.
3. **The names.** Proposed: `gpu/x run FILE.rs`, which runs `pub fn host()`; `gpu/lib/rt_device.rs`
   and `gpu/lib/rt_host.rs`.
4. **Where the runs on a device belong.** Proposed: a step `device` in the full tier that is
   skipped, and says so, on a machine without one; the comparison with nvcc as a step in no tier.

If this is accepted, the bodies go into `gpu/lib/gpu.rs`, the runtime next to it, the tests to
`gpu/tests/device`, the tools to `gpu/tools`, and the prototype is deleted.

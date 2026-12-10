# RFC 0010: asynchronous copies in the kernel syntax

Status: accepted by the maintainer (2026-12-09), with the spelling `cp_async(&s[i], &x[j])`
and no twin in the reference for kernels with copies. Stages 1 and 2 are in the expansion
(`source/gpu_kernel`); their cases are `gpu/tests/kernels/copies`, and the two targets that
were written by hand are items of the model (`AT1`, `AT2`). This file keeps what is not
built.

## What is built

```rust
cp_async(&s[i], &x[j]);   // cp.async.cg.shared.global [s + i], [x + j], 4
cp_async_commit();        // cp.async.commit_group
cp_async_wait(1);         // cp.async.wait_group 1
```

in straight-line code, under conditions (`cp_async` only), and in a `for v in lo..hi` loop
with barriers, where a copy may be in flight across one back edge. The author writes no
footprint, no phase and no invariant about copies. What a kernel with copies cannot contain
is rejected by name: the names that start with `async-` in `gpu/x capabilities`.

## Stage 3: families of copies

Not designed in detail, and not built.

- `cp_async` in a loop without barriers (`async-loop` today): one statement issues a copy
  per iteration, so the list of copies in flight becomes a set indexed by the loop variable,
  and so does the invariant of a loop with barriers around it.
- A copy of 16 bytes, as four cells.
- Copy operations in a loop with barriers that is nested in another loop, or that is not a
  `for v in lo..hi` loop (`async-loop-form` today).
- `cp_async_commit` and `cp_async_wait` under a condition that every thread of the block
  takes the same way (`async-conditional` today). The rest of a kernel after an early
  `return` counts as under a condition.
- The value of a copy whose source is a buffer that the kernel stores to. Today it is not
  followed, and `gpu/x followed` says so.

A real tile fetch needs the first two together with zero fill, which is a rule of the model
and so an RFC of its own, and buffers of other types than `u32`.

## The reference

A kernel with a copy has no CUDA twin and no record of what faial-subgroup says: the commit
that the records are of has no rule for cp.async. The port's verdict on these cases stands
alone, checked by the items and their markers. The present tip of faial-subgroup reads
copies written as inline PTX; moving the records to it records every case again, and is a
separate decision.

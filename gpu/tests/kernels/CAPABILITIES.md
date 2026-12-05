# What the kernel syntax supports

One section per capability. A capability that is *there* has cases under the directory of the
same name, with verdicts and protocols that agree with the reference (`conform.py check`).
A construct outside every capability that is there is rejected with an error that names the
capability (DESIGN rule 2); those are the *not yet* rows.

## There

| Capability | What | Cases |
|---|---|---|
| `block` | one block: stores and loads at indices over the thread index, parameters and loop variables; branches; counted loops `for v in lo..hi`; a local that a counted loop advances by a fixed amount (`base += block_dim()`); conditional values (`if c { a } else { b }`); `x & (2^k - 1)`; `while` loops without barriers; an early exit at the top of the body; an index the inference does not know counts as any cell | `block/`, `faial/` |
| `grid` | several blocks: the obligation between two blocks is proved for every pair of accesses to a buffer that is not a shared array | `grid/` |
| `stride` | `for v in (lo..hi).step_by(s)`; indices that are digit strings in a mixed radix (`blockIdx.x * blockDim.x + threadIdx.x`, `row * stride + col`, `lo + k * step`) | `stride/`, `block/row_ownership.rs` |
| `barrier` | `sync_threads()` in straight-line code, under a block-uniform branch, in a counted loop with block-uniform bounds whose iterations execute a literal number of barriers | `barrier/` |
| `warp` | `sync_warp()`, `shfl`, `shfl_xor`, `reduce_sum` under warp-uniform control; shared arrays (`shared_buf`) | `warp/` |
| literal loops | `while x > c { ..; x = x / d; }` and its relatives, where `x` starts at a literal, is compared with a literal and is advanced once per iteration by a literal (`+ - * / >> <<`): the values are known at expansion time, so the loop may contain barriers and collectives. The shuffle reduction `for (offset = 16; offset > 0; offset /= 2) v += __shfl_xor_sync(.., v, offset)` is this | `warp/shuffle_reduction.rs` |
| `loads` | a value loaded from a buffer parameter that the kernel never stores to is a value the inference names: every thread of the launch that loads the cell gets the same. It may be an index, the stride of an index, a loop bound, a condition, and the guard of a barrier or collective if its cell is the same for the block or the warp. A value loaded from a buffer the kernel also stores to, or from a shared array, is named where a barrier or a collective depends on it (a guard, a loop bound), as the value the cell has in that block phase or warp phase; Verus proves at the load that no store falls on the cell there | `loads/`, `faial/read_congruence.rs`, `barrier/data_guarded_barrier.rs`, `host/loaded_flag*.rs`, `warp/fig4_memory_guard.rs` |
| `host` | every kernel has `NAME::launch`; a host call that does not meet the contract is rejected at the call, with the clause it fails. Besides the kernel's `requires`: a legal launch shape, and every buffer argument belongs to the device, is a global buffer and differs from the others | `host/`, `gpu/examples/engine_slice.rs` |
| `values` | what a kernel computes (RFC 0007, first two stages): where every store is an expression of loaded values, with a constant number of block barriers and no warp barrier, also for a store in a plain `for` loop whose iterations store to different cells (the postcondition is then per iteration, `NAME::BUF_cell(b, t, v)`), `NAME::launch` has a postcondition that says, for every store to a buffer argument, what the cell holds afterwards in terms of the device before the launch; `assert(NAME::BUF_cell(b, t))` asks it about the cell of thread `t` of block `b`; a cell of such a buffer that no thread stores to holds what it held. The author writes nothing for it. A kernel outside this is checked as before, and the documentation of its `launch` says why it says nothing about the buffers the kernel stores to. The launch of every kernel says that a buffer argument the kernel has no store to holds what it held, so a host can chain launches | `values/` |

The cases under `faial/` are kernels after faial-subgroup's own examples (`faial-subgroup:examples/drf`),
under the same names. `BENCHMARK.md` maps the items of the paper's benchmark to cases.

## Not yet (rejected by name)

| Capability | What is rejected |
|---|---|
| `early-exit` | `return` inside a loop or a nested branch; `break`, `continue`; labelled blocks and loops; `let ... else` |
| `while-barrier` | a barrier or collective inside a `while` loop that is not a literal loop |
| `nested-barrier-loops` | a loop whose iterations do not all execute the same, literal, number of barriers (a barrier loop nested in it with a symbolic bound) |
| `stride-barrier` | a barrier or collective inside a loop with a step |
| `conditional-event` | a barrier or collective on the right of `&&` or `||`, or inside the index of a store |
| `compound-store` | `b[i] += v` on a buffer cell |
| `typed-buffers` | reference parameters other than `&Buf` (cells are `u32`) |
| `generic-kernel`, `kernel-postcondition`, `nested-item`, `closure`, `match`, `general-loop`, `iterator-name`, `loop-ensures` | the corresponding Rust or Verus constructs inside a kernel |

## Not yet (accepted, with a result that is weaker than the reference's)

| What | Effect | Case |
|---|---|---|
| An index, or a condition around accesses, made of a value loaded from a buffer that the kernel also stores to, or from a shared array | the index is any cell and the condition is dropped: the reference ties a load to the stores that precede it, the port names such a value only where a barrier or a collective depends on it | |
| A guard of a block barrier loaded from a cell that a thread of the block stores to in the same block phase before a warp barrier, in a block of one warp | rejected at the load: the model names a value for the block only if no thread stores to the cell in the whole block phase | `loads/warp_ordered_block_guard.rs` (DISAGREEMENTS, KL13) |
| A fact about the contents of memory (a page table without repeated entries, row pointers that stay inside the values) | cannot be required by a kernel: a race that only such a fact excludes is reported, a bound that only it gives is checked at run time | `loads/page_per_block.rs`, `loads/csr_row_sum.rs` |
| A local assigned in a loop in any other way than `x += step` once per iteration | unknown after the first assignment | |
| Bit operations other than a mask of the form `2^k - 1`, shifts to the left, signed integers | unknown | |

## In the model, not in the syntax

Clusters (`cluster_sync`, loads through distributed shared memory), tensor cores
(`mma_bf16`), kernel functions that call kernel functions, two- and three-dimensional
launches (not in the model either), atomics (not modelled).

## Checked by the port and not by the reference

Bounds of every access; the launch contract at every host call; arithmetic overflow in
kernel code; a positive step. (Participation at the block barrier is checked by both: by
the port in the same run, by the reference with its separate tool `faial-sync`.)

# What the kernel syntax supports

One section per capability. A capability that is *there* has cases under the directory of the
same name, with verdicts and protocols that agree with the reference (`conform.py check`).
A construct outside every capability that is there is rejected with an error that names the
capability (DESIGN rule 2); those are the *not yet* rows.

## There

| Capability | What | Cases |
|---|---|---|
| `block` | one block: stores and loads at indices over the thread index, parameters and loop variables; branches; counted loops `for v in lo..hi`; `while` loops without barriers; an early exit at the top of the body; an index the inference does not know (a loaded value) counts as any cell | `block/` |
| `grid` | several blocks: the obligation between two blocks is proved for every pair of accesses to a buffer that is not a shared array | `grid/` |
| `stride` | `for v in (lo..hi).step_by(s)`; indices that are digit strings in a mixed radix (`blockIdx.x * blockDim.x + threadIdx.x`, `row * stride + col`, `lo + k * step`) | `stride/`, `block/row_ownership.rs` |
| `barrier` | `sync_threads()` in straight-line code, under a block-uniform branch, in a counted loop with block-uniform bounds whose iterations execute a literal number of barriers | `barrier/` |
| `warp` | `sync_warp()`, `shfl`, `shfl_xor`, `reduce_sum` under warp-uniform control; shared arrays (`shared_buf`) | `warp/` |

## Not yet (rejected by name)

| Capability | What is rejected |
|---|---|
| `early-exit` | `return` inside a loop or a nested branch; `break`, `continue`; labelled blocks and loops; `let ... else` |
| `while-barrier` | a barrier or collective inside a `while` loop |
| `nested-barrier-loops` | a loop whose iterations do not all execute the same, literal, number of barriers (a barrier loop nested in it with a symbolic bound) |
| `stride-barrier` | a barrier or collective inside a loop with a step |
| `conditional-event` | a barrier or collective on the right of `&&` or `||` |
| `compound-store` | `b[i] += v` on a buffer cell |
| `typed-buffers` | reference parameters other than `&Buf` (cells are `u32`) |
| `generic-kernel`, `kernel-postcondition`, `nested-item`, `closure`, `match`, `general-loop`, `iterator-name`, `loop-ensures` | the corresponding Rust or Verus constructs inside a kernel |

## In the model, not in the syntax

Clusters (`cluster_sync`, loads through distributed shared memory), tensor cores
(`mma_bf16`), kernel functions that call kernel functions, two- and three-dimensional
launches (not in the model either), atomics (not modelled).

## Checked by the port and not by the reference

Bounds of every access; the launch contract at every host call; arithmetic overflow in
kernel code; participation at the block barrier (a guard around `sync_threads()` must be
block-uniform); a positive step.

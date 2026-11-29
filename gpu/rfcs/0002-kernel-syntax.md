# RFC 0002: kernel syntax

Status: draft, written while the maintainer was away. The choice between "expansion in the
`verus!` macro" and "a new function mode inside the compiler" was put to the maintainer and
not answered; this RFC goes ahead with the first and says what would have to change for the
second.

## Surface

```rust
kernel fn NAME(PARAMS)
    requires CLAUSES        // optional: the launch contract
{
    BODY
}
```

**Parameters.** Scalars (`u32`, `u64`, `usize`, `bool`, ...) are passed by value. A device
buffer is `&Buf`. Distinct buffer parameters must be distinct buffers; this is part of the
launch contract and is checked at the launch, not assumed.

**The launch contract.** `requires` is a Verus specification over the parameters and the
launch: `block_dim()`, `grid_dim()`, `block_idx()`. It must hold for every block. A kernel
that is only correct on one block says `grid_dim() == 1`.

**Body.** Rust statements, per thread:

| Construct | Meaning |
|---|---|
| `thread_idx()`, `block_idx()`, `block_dim()`, `grid_dim()` | `threadIdx.x`, `blockIdx.x`, `blockDim.x`, `gridDim.x` |
| `b[i]` | load from buffer `b` |
| `b[i] = e;` | store |
| `let s = shared_buf(N);` | `__shared__` array of `N` cells, one instance per block (top of the body only) |
| `sync_threads();` | `__syncthreads()` |
| `sync_warp();` | `__syncwarp()` (full mask) |
| `shfl(v, src)`, `shfl_xor(v, mask)`, `reduce_sum(v)` | warp collectives (full mask) |
| `if c { } else { }` | branch |
| `for v in lo..hi { }` | counted loop, step 1 |
| `while c invariant .. decreases .. { }` | general loop; it may not contain a barrier or a collective |
| `let`, assignment, arithmetic, `proof { }`, `assert(..)` | as in Verus |

A branch or counted loop that contains a barrier or a collective must have a guard that is
uniform at that level: the same in every thread of the block (for `sync_threads`) or in every
lane of the warp (for the warp operations). Nothing is annotated: the expansion works out the
level, declares the guard to the model, and the model and the participation pass check it.

**Host.** Every kernel gets `NAME::launch(dev, grid_dim, block_dim, ARGS..)`. Its
precondition is the kernel's `requires` for every block of that launch, plus: the launch
shape is legal, the buffers belong to `dev`, the buffer arguments are distinct.

## What a kernel expands to

Ordinary Verus items in the encoding of `gpu/lib/gpu.rs`:

- `struct NAME<'a>` with one field per parameter (and per shared array);
- `impl Protocol`: `pre` (the `requires`), the footprints `wr` / `rd` (one disjunct per access
  in the body), the schedules `bsched` / `wsched`, and the race obligations;
- `impl GridProtocol`: the obligation between two blocks;
- `impl Kernel`: the body, with every access turned into a model call, every uniform guard
  declared, and every loop given the invariant that ties the thread's phase and schedule
  position to the loop counter;
- `NAME::launch`.

All of it is derived by the inference of RFC 0003. Nothing in it is trusted (DESIGN rule 1).

## Why an expansion in `verus!`

- The result is ordinary Verus code, checked by the unmodified pipeline plus the
  participation pass. A mistake in the expansion cannot make a racy kernel pass.
- The change to upstream files is one call in `builtin_macros`. `kernel` is recognised on the
  token stream, so the parser fork (`dependencies/syn`) is not touched. Rebasing on a new
  Verus stays cheap.
- The expansion can be printed (`gpu-kernel expand`) and read.

What it costs: the expansion sees syntax, not types. It knows the type of a parameter from
its declaration and nothing about user-defined functions, so a call to one is a value it
knows nothing about. Error messages for generated obligations need care to point at the
kernel source (spans are kept for accesses, barriers and guards).

**The alternative** is a `kernel` function mode handled after type checking, in the
compiler: inference on typed, resolved code, obligations generated directly. It would lift
the limits above and cost a much larger change to upstream files, to be redone at every
rebase, and it would put the inference into the trusted compiler unless it also emitted
checkable items. The inference core (`source/gpu_kernel/src/infer.rs`) is written against
its own small representation so that it could be driven from either place.

## Open

- The spelling of a launch. `NAME::launch(dev, g, b, args)` is what exists; a CUDA-like
  `launch NAME<<<g, b>>>(args)` is possible on the token stream.
- Typed buffers (`Buf<f32>`), two- and three-dimensional launches.
- Kernel functions that call kernel functions (needs summaries).

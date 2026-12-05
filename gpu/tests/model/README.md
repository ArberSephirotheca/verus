# Per-thread (CUDA-style) kernels for WarpDRF on patched Verus

The footprint design of `../footprint`, moved from "Verus plus a lint" to ONE tool: Verus with
the participation pass of `../../verus-patch`. Kernels are written per thread, as in CUDA. The
lint (`lint.py`) is gone; what it checked outside Verus is now checked inside it.

Changes relative to `../footprint` (the library's obligations are unchanged):

* `gpu.rs` gives the event operations their roles: `Kernel::body` is
  `#[verifier::cluster(convergent)]`, `cluster_sync` is `cluster(primitive)`, `sync_threads`
  is `block(primitive)`, `sync_warp`, `shfl`, `shfl_xor`, `reduce_sum`, `mma_bf16` are
  `warp(primitive)`, and the guards `uniform_cluster` / `uniform_block` / `uniform_warp` are
  `(primitive, uniform)` at their level.
* A helper function that performs events declares `#[verifier::block(convergent)]` or
  `#[verifier::warp(convergent)]` (X8, M1, A14).
* `check.py` runs Verus only. In the item files, `//~ ERROR[lint]` now means "an error of the
  participation pass" (the tag `pass`), and the markers sit where the pass reports: at the call
  of the primitive.
* Two items are new: A03r and A04r, the two capability probes after their author declares
  roles. They are rejected as well.
* Tensor cores (added later, items T1 to T8n): `mma_bf16` is `warp(primitive)`. These items
  are about its safety; see "Tensor cores" below. Its value came with the items TP1 to TJ1.
* Clusters (added later, items K1 to K12): a third barrier level above the block, and loads
  through distributed shared memory; see "Clusters" below. For this, every footprint got a
  third phase: `wr`, `rd`, `race_free`, `grid_free` and `run.stable` take a cluster phase
  `cp` in front of `bp`. The existing items were changed mechanically (the new parameter,
  nothing else) and behave as before.

* Values in memory (added later, items MP1 to MJ2, `phase_memory/`): the memory at the entry
  of every block phase, the kernel's promise for a phase, and what a thread and the host may
  rely on; five kernels and two proofs that verify, seventeen kernels that must not. See
  `../../rfcs/0005-values.md`. For this, `Buf::write` takes the handle mutably; five existing
  items with a store in a loop got an invariant about the thread's state, and five attacks
  and one probe were adapted to the signature.

* Values on a grid of blocks (added later, items GP1 to GT2, `grid_memory/`): a block's own
  view of memory, what the host learns of every block of a launch, and a target for the
  kernel syntax; four kernels, two proofs and the target verify, eight kernels and a wrong
  target must not. See `../../rfcs/0006-values-on-a-grid.md`. No existing item changed.

* Floats and tensor cores, with values (added later, items TP1 to TJ1, `tensor_values/`): a
  float is its bits, a float operation of the device is a named function of its operands,
  and `mma_bf16` gives a lane its elements of D as one function of a row of A, a column of B
  and an element of C, by the layout of PTX; three kernels and the proof about the layout
  verify, six kernels must not. See `../../rfcs/0008-float-and-tensor-values.md`. No
  existing item changed (a kernel that declares no `mma_inv` has nothing new to prove).

Result of `./run.sh` with this tree's Verus: 178 items, 0
mismatches; 50 verify, 128 are rejected, every one of them by Verus (or rustc). The 15 items that `../footprint` could reject
only with the lint (G1 to G3, RT13, A02, A02b, A02c, A03, A03b, A03c, A04, N01, N03x, P4, M1n)
are among them.

Verus binary: set `VERUS=` to a Verus built with the patch (see `../../verus-patch/README.md`).

## Running

```
VERUS=/path/to/patched/verus ./run.sh      # every item of items.txt; exit 0 iff all OK
python3 check.py ID verifies|rejected path/to/item.rs [--verbose]     # one item
python3 harness.py path/to/item.rs [verus flags]                      # Verus alone on one item
python3 count_lines.py bench/*.rs          # annotation-burden count
```

A kernel file is not a crate root. `harness.py` generates the root for every run:

```rust
#[path = ".../gpu.rs"]   mod gpu;            // trusted model, carries #![verus::trusted]
#[verus::untrusted]
#[forbid(unsafe_code)]
#[path = ".../item.rs"]  pub mod kernel;     // the kernel file
```

and runs `verus --crate-type=lib --no-cheating --no-external-by-default` on it. Output line:

```
<id> expected=<verifies|rejected> observed=<verifies|rejected> <OK|MISMATCH> [verus=..] notes
```

## What is enforced where

"Kernel code" is everything in the kernel file (and the files it loads).

| What must hold | Enforced by | Mechanism | Items that test it |
|---|---|---|---|
| Condition 1 inside a block: conflicting accesses are ordered | Verus + `gpu.rs` | `Protocol::race_free` (two threads), conformance of every access to the footprint | B2, B3r, B5, B6x, B8r, B9, the `-lie` items |
| Condition 1 between blocks | Verus + `gpu.rs` | without clusters `GridProtocol::grid_free`, in clusters `ClusterProtocol::cluster_free`; `State::quiescent` asks about every block for global cells | A05, A05b, A08, GR1n-a, GR1n-b, B9f-g8; K3n, K4n, K7n, K7g-n |
| Condition 2, semantic half: every lane performs the same event sequence with the same guard values | Verus + `gpu.rs` | cluster / block / warp schedules without a block / thread / lane parameter | B7, B7n, B9p, S4n, X1, X2, X11n, K6n |
| Condition 2, structural half: the k-th event is the same dynamic instance | Verus, participation pass (rules R1, R2) | divergence of control over the SST of each body, for the cluster, the block and the warp | G1, G2, G3, B7-raw, M1n, T8n, K6n-raw |
| A loaded value is the same for a group of threads only if nobody may write the location while the group could load it | Verus + `gpu.rs` | `Buf::read` gives the value a name per interval: `run.stable` for a warp phase (`quiescent`), `run.block_stable` for a block phase (`block_quiescent`), `run.grid().stable` for the launch and a global cell (`grid_quiescent`); each condition ranges over the write footprints of every block | S4, S4n, A08, GR2, GR3, X6; V1, V2, V3n, V4, V5n, V6n, V7n |
| Distributed shared memory is accessed only while it exists | Verus + `gpu.rs` | a remote load lies between two cluster barriers: cluster phase at least 1, and `csyncs` barriers promised and checked at the end of the body | K3n, K5n, K5n-lie |
| The pass sees every event | Verus, participation pass (rule R0) | roles travel with functions; no closure, function value or `dyn` may perform an event | A03, A03b, A03c, A04, A03r, A04r |
| Every lane reaches every primitive: kernel code terminates | Verus (decreases; callee whitelist via `opens_invariants none`; with the patch, `--no-cheating` rejects the termination opt-outs in untrusted code) and the pass (no opt-out in code a convergent function can reach) | | A16; A02, A02b, A02c, RT13 |
| All kernel code is checked | Verus (`--no-external-by-default`; with the patch, `--no-cheating` rejects `#[verifier::external]` trait implementations in untrusted code) and the pass (every implementation that kernel code can reach must be checked code) | | N02, N03; N01, N03x, P1, P4, RT12 |
| Kernel code cannot assume anything | Verus (`--no-cheating` below `#[verus::untrusted]`; the roles `primitive` and `uniform` are trusted-only), rustc (`#[forbid(unsafe_code)]`) | the checker owns the crate root | A01, A15, RT8, RT9, RT10, RT2, A06b |
| Kernel code is device code: no launch, no allocation, no lock, nothing that blocks | Verus + `gpu.rs` | `Kernel::body` is `opens_invariants none`; no host-side function is | A07, P2, P3 |
| The kernel object is shared between threads soundly | rustc + `gpu.rs` | `K: Sync` on the launch rules | A06, A06b |
| No two launches overlap | rustc + Verus + `gpu.rs` | the launch borrows the `Device` exclusively and may touch only its buffers | A07, A07b |
| Thread handles cannot be forged, copied or edited | rustc + Verus | opaque `Thread`, created only by the launch rules | RT1 to RT5 |

## Tensor cores: `mma.sync`, safety

`th.mma_bf16(c, a, b)` stands for the wrapper that inference kernels put
around `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (`c += a * b` on one tile, every
lane holding its fragments in registers). The decision on 2026-11-28 was to check its safety
and leave its functional correctness for later; this section is the safety. Since RFC 0008
the result has a value as well (`tensor_values/`): an uninterpreted function of the operands
of the warp, so a kernel still cannot use it where a number is needed (T7n).

What PTX requires of the instruction (PTX ISA 9.5, "Multiply-and-Accumulate Instruction:
mma", read on 2026-11-28):

> The mandatory .aligned qualifier indicates that all threads in the warp must execute the
> same mma instruction. In conditionally executed code, a mma instruction should only be used
> if it is known that all threads in the warp evaluate the condition identically, otherwise
> behavior is undefined. The behavior of mma instruction is undefined if all threads in the
> same warp do not use the same qualifiers, or if any thread in the warp has exited.

That is WarpDRF's Condition 2 with the complete warp, and it is undefined behaviour, not a
wrong value. How the library enforces it:

| Requirement | Enforced by | Item |
|---|---|---|
| every lane executes the SAME mma instruction, in the same iteration | the participation pass: `mma_bf16` is `#[verifier::warp(primitive)]` | T3n-raw, T8n |
| no lane-dependent condition around it | the pass; a declared guard must match the warp schedule (`uniform_warp`) | T3n |
| no lane has left before it | the pass (early exits) | T4n |
| the warp has all 32 threads | precondition `warp_size == 32` (tag `complete-warp`) | T5n |
| every lane executes as many of them as the others | the warp schedule (event `WarpEv::Mma`) | T2 |

T8n is the case that only the pass can see: the even lanes execute one mma instruction and the
odd lanes another. Every lane satisfies every precondition, and with the role removed from
`mma_bf16` Verus verifies that file.

The instruction touches no memory, so it has no footprint and plays no part in Condition 1.
It advances no phase: it waits for the warp, but PTX states a memory-ordering guarantee for
`bar.warp.sync` and none for `mma`, so treating it as a warp barrier would be unsound.

A loop whose bounds depend on the warp (the warps of a block taking turns at the steps of a
row, as in `mma_rows` of the MoE kernels) may contain the mma and may not contain
`__syncthreads()`: T2 and T6n.

Not specified, on purpose: the result. `mma_bf16` has no `ensures` on the value it returns, so
a kernel can store it (through `float_as_uint`, since `Buf` cells are u32) or add it up, and
cannot use it where a proof is needed, such as an index (T7n). Nothing here says that a kernel
multiplies the right matrices: the register layout (which lane holds which elements), the
BF16 packing and the float arithmetic are not modelled. PTX itself leaves "the accumulation
order, rounding, and handling of subnormal inputs" unspecified for this form.

Only this one form of `mma.sync` is declared. Another shape or element type is another stub
with the same two preconditions.

## Clusters: the cluster barrier and distributed shared memory

Thread block clusters (compute capability 9.0) group consecutive blocks of the grid. The
blocks of a cluster can synchronise on a cluster barrier (`cluster.sync()`, PTX
`barrier.cluster.arrive` + `barrier.cluster.wait`) and can address each other's `__shared__`
arrays (distributed shared memory). The decision on 2026-11-28 was to treat the cluster
barrier as what it is, a barrier with a larger group, and to apply WarpDRF unchanged.

**The rule, with one more level.** A phase is now a triple: cluster phase = cluster barriers
executed, block phase = `__syncthreads` executed, warp phase = `__syncwarp` executed; none is
ever reset. Two accesses of distinct threads are potentially concurrent iff

| the two threads are in | and |
|---|---|
| different clusters | (always) |
| one cluster, different blocks | their cluster phases are equal |
| one block, different warps | their cluster phases and their block phases are equal |
| one warp | all three phases are equal |

Condition 1: no write conflicts with a potentially concurrent access. Condition 2: every
cluster barrier is executed by the complete cluster, as every `__syncthreads` by the complete
block and every warp primitive by the complete warp. What PTX guarantees for the barrier is
what the rule needs: when `barrier.cluster.wait` completes, the "memory accesses ...
requested, in program order, prior to the preceding barrier.cluster.arrive by all threads in
the cluster are complete and visible to the executing thread".

| What | In the library | Items |
|---|---|---|
| the barrier | `th.cluster_sync()`: `cluster(primitive)`, event `ClusterEv::Sync` of the cluster schedule `csched`, advances the cluster phase | K1, K2, K12 |
| complete cluster | the participation pass, cluster level; a guard around a cluster barrier is declared with `th.uniform_cluster(c)` and must match `csched`, whose parameter is the cluster and not the block | K6n, K6n-raw |
| Condition 1 inside a block | `race_free`, whose rule now compares cluster phases too | K2, K7n |
| Condition 1 between two blocks | `ClusterProtocol::cluster_free`: a write of one block and an access of another block to the same location are in the same cluster and in different cluster phases | K1, K7; K3n, K4n, K7n |
| a launch without clusters | every block is a cluster of its own (`cdim == 1`); `launch_grid` still asks for `GridProtocol`, where no phase helps | K2, K7g-n |
| launch | `launch_cluster(dev, k, gdim, cdim, bdim)`: the grid size is a multiple of the cluster size | K1, K7, K12 |

K4n is the mistake the extra level exists for: a `__syncthreads()` where a cluster barrier is
needed. Inside each block everything is ordered; between two blocks nothing is.

**Distributed shared memory.** `buf.read_remote(rank, i, th)` loads cell `i` of the instance
of the `__shared__` array `buf` that belongs to the block of rank `rank` of the thread's
cluster (`cluster.map_shared_rank(buf, rank)[i]`, PTX `mapa.shared::cluster` +
`ld.shared::cluster`). The contract declares these loads in a footprint of their own,
`ClusterProtocol::rd_remote`, and proves two more facts: `cluster_free` covers a block's
write of its array against another block's load of it, and `remote_free` covers a load of
the block's own instance (rank = own rank), which is the same memory as its local accesses.

Such a load has a requirement that is not about races. PTX: "The executing CTA has to make
sure that the shared memory of the peer CTA exists before communicating with it via shared
memory and the peer CTA hasn't exited before completing the shared memory operation." CUDA's
guide gives the recipe: a `cluster.sync()` before ("all thread blocks have started
executing") and one after ("no thread block exits while other thread blocks are still
accessing distributed shared memory"). The library asks for exactly that, in terms of the
cluster phase:

| Requirement of `read_remote` | Tag | Item |
|---|---|---|
| cluster phase at least 1: a cluster barrier is behind the load | `dsm-started` | K3n |
| cluster phase below `csyncs`, the number of cluster barriers that the contract promises; the promise is checked where the thread ends | `dsm-exited` | K5n, K5n-lie |
| the rank names a block of the cluster | `dsm-rank` | K8n |
| the buffer is a `__shared__` array | `dsm-shared` | K9n |
| the cell is in the footprint `rd_remote` | `conformance` | K10n |

Why the second row is enough: every thread of the cluster executes at least `csyncs` cluster
barriers, each of them together with the whole cluster. A thread in a cluster phase below
`csyncs` has not arrived at the next barrier, so no thread of the cluster has passed it, so
no block has finished.

K1 is the shape of a kernel that splits work over the blocks of a cluster and merges the
parts at the end (compute into the own array, barrier, load every block's part, barrier). It
verifies for every cluster size, a cluster of one block included. K12 does it in rounds
inside a loop whose guard is cluster-uniform.

What is left out:

* Stores into another block's array (`st.shared::cluster`) and atomics on it. Only loads.
  With stores the same two obligations would apply, and `State::quiescent` would have to
  account for writes by other blocks.
* The value of a remote load is not specified, and a global cell that another block writes
  in another cluster phase is not `quiescent`: nothing can be proved about what is read
  across a cluster barrier.
* A guard around a cluster barrier can depend on kernel arguments and the launch geometry,
  not on memory.
* One-dimensional clusters; the largest cluster a device supports is not modelled.
* The pass is stricter than the hardware barrier in one case: two different call sites of the
  cluster barrier, each reached by some blocks of the cluster, are rejected although the
  barrier would complete. It is the rule the pass applies at every level.
* The argument that the rule is sound at this level is the one for `__syncthreads`, one
  level up. It is on paper; the mechanised theorem of the WarpDRF paper covers one warp.

## Trusted base

* `gpu.rs`: 47 `external_body` items, 25 uninterpreted spec functions, and the roles it assigns.
* The crate root that `harness.py` generates and the flags `--no-cheating --no-external-by-default`.
* Verus with the participation pass, rustc, Z3. The argument for the pass is in
  `../../verus-patch/README.md`; it is on paper.

## Limits

* A `for` loop cannot contain an event: its exit depends on an iterator, which the pass does
  not treat as uniform. Use `while th.uniform_cluster(c)` / `while th.uniform_block(c)` /
  `while th.uniform_warp(c)`.
* A guard result must be used directly as a condition or bound with `let` and an initializer
  (not `let mut`, not initialized later).
* The guarantee needs the whole profile that `harness.py` sets up; see "The kernel profile"
  and "Independent review" in `../../verus-patch/README.md`.
* Device code may call only what vstd declares `opens_invariants none`: `wrapping_*`,
  `count_ones`, casts and operators are fine; `core::cmp::min`, `max`, `checked_add`,
  `saturating_add` are rejected and must be written inline.
* Not expressible / not dischargeable: a block-uniform guard that depends on memory (A09); a
  launch contract about the contents of memory (A10).
* One-dimensional blocks and grids, warp width 32; a partial last warp with full-mask
  primitives is accepted (A11); the host cannot read or write buffers. No votes, one form of
  `mma.sync`, distributed shared memory for loads only, buffers of u32 cells only (a float
  is kept as its bits, a 16-bit element in the lower half of a cell).
* No atomics, on purpose (decided 2026-11-28): they wait for a theory. WarpDRF's language and
  theorem do not cover them. A kernel cannot use one: the library offers none, and kernel
  code cannot reach memory in any other way.
* Not policed: `#[verus::internal(..)]` attributes written by hand; `#[cfg(..)]` (Verus
  verifies the configuration it is run with). `--no-verify` skips the pass together with
  verification.

## Writing a new kernel

1. Create `NAME.rs` anywhere below this directory. Start from `template/kernel_template.rs`,
   which is commented step by step and verifies. The file must begin with

   ```rust
   use crate::gpu::*;
   use vstd::prelude::*;

   verus! {
   // ...
   } // verus!
   ```
   Everything must be inside `verus! { }` or be ordinary Rust that Verus can verify: items
   outside the macro are verified too, and an item that Verus ignores is rejected.
2. `pub struct K { .. }`: one field per kernel parameter, `u32` scalars and `Buf` arrays
   (a `__shared__` array is a `Buf` field as well). `K` must be `Sync`.
3. `impl Protocol for K` (the contract):
   * `open spec fn pre(&self, l: Launch) -> bool`: facts about `l.bdim` (blockDim.x), `l.bidx`
     (blockIdx.x), `l.gdim` (gridDim.x) and the parameters: buffer lengths `self.a.len()`,
     distinct identities `self.a.id() != self.b.id()`, `self.s.shared()` for a `__shared__`
     array, no-overflow bounds. It must hold for every block of the launch.
   * `open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool`
     and `rd` with the same signature: may thread `tid` of block `l.bidx` write / read cell `i`
     of the buffer with identity `buf` while it has executed `cp` cluster barriers, `bp` block
     barriers and `wp` warp barriers? No counter is ever reset. A thread may read what it may
     write. A kernel without cluster barriers ignores `cp`.
   * optional `open spec fn csched(&self, c: Cluster) -> Seq<ClusterEv>`: the cluster events
     every thread of the cluster performs; entries `ClusterEv::Guard(b)`, `ClusterEv::Sync`.
     Its parameter has no block index (`c.gdim`, `c.bdim`, `c.cdim`, `c.cidx`).
   * optional `open spec fn bsched(&self, l: Launch) -> Seq<BlockEv>`: the block events every
     thread performs, in order; entries `BlockEv::Guard(b)`, `BlockEv::Sync`.
   * optional `open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv>`: the warp
     events every lane of warp `warp` performs; entries `WarpEv::Guard(b)`, `WarpEv::Sync`,
     `WarpEv::Shfl`, `WarpEv::ShflXor`, `WarpEv::Reduce`. Both schedules default to the
     empty sequence. For a loop use `Seq::new(len, |k: int| if .. { .. } else { .. })`.
   * optional `open spec fn operand_inv(&self, l: Launch, warp: nat, pos: nat, lane: nat, v: u32) -> bool`:
     what every lane sends to the collective at warp-schedule position `pos`.
   * `proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { }`:
     two threads of ONE block. Try the empty body first.
4. Only for a kernel that is launched on more than one block WITHOUT clusters:
   `impl GridProtocol for K` with
   `proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { }`:
   two threads of two DIFFERENT blocks may meet only on `__shared__` buffers. For cells indexed
   `blockIdx.x * blockDim.x + threadIdx.x` call `lemma_block_offset(l1.bidx, t1, l2.bidx, t2, l1.bdim)`
   (`bench/b1_drf_saxpy.rs`, `grid/gr1_shared_scratch_grid.rs`).

   Only for a kernel that is launched in clusters or loads through distributed shared memory:
   `impl ClusterProtocol for K` (`cluster/k1_cluster_gather.rs`) with
   * `open spec fn rd_remote(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, rank: nat, buf: nat, i: int) -> bool`:
     the cells that the thread loads from the array of the block of rank `rank` (`false` if
     there are none);
   * `proof fn cluster_free(..) { }` with the parameters of `grid_free`: two threads of two
     different blocks; and `proof fn remote_free(..) { }` with those of `race_free`: a local
     write and a remote load of the block's own array;
   * in `impl Protocol`, `open spec fn csyncs(&self, c: Cluster) -> nat`: how many cluster
     barriers every thread executes, if there are remote loads.
   `l.cdim` is the cluster size, `l.rank()` the block's rank, `l.cidx()` its cluster.
5. `impl Kernel for K { fn body(&self, th: &mut Thread<Self>) { .. } }`:

   | CUDA | here | effect on `th@` |
   |---|---|---|
   | `threadIdx.x`, `blockDim.x`, `blockIdx.x`, `gridDim.x` | `th.thread_idx()`, `th.block_dim()`, `th.block_idx()`, `th.grid_dim()` | none |
   | `a[i]` (read), `a[i] = v` | `self.a.read(i, th)`, `self.a.write(i, v, th)` with `i: u32` | none |
   | `cluster.block_rank()`, `cluster.dim_blocks().x` | `th.cluster_rank()`, `th.cluster_dim()` | none |
   | `cluster.map_shared_rank(a, rank)[i]` (read) | `self.a.read_remote(rank, i, th)` | none; between two cluster barriers only |
   | `cluster.sync()` | `th.cluster_sync()` | `cphase + 1`, `cpc + 1` |
   | `__syncthreads()` | `th.sync_threads()` | `bphase + 1`, `bpc + 1` |
   | `__syncwarp()` | `th.sync_warp()` | `wphase + 1`, `wpc + 1` |
   | `__shfl_sync(full, v, lane)` | `th.shfl(v, lane)` | `wpc + 1` |
   | `__shfl_xor_sync(full, v, m)` | `th.shfl_xor(v, m)` | `wpc + 1` |
   | `warp_reduce_sum(v)` | `th.reduce_sum(v)` | `wpc + 1` |
   | `mma_bf16(c, a0, a1, a2, a3, b0, b1)` (inline `mma.sync`) | `c = th.mma_bf16(c, [a0, a1, a2, a3], [b0, b1])` | `wpc + 1`; needs a complete warp |
   | `__float_as_uint(x)`, `__uint_as_float(u)` | `float_as_uint(x)`, `uint_as_float(u)` | none |
   | branch/loop that contains `cluster.sync()` | `if / while th.uniform_cluster(c)` | `cpc + 1` per evaluation |
   | branch/loop that contains `__syncthreads` | `if / while th.uniform_block(c)` | `bpc + 1` per evaluation |
   | branch/loop that contains warp primitives only | `if / while th.uniform_warp(c)` | `wpc + 1` per evaluation |

   Branches and loops that only access memory stay plain Rust. A `while` loop evaluates its
   guard once more than it iterates; the schedule must contain that last `Guard(false)`.
   Put `#[verifier::loop_isolation(false)]` on `body`; give each loop a `decreases` and each
   loop with events the invariant
   `th@ == (State { cphase: .., bphase: .., wphase: .., cpc: .., bpc: .., wpc: .., ..old(th)@ })`
   (list only the fields that change). Arithmetic is checked for overflow; use `wrapping_add` etc. for data.

   The body is DEVICE code (`opens_invariants none`, inherited from the trait):
   * it may call the thread and buffer operations above, operators, casts, the `wrapping_*`
     and bit-count methods, and your own helpers that are declared `opens_invariants none`
     (one clause after `ensures`, see `extra/x8_helper_function.rs`); Verus rejects every other
     call, e.g. `Device::new`, `launch`, locks, `core::cmp::min`, `checked_add`
     ("callee may open invariants that caller cannot");
   * a helper that performs events takes `th: &mut Thread<K>`, is marked
     `#[verifier::block(convergent)]` (or `#[verifier::warp(convergent)]` if it performs warp
     events only and may be called by one warp at a time), and needs a contract in terms of
     `old(th)@.block_ev(..)` / `old(th)@.warp_ev(..)`;
   * a trait method that performs events declares that role on the method IN THE TRAIT;
     closures, function values and calls through `dyn` cannot perform events (the
     participation pass rejects them);
   * no `#[verifier::external]` on code the body can reach, no
     `#[verifier::exec_allows_no_decreases_clause]`, no `#[verifier::assume_termination]`
     (participation pass); no `unsafe`, `assume`, `admit`, `external_body`,
     `assume_specification`, `#[verus::trusted]` (rustc, Verus).
6. Add a host function without preconditions:

   ```rust
   let mut dev = Device::new();
   let a = dev.alloc(len);            // global buffer
   let s = dev.alloc_shared(len);     // __shared__ array: one instance per block
   let k = K { .. };
   launch(&mut dev, &k, bdim);              // k<<<1, bdim>>>
   launch_grid(&mut dev, &k, gdim, bdim);   // k<<<gdim, bdim>>>, needs impl GridProtocol
   launch_cluster(&mut dev, &k, gdim, cdim, bdim);   // the same with __cluster_dims__(cdim, 1, 1), needs impl ClusterProtocol
   ```
   All buffers the footprints mention must come from `dev`.
7. Check it:

   ```
   python3 check.py ID verifies path/to/NAME.rs --verbose
   python3 harness.py path/to/NAME.rs --multiple-errors 10 --expand-errors      # Verus alone
   ```
8. For a kernel that must be rejected, mark the line Verus has to blame with a trailing
   `//~ ERROR[tag]` (`//~ ERROR?[tag]` for a follow-on error that may or may not be reported)
   and run `python3 check.py ID rejected NAME.rs`. Mark the call for a failed
   precondition and the `fn` line for a failed postcondition (`race_free`, `grid_free`, the
   schedule-exhausted conditions of `body`). Tags: `race-free`, `grid-race-free`,
   `cluster-race-free`, `conformance`, `bounds`, `participation`, `complete-warp`,
   `barrier-uniformity`, `cluster-uniformity`, `dsm-started`, `dsm-exited`, `dsm-rank`,
   `dsm-shared`, `operand-inv`,
   `launch-contract`, `launch-buffers`, `launch`, `device-code`, `pass` (an error of the
   participation pass; it is reported at the call of the primitive), or `msg:TEXT` (any
   Verus/rustc error whose message contains TEXT). Errors of the pass are reported before
   anything is sent to the solver, so an item cannot require both kinds at once.
   Add a line `ID expected path` to `items.txt` to include the item in `./run.sh`.

## Proof patterns that were needed

| Situation | What to write | Example |
|---|---|---|
| loop with events | invariant `th@ == (State { .., ..old(th)@ })`, schedule as `Seq::new` | `bench/b3_drf_cav21.rs` |
| guard uniform through launch facts | hint that `blockDim.x * blockIdx.x` is a multiple of 32 | `bench/b7u_aligned_guard.rs` |
| grid launch, cells indexed by `blockIdx*blockDim + threadIdx` | `lemma_block_offset` in `grid_free` | `bench/b1_drf_saxpy.rs` |
| grid launch with a `__shared__` array | `self.s.shared()` in `pre`, `dev.alloc_shared` in the host | `grid/gr1_shared_scratch_grid.rs` |
| `i += blockDim` loops | `lemma_small_mod`, `lemma_mod_add_multiples_vanish` | `stretch/s2_strided_ownership.rs` |
| product of two symbolic values in an index | a nonlinear lemma `a < b ==> a*s + s <= b*s` | `extra/x9_row_ownership_symbolic_stride.rs` |
| guard that depends on memory | the cell must be quiescent: nobody of the block writes it concurrently, and if it is global nobody of another block writes it at all (`l.gdim == 1`, or a `__shared__` cell, or a read-only cell); schedule uses `l.run.stable(..)` | `stretch/s4_fig4_memory_guard.rs`, `grid/gr2_fig4_shared_cell_grid.rs`, `grid/gr3_global_readonly_guard_grid.rs` |
| index that depends on a loaded value / a reduction | footprint uses `l.run.stable(..)` / `reduce_result(..)` | `extra/x6_read_congruence.rs`, `extra/x10_reduce_result_index.rs` |
| what the other lanes send to a collective | `operand_inv` | `stretch/s1_butterfly_reduction.rs` |
| data-dependent trip count | schedule defined from `reduce_result` | `extra/x11_reduction_controlled_loop.rs` |
| helper function called by the body | `opens_invariants none` on the helper, and `#[verifier::block(convergent)]` if it performs events | `extra/x8_helper_function.rs` |
| blocks of a cluster exchanging data | writes before a cluster barrier, loads after it, a second barrier at the end; footprints in terms of `cp` | `cluster/k1_cluster_gather.rs`, `cluster/k12_rounds.rs` |

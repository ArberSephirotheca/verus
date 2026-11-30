# Verus for GPU

GPU kernels and the host code that launches them, written and verified together in Verus.

```rust
kernel fn saxpy(n: u32, a: u32, x: &Buf, y: &Buf)
    requires
        n <= x.len(),
        n <= y.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    if i < n {
        y[i] = a.wrapping_mul(x[i]).wrapping_add(y[i]);
    }
}
```

Verus proves that the kernel has no data race and that every thread takes part in every
barrier (the WarpDRF contract), that every access is in bounds, and that every launch in the
host code meets the kernel's `requires`. The kernel author writes no footprint, schedule or
race proof: they are inferred by a port of faial-subgroup and then checked by Verus.

| Read | For |
|---|---|
| `DESIGN.md` | what the pieces are, what is trusted, the rules that must keep holding |
| `rfcs/` | the decisions and their reasons |
| `AGENTS.md` | how to work on this tree: rules, commands, how to add a case |
| `tests/kernels/CAPABILITIES.md` | what the kernel syntax supports today |
| `tests/kernels/DISAGREEMENTS.md` | where the port and the original faial-subgroup differ |
| `tests/kernels/BENCHMARK.md` | the paper's benchmark, item by item, in the kernel syntax |
| `examples/engine_slice.rs` | host code and two kernels, verified in one run |
| `notes/` | background: fact sheets written before the code (the two papers, faial-subgroup, Verus's internals, other verifiers) |

Try it:

```
cd source && source ../tools/activate && vargo build --release && cargo build --release -p verus_gpu_kernel
cd .. && gpu/ci/fast.sh
python3 gpu/tools/harness.py gpu/tests/kernels/grid/saxpy.rs
source/target-verus/release/gpu-kernel expand gpu/tests/kernels/barrier/cav21.rs | less
```

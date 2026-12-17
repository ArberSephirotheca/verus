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

`x` lists the commands of this tree:

```
gpu/x build                                    # Verus with the kernel syntax, and the gpu-kernel tool
gpu/x fast                                     # every check of the fast tier
gpu/x check KG1                                # one case, with the reasons
gpu/x gate scale gpu/ops/scale_grid.rs         # whether an implementation meets a specification
gpu/x unnoticed gpu/tests/unnoticed/first_word.rs          # wrong versions of a program that its proof accepts
gpu/x run gpu/tests/kernels/contents/gather.rs --trace     # verify a program, build it, run it on the device
gpu/x expand gpu/tests/kernels/barrier/cav21.rs | less
```

`examples/engine_slice.rs` has host code and two kernels verified in one run, with what they
leave in every cell of the result. `spec/` holds
what is asked of an operator or a layer, as a trait with a contract, and `ops/` the kernels
and host code that meet it; the author of an implementation does not write what is asked.
`ASSUMPTIONS.md` says what is trusted, `gpu/x capabilities` what a kernel cannot contain
yet, and `tests/kernels/DISAGREEMENTS.md` where the port and the original faial-subgroup
differ.

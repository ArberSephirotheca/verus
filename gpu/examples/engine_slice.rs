// A slice of an engine: host code and the kernels it launches, verified in one run.
//
// The host owns two tensors on the device and runs a number of steps. Each step launches two
// kernels; the launch shape of each is computed from the tensor's size. Verus proves
//   - for the kernels: no data race in a block or between blocks, complete participation in
//     the barrier, every access in bounds, no arithmetic overflow, for EVERY launch that meets
//     their contract;
//   - for the host: that every launch it issues meets the contract of the kernel it launches
//     (sizes, launch shape, distinct global buffers), in every iteration.
// Nothing is said about values: the kernels have no postcondition yet.
//
// Check it with:  python3 gpu/tools/harness.py gpu/examples/engine_slice.rs
use crate::gpu::*;
use vstd::prelude::*;

verus! {

/// `y[i] = a * x[i] + y[i]` for all `i < n`, as a grid-stride loop: any grid of any block
/// size covers any `n`.
kernel fn axpy(n: u32, a: u32, x: &Buf, y: &Buf)
    requires
        n <= x.len(),
        n <= y.len(),
        grid_dim() * block_dim() <= u32::MAX,
        block_idx() * block_dim() + block_dim() <= grid_dim() * block_dim(),
{
    for i in (block_idx() * block_dim() + thread_idx()..n).step_by(block_dim() * grid_dim()) {
        y[i] = a.wrapping_mul(x[i]).wrapping_add(y[i]);
    }
}

/// Every block reverses its own slice of `x`, through a copy in shared memory: all threads
/// copy in, wait at the barrier, and copy out in the opposite order.
kernel fn reverse_blocks(x: &Buf)
    requires
        block_dim() <= 1024,
        block_idx() * block_dim() + block_dim() <= x.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let tile = shared_buf(1024);
    let base = block_idx() * block_dim();
    tile[thread_idx()] = x[base + thread_idx()];
    sync_threads();
    x[base + thread_idx()] = tile[block_dim() - 1 - thread_idx()];
}

/// The host side of one model step sequence. `n` is the length of both tensors.
pub fn forward(dev: &mut Device, x: &Buf, y: &Buf, n: u32, steps: u32)
    requires
        old(dev).allocated().contains(x.id()),
        old(dev).allocated().contains(y.id()),
        x.id() != y.id(),
        !x.shared(),
        !y.shared(),
        n == x.len(),
        n == y.len(),
        0 < n <= 0xffff_ff00,
    ensures
        final(dev).allocated().contains(x.id()),
        final(dev).allocated().contains(y.id()),
{
    let block: u32 = 256;
    // enough blocks to cover n, for the kernel that takes any shape
    let grid: u32 = (n - 1) / block + 1;
    let mut step: u32 = 0;
    while step < steps
        invariant
            dev.allocated().contains(x.id()),
            dev.allocated().contains(y.id()),
            x.id() != y.id(),
            !x.shared(),
            !y.shared(),
            n == x.len(),
            n == y.len(),
            0 < n <= 0xffff_ff00,
            block == 256,
            grid == (n - 1) / 256 + 1,
        decreases steps - step,
    {
        axpy::launch(dev, grid, block, n, 3, x, y);
        // the second kernel works on whole blocks only: the host must check before it launches
        if n % block == 0 {
            reverse_blocks::launch(dev, n / block, block, y);
        }
        step = step + 1;
    }
}

pub fn run() {
    let mut dev = Device::new();
    let x = dev.alloc(4096);
    let y = dev.alloc(4096);
    forward(&mut dev, &x, &y, 4096, 3);
}

} // verus!

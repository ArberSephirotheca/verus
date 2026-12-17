// A slice of an engine: host code and the kernels it launches, verified in one run.
//
// The host owns two tensors on the device and runs a number of steps. Each step launches two
// kernels; the launch shape of each is computed from the tensor's size. Verus proves
//   - for the kernels: no data race in a block or between blocks, complete participation in
//     the barrier, every access in bounds, no arithmetic overflow, for EVERY launch that meets
//     their contract;
//   - for the host: that every launch it issues meets the contract of the kernel it launches
//     (sizes, launch shape, distinct global buffers), in every iteration;
//   - for the result: that `forward` leaves in every cell of `y` what `stepped` says, for every
//     length up to 2^32 - 256 and every number of steps, and every other buffer as it was.
// What a launch leaves is not written by hand: `axpy::launch` and `reverse_blocks::launch` say
// what each thread stored, and the host names the thread that stored a cell.
//
//   gpu/x step example                                whether it verifies
//   gpu/x unnoticed gpu/examples/engine_slice.rs      whether a wrong value would be noticed
//   gpu/x run gpu/examples/engine_slice.rs            run `host` on this machine's device
use crate::gpu::*;
use vstd::prelude::*;

verus! {

/// `y[i] = a * x[i] + y[i]` for all `i < n`, one thread for each cell. The last block may have
/// threads to spare.
kernel fn axpy(n: u32, a: u32, x: &Buf, y: &Buf)
    requires
        n <= x.len(),
        n <= y.len(),
        grid_dim() * block_dim() <= u32::MAX,
        block_idx() * block_dim() + block_dim() <= grid_dim() * block_dim(),
{
    let i = block_idx() * block_dim() + thread_idx();
    if i < n {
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

/// What a buffer of the device holds.
pub open spec fn held(dev: Device, b: &Buf) -> Seq<u32> {
    Seq::new(b.len() as nat, |i: int| dev.mem(b.id(), i))
}

/// Every buffer is still there, and every one but `y` holds what it held.
pub open spec fn only_changed(y: &Buf, before: Device, after: Device) -> bool {
    &&& forall|b: nat| before.allocated().contains(b) ==> #[trigger] after.allocated().contains(b)
    &&& forall|b: nat, i: int|
        before.allocated().contains(b) && !is_shared(b) && b != y.id() ==> #[trigger] after.mem(b, i) == before.mem(b, i)
}

/// What `axpy` is for.
pub open spec fn added(a: u32, x: Seq<u32>, y: Seq<u32>) -> Seq<u32> {
    Seq::new(y.len(), |i: int| a.wrapping_mul(x[i]).wrapping_add(y[i]))
}

/// What `reverse_blocks` is for, with blocks of 256.
pub open spec fn reversed(y: Seq<u32>) -> Seq<u32> {
    Seq::new(y.len(), |i: int| y[i / 256 * 256 + 255 - i % 256])
}

/// What `y` holds after `steps` steps. Only a tensor of whole blocks is reversed.
pub open spec fn stepped(x: Seq<u32>, y: Seq<u32>, steps: nat) -> Seq<u32>
    decreases steps,
{
    if steps == 0 {
        y
    } else {
        let sum = added(3, x, stepped(x, y, (steps - 1) as nat));
        if y.len() % 256 == 0 { reversed(sum) } else { sum }
    }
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
        held(*final(dev), y) == stepped(held(*old(dev), x), held(*old(dev), y), steps as nat),
        only_changed(y, *old(dev), *final(dev)),
{
    let ghost before = *dev;
    let block: u32 = 256;
    // enough blocks to cover n
    let grid: u32 = (n - 1) / block + 1;
    let mut step: u32 = 0;
    assert(held(*dev, y) =~= stepped(held(before, x), held(before, y), 0));
    while step < steps
        invariant
            step <= steps,
            before.allocated().contains(x.id()),
            before.allocated().contains(y.id()),
            x.id() != y.id(),
            !x.shared(),
            !y.shared(),
            n == x.len(),
            n == y.len(),
            0 < n <= 0xffff_ff00,
            block == 256,
            grid == (n - 1) / 256 + 1,
            held(*dev, y) == stepped(held(before, x), held(before, y), step as nat),
            only_changed(y, before, *dev),
        decreases steps - step,
    {
        let ghost start = *dev;
        axpy::launch(dev, grid, block, n, 3, x, y);
        let ghost sum = added(3, held(before, x), held(start, y));
        assert forall|i: int| 0 <= i < n implies #[trigger] dev.mem(y.id(), i) == sum[i] by {
            assert(axpy::y_cell((i / 256) as nat, (i % 256) as nat));
        }
        assert(held(*dev, y) =~= sum);
        // the second kernel works on whole blocks only: the host must check before it launches
        if n % block == 0 {
            reverse_blocks::launch(dev, n / block, block, y);
            assert forall|i: int| 0 <= i < n implies #[trigger] dev.mem(y.id(), i) == reversed(sum)[i] by {
                assert(reverse_blocks::x_cell((i / 256) as nat, (i % 256) as nat));
            }
            assert(held(*dev, y) =~= reversed(sum));
        }
        step = step + 1;
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4096);
    let y = dev.alloc(4096);
    dev.upload(&x, 0, 5);
    dev.upload(&x, 255, 7);
    dev.upload(&y, 0, 100);
    dev.upload(&y, 255, 200);
    let ghost before = dev;
    forward(&mut dev, &x, &y, 4096, 3);
    let first = dev.download(&y, 0);
    proof {
        reveal_with_fuel(stepped, 4);
        assert(first == stepped(held(before, &x), held(before, &y), 3)[0]);
    }
    // cells 0 and 255 change places in every step: 200 + 3 * (7 + 5 + 7)
    assert(first == 257);
}

} // verus!

// The kernel works on whole blocks. The host launches it on a tensor whose length it has not
// checked to be a multiple of the block size.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn per_block(x: &Buf)
    requires
        block_idx() * block_dim() + block_dim() <= x.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    x[block_idx() * block_dim() + thread_idx()] = thread_idx();
}

pub fn host(dev: &mut Device, x: &Buf, n: u32)
    requires
        old(dev).allocated().contains(x.id()),
        !x.shared(),
        n == x.len(),
        0 < n <= 0xffff_ff00,
{
    // (n - 1) / 256 + 1 blocks cover n cells, and may reach past them
    per_block::launch(dev, (n - 1) / 256 + 1, 256, x); //~ ERROR[msg:launch of `per_block`: the kernel requires `block_idx() * block_dim() + block_dim() <=]
}

} // verus!

// One thread of a block stores. A wrong value "from the last thread" would change nothing, and is not
// held against the proof; the cell of every block is claimed.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn first_of_block(x: &Buf, o: &Buf)
    requires
        block_dim() == 32,
        grid_dim() == 4,
        x.len() == 128,
        o.len() == 4,
{
    let part = shared_buf(32);
    part[thread_idx()] = x[block_idx() * 32 + thread_idx()];
    sync_threads();
    if thread_idx() == 0 {
        o[block_idx()] = part[31];
    }
}

pub fn last_words(dev: &mut Device, x: &Buf, o: &Buf)
    requires
        old(dev).allocated().contains(x.id()),
        old(dev).allocated().contains(o.id()),
        !x.shared(),
        !o.shared(),
        x.id() != o.id(),
        x.len() == 128,
        o.len() == 4,
    ensures
        forall|b: int| 0 <= b < 4 ==> #[trigger] final(dev).mem(o.id(), b) == old(dev).mem(x.id(), b * 32 + 31),
{
    let ghost before = *dev;
    first_of_block::launch(dev, 4, 32, x, o);
    assert forall|b: int| 0 <= b < 4 implies #[trigger] dev.mem(o.id(), b) == before.mem(x.id(), b * 32 + 31) by {
        assert(first_of_block::o_cell(b as nat, 0));
    }
}

} // verus!

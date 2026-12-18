// A host that has its input in a `Vec` and takes it out with `v[i]`, as the host of an engine
// has its prompts. Verus has a call of its own for `v[i]` on a `Vec`, which names no
// implementation of a trait; the check that all code a kernel can reach is verified code
// lets that call pass. A `Vec` needs `std`, which the device does not have, so this host is a
// file of its own. It uploads four tokens from the vector, launches, and reads one back; a
// row of a vector of vectors is indexed the same way.
use crate::gpu::*;
use crate::kernel::*;
use vstd::prelude::*;

verus! {

/// Uploads the four tokens, runs the kernel, and returns what it left of the third.
pub fn third(dev: &mut Device, x: &Buf, toks: &Vec<u32>) -> (r: u32)
    requires
        old(dev).allocated().contains(x.id()),
        !x.shared(),
        x.len() == 4,
        toks.len() == 4,
    ensures
        r == toks[2].wrapping_add(1),
{
    let mut i: u32 = 0;
    while i < 4
        invariant
            i <= 4,
            dev.allocated().contains(x.id()),
            !x.shared(),
            x.len() == 4,
            toks.len() == 4,
            forall|k: int| 0 <= k < i ==> #[trigger] dev.mem(x.id(), k) == toks[k],
        decreases 4 - i,
    {
        dev.upload(x, i, toks[i as usize]);
        i += 1;
    }
    bump::launch(dev, 1, 4, x);
    assert(bump::x_cell(0, 2));
    dev.download(x, 2)
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let mut toks: Vec<u32> = Vec::new();
    toks.push(5);
    toks.push(6);
    toks.push(7);
    toks.push(8);
    let r = third(&mut dev, &x, &toks);
    assert(r == 8);
    let mut rows: Vec<Vec<u32>> = Vec::new();
    rows.push(toks);
    let first = rows[0][1];
    assert(first == 6);
}

} // verus!

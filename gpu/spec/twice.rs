//! SPECIFICATION. `y[i] = w[i] * (w[i] * x[i])` for the first `n` cells: the operator of
//! `gpu/spec/scale.rs` twice, with a buffer `t` for the products in between.
use crate::gpu::*;
use crate::host::*;
use crate::spec::scale::wmul;
use vstd::prelude::*;

verus! {

/// What the layer is given: four distinct global buffers of this device with room for `n`
/// cells.
pub open spec fn fits(dev: Device, w: &Buf, x: &Buf, t: &Buf, y: &Buf, n: u32) -> bool {
    &&& dev.allocated().contains(w.id()) && dev.allocated().contains(x.id())
    &&& dev.allocated().contains(t.id()) && dev.allocated().contains(y.id())
    &&& !w.shared() && !x.shared() && !t.shared() && !y.shared()
    &&& w.id() != x.id() && w.id() != t.id() && w.id() != y.id()
    &&& x.id() != t.id() && x.id() != y.id() && t.id() != y.id()
    &&& n <= w.len() && n <= x.len() && n <= t.len() && n <= y.len()
    &&& n <= 0xffff_ff00
}

pub trait Twice {
    fn run(dev: &mut Device, w: &Buf, x: &Buf, t: &Buf, y: &Buf, n: u32)
        requires
            fits(*old(dev), w, x, t, y, n),
        ensures
            forall|i: int|
                0 <= i < n ==> #[trigger] final(dev).mem(y.id(), i) == wmul(
                    old(dev).mem(w.id(), i),
                    wmul(old(dev).mem(w.id(), i), old(dev).mem(x.id(), i)),
                ),
            forall|i: int| n <= i ==> #[trigger] final(dev).mem(y.id(), i) == old(dev).mem(y.id(), i),
            only_changed(*old(dev), *final(dev), set![t.id(), y.id()]),
    ;
}

/// The client. A host that knows the layer by this specification alone.
pub fn client<T: Twice>() {
    let mut dev = Device::new();
    let w = dev.alloc(8);
    let x = dev.alloc(8);
    let t = dev.alloc(8);
    let y = dev.alloc(8);
    dev.upload(&w, 1, 2);
    dev.upload(&x, 1, 3);
    T::run(&mut dev, &w, &x, &t, &y, 4);
    let out = dev.download(&y, 1);
    assert(out == 12);
    let weight = dev.download(&w, 1);
    assert(weight == 2);
    let input = dev.download(&x, 1);
    assert(input == 3);
}

} // verus!

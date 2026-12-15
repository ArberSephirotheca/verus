//! SPECIFICATION. `y[i] = w[i] * x[i]` for the first `n` cells, as the device multiplies
//! 32-bit words (the product modulo 2^32).
use crate::gpu::*;
use crate::host::*;
use vstd::prelude::*;

verus! {

pub open spec fn wmul(a: u32, b: u32) -> u32 {
    a.wrapping_mul(b)
}

/// What the operator is given: three distinct global buffers of this device with room for
/// `n` cells.
pub open spec fn fits(dev: Device, w: &Buf, x: &Buf, y: &Buf, n: u32) -> bool {
    &&& dev.allocated().contains(w.id()) && dev.allocated().contains(x.id()) && dev.allocated().contains(y.id())
    &&& !w.shared() && !x.shared() && !y.shared()
    &&& w.id() != x.id() && w.id() != y.id() && x.id() != y.id()
    &&& n <= w.len() && n <= x.len() && n <= y.len()
    &&& n <= 0xffff_ff00
}

pub trait Scale {
    fn run(dev: &mut Device, w: &Buf, x: &Buf, y: &Buf, n: u32)
        requires
            fits(*old(dev), w, x, y, n),
        ensures
            forall|i: int|
                0 <= i < n ==> #[trigger] final(dev).mem(y.id(), i) == wmul(old(dev).mem(w.id(), i), old(dev).mem(x.id(), i)),
            forall|i: int| n <= i ==> #[trigger] final(dev).mem(y.id(), i) == old(dev).mem(y.id(), i),
            only_changed(*old(dev), *final(dev), set![y.id()]),
    ;
}

/// The client. A host that knows the operator by this specification alone: it fills the
/// buffers, runs the operator, and reads back a product, a cell of `y` beyond `n` and a cell
/// of a buffer that the operator was not given.
pub fn client<T: Scale>() {
    let mut dev = Device::new();
    let w = dev.alloc(8);
    let x = dev.alloc(8);
    let y = dev.alloc(8);
    let other = dev.alloc(8);
    dev.upload(&w, 1, 2);
    dev.upload(&x, 1, 3);
    dev.upload(&y, 6, 9);
    dev.upload(&other, 0, 11);
    T::run(&mut dev, &w, &x, &y, 4);
    let product = dev.download(&y, 1);
    assert(product == 6);
    let beyond = dev.download(&y, 6);
    assert(beyond == 9);
    let kept = dev.download(&other, 0);
    assert(kept == 11);
}

} // verus!

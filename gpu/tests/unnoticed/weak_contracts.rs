//! Contracts that say too little, or too much: one trait for each answer of `gpu/x unnoticed` that the
//! specifications of gpu/spec do not give.
use crate::gpu::*;
use crate::host::*;
use vstd::prelude::*;

verus! {

pub open spec fn fits(dev: Device, x: &Buf, y: &Buf, n: u32) -> bool {
    &&& dev.allocated().contains(x.id()) && dev.allocated().contains(y.id())
    &&& !x.shared() && !y.shared() && x.id() != y.id()
    &&& 1 <= n <= x.len() && n <= y.len()
}

/// Every cell of the output, and not a word about `x`, about the rest of `y` or about other buffers.
pub trait NothingIsKept {
    fn run(dev: &mut Device, x: &Buf, y: &Buf, n: u32)
        requires
            fits(*old(dev), x, y, n),
        ensures
            forall|i: int| 0 <= i < n ==> #[trigger] final(dev).mem(y.id(), i) == old(dev).mem(x.id(), i),
    ;
}

/// A bound where a value is meant: the cells are neither fixed nor open.
pub trait OnlyABound {
    fn run(dev: &mut Device, x: &Buf, y: &Buf, n: u32)
        requires
            fits(*old(dev), x, y, n),
        ensures
            forall|i: int| 0 <= i < y.len() ==> #[trigger] final(dev).mem(y.id(), i) <= 10,
            only_changed(*old(dev), *final(dev), set![y.id()]),
    ;
}

/// The first cell alone, and a result of the host function that nothing is said about.
pub trait TheFirstCell {
    fn run(dev: &mut Device, x: &Buf, y: &Buf, n: u32) -> (best: u32)
        requires
            fits(*old(dev), x, y, n),
        ensures
            final(dev).mem(y.id(), 0) == old(dev).mem(x.id(), 0),
            only_changed(*old(dev), *final(dev), set![y.id()]),
    ;
}

/// Rows of `m` cells: what is said ends at a product.
pub trait Rows {
    fn run(dev: &mut Device, x: &Buf, y: &Buf, n: u32, m: u32) -> (cells: u32)
        requires
            fits(*old(dev), x, y, n),
            n * m <= y.len(),
        ensures
            forall|i: int| 0 <= i < n * m ==> #[trigger] final(dev).mem(y.id(), i) == 7,
            only_changed(*old(dev), *final(dev), set![y.id()]),
            cells == n * m,
    ;
}

/// Two clauses that cannot both hold.
pub trait NoResult {
    fn run(dev: &mut Device, x: &Buf, y: &Buf, n: u32)
        requires
            fits(*old(dev), x, y, n),
        ensures
            forall|i: int| 0 <= i < n ==> #[trigger] final(dev).mem(y.id(), i) == 1,
            final(dev).mem(y.id(), 0) == 2,
    ;
}

/// A `requires` that no host can establish.
pub trait NoCall {
    fn run(dev: &mut Device, x: &Buf, y: &Buf, n: u32)
        requires
            fits(*old(dev), x, y, n),
            n > x.len(),
        ensures
            forall|i: int| 0 <= i < n ==> #[trigger] final(dev).mem(y.id(), i) == 1,
            only_changed(*old(dev), *final(dev), set![y.id()]),
    ;
}

} // verus!

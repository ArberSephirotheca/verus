// REJECTED against `gpu/spec/twice.rs`. The layer runs the operator once, into `y`: one factor
// is missing from every element.
use crate::gpu::*;
use crate::host::*;
use crate::spec::scale::Scale;
use crate::spec::twice::Twice;
use vstd::prelude::*;

#[path = "scale_grid.rs"]
mod scale_grid;

verus! {

pub struct By<S>(core::marker::PhantomData<S>);

impl<S: Scale> Twice for By<S> {
    fn run(dev: &mut Device, w: &Buf, x: &Buf, t: &Buf, y: &Buf, n: u32) { //~ ERROR[postcondition]
        S::run(dev, w, x, y, n);
    }
}

pub type Impl = By<scale_grid::Impl>;

} // verus!

// An implementation of `gpu/spec/twice.rs` by ANY implementation of `gpu/spec/scale.rs`. The layer
// launches no kernel of its own: it runs the operator twice, and what it shows it shows from
// the operator's specification. Verus checks it once, for every operator that passes the
// gate of `scale`; the last line picks the one this engine uses.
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
    fn run(dev: &mut Device, w: &Buf, x: &Buf, t: &Buf, y: &Buf, n: u32) {
        S::run(dev, w, x, t, n);
        S::run(dev, w, t, y, n);
    }
}

pub type Impl = By<scale_grid::Impl>;

} // verus!

use vstd::prelude::*;

// a trait that Verus does not know (declared outside `verus!`)
pub trait Ext {}
impl Ext for u32 {}

verus! {

#[verifier::warp(primitive)]
#[verifier::external_body]
pub fn sync_warp() { unimplemented!() }

#[verifier::external_body]
pub fn tid() -> u32 { unimplemented!() }

pub trait Kernel {
    #[verifier::block(convergent)]
    fn body(&self);
}

pub struct W<T> { pub x: T }

// An unchecked implementation of the convergent method. Its bound mentions the unknown
// trait, so Verus does not record this impl at all.
#[verifier::external]
impl<T: Ext> Kernel for W<T> {
    fn body(&self) {
        if tid() < 16 {
            sync_warp();
        } else {
            sync_warp();
        }
    }
}

#[verifier::block(convergent)]
fn run<T: Kernel>(k: &T) {
    k.body();
}

#[verifier::block(convergent)]
fn go(w: &W<u32>) {
    run(w);
}

} // verus!

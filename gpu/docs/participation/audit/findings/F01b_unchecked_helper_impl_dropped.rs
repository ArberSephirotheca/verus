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

pub trait Helper {
    fn help(&self);
}

pub struct W<T> { pub x: T }

// unchecked impl whose bound mentions the unknown trait
#[verifier::external]
impl<T: Ext> Helper for W<T> {
    fn help(&self) {
        if tid() < 16 { sync_warp(); }
    }
}

fn relay<T: Helper>(t: &T) {
    t.help();
}

#[verifier::block(convergent)]
fn k(w: &W<u32>) {
    relay(w);
}

} // verus!

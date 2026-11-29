use vstd::prelude::*;

verus! {

#[verifier::warp(primitive)]
#[verifier::external_body]
pub fn sync_warp() { unimplemented!() }

#[verifier::external_body]
pub fn tid() -> u32 { unimplemented!() }

pub trait Helper {
    fn help(&self);
}

// convergent and generic: calls whatever implementation it is instantiated with
#[verifier::block(convergent)]
pub fn run<T: Helper>(t: &T) {
    t.help();
}

} // verus!

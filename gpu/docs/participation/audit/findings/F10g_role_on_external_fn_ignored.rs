use vstd::prelude::*;

// The real device function, outside `verus!`, carries the role ...
#[verifier::warp(primitive)]
pub fn real_sync() { }

verus! {

#[verifier::external_body]
pub fn tid() -> u32 { unimplemented!() }

// ... and its specification is given separately, without the role.
pub assume_specification[ real_sync ]();

#[verifier::block(convergent)]
fn k() {
    if tid() < 16 {
        real_sync();
    }
}

} // verus!

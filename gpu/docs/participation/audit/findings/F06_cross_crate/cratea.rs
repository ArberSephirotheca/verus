use vstd::prelude::*;

verus! {

#[verifier::warp(primitive)]
#[verifier::external_body]
pub fn sync_warp() { unimplemented!() }

#[verifier::external_body]
pub fn tid() -> u32 { unimplemented!() }

#[verifier::exec_allows_no_decreases_clause]
pub fn spin(t: u32) {
    // lanes 0..15 never leave this loop
    while t < 16 {
    }
}

// no role, and no convergent function in this crate reaches it
pub fn helper(t: u32) {
    spin(t);
}

} // verus!

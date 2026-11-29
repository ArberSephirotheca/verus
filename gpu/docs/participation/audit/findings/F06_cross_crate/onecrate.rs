use vstd::prelude::*;

verus! {

#[verifier::warp(primitive)]
#[verifier::external_body]
pub fn sync_warp() { unimplemented!() }

#[verifier::external_body]
pub fn tid() -> u32 { unimplemented!() }

#[verifier::exec_allows_no_decreases_clause]
pub fn spin(t: u32) {
    while t < 16 {
    }
}

pub fn helper(t: u32) {
    spin(t);
}

#[verifier::block(convergent)]
pub fn k() {
    helper(tid());
    sync_warp();
}

} // verus!

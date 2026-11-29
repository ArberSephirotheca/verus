use vstd::prelude::*;
verus! {
#[verifier::warp(primitive)]
#[verifier::external_body]
pub fn shfl(x: u32) -> u32 { unimplemented!() }

#[verifier::warp(primitive)]
#[verifier::external_body]
pub fn sync_warp() { unimplemented!() }

#[verifier::block(primitive)]
#[verifier::external_body]
pub fn sync_threads() { unimplemented!() }

#[verifier::warp(uniform)]
#[verifier::external_body]
pub fn warp_uniform(c: bool) -> (r: bool) ensures r == c { unimplemented!() }

#[verifier::block(uniform)]
#[verifier::external_body]
pub fn block_uniform(c: bool) -> (r: bool) ensures r == c { unimplemented!() }

#[verifier::warp(primitive, uniform)]
#[verifier::external_body]
pub fn warp_guard(c: bool) -> (r: bool) ensures r == c { unimplemented!() }

#[verifier::block(primitive, uniform)]
#[verifier::external_body]
pub fn block_guard(c: bool) -> (r: bool) ensures r == c { unimplemented!() }

#[verifier::external_body]
pub fn tid() -> u32 { unimplemented!() }

// A verified impl whose termination checking is switched off, reached through std's
// `impl<T: Clone> Clone for Option<T>` (the call resolves to that impl; `S::clone` is only
// among the trait impls passed to it).
pub struct S { pub t: u32 }

impl Clone for S {
    #[verifier::exec_allows_no_decreases_clause]
    fn clone(&self) -> S {
        // lanes 0..15 never leave this loop
        while self.t < 16 {
        }
        S { t: self.t }
    }
}

#[verifier::block(convergent)]
fn k() {
    let o = Some(S { t: tid() });
    let o2 = o.clone();
    // only lanes 16..31 get here
    sync_warp();
}
} // verus!

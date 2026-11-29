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

#[verifier::warp(convergent)]
async fn helper() {
    sync_warp();
}

#[verifier::block(convergent)]
async fn k() {
    // the call is at a block-uniform point, but the body of `helper` does not run here
    let fut = helper();
    if tid() < 16 {
        // it runs here, in lanes 0..15 only
        fut.await;
    }
}
} // verus!

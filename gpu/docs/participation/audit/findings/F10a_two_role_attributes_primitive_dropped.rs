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

// A library author writes the two roles of a guard as two attributes instead of
// `#[verifier::warp(primitive, uniform)]`.
#[verifier::warp(primitive)]
#[verifier::warp(uniform)]
#[verifier::external_body]
pub fn my_guard(c: bool) -> (r: bool) ensures r == c { unimplemented!() }

#[verifier::block(convergent)]
fn k(n: u32) {
    if tid() < 16 {
        // `my_guard` is a primitive, called by lanes 0..15 only
        let g = my_guard(n > 3);
    }
}
} // verus!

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

// An inherited default method whose body calls a trait method with an unchecked impl.
pub struct S2 { pub t: u32 }

#[verifier::external]
impl Clone for S2 {
    fn clone(&self) -> S2 {
        if tid() < 16 { sync_warp(); }
        S2 { t: self.t }
    }
}

trait Helper {
    fn help(&self, x: &S2) -> S2 {
        x.clone()
    }
}

struct S;

impl Helper for S {}

#[verifier::block(convergent)]
fn k(s: &S, x: &S2) {
    let y = s.help(x);
}
} // verus!

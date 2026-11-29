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

pub struct E1 { pub t: u32 }
pub struct E2 { pub t: u32 }

#[verifier::external]
impl From<E1> for E2 {
    fn from(e: E1) -> E2 {
        if tid() < 16 { sync_warp(); }
        E2 { t: e.t }
    }
}

fn g(t: u32) -> Result<u32, E1> {
    Err(E1 { t })
}

#[verifier::block(convergent)]
fn k() -> Result<u32, E2> {
    let x = g(tid())?;
    Ok(x)
}
} // verus!

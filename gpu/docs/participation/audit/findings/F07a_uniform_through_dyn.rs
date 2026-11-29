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

// A uniform trait method. Each implementation returns a constant, so each one is
// uniform by itself.
trait Policy {
    #[verifier::warp(uniform)]
    fn enabled(&self) -> bool;
}

struct On;
struct Off;

impl Policy for On {
    fn enabled(&self) -> bool { true }
}

impl Policy for Off {
    fn enabled(&self) -> bool { false }
}

#[verifier::block(convergent)]
fn k(on: &On, off: &Off) {
    // the callee is chosen by the lane
    let p: &dyn Policy = if tid() < 16 { on } else { off };
    if p.enabled() {
        // lanes 0..15 only
        sync_warp();
    }
}
} // verus!

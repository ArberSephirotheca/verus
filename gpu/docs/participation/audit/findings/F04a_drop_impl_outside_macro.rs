use vstd::prelude::*;

verus! {

#[verifier::warp(primitive)]
#[verifier::external_body]
pub fn sync_warp() { unimplemented!() }

#[verifier::external_body]
pub fn tid() -> u32 { unimplemented!() }

pub struct Guard { pub x: u32 }

#[verifier::block(convergent)]
pub fn k() {
    if tid() < 16 {
        let _g = Guard { x: 0 };
        // _g is dropped here, by lanes 0..15 only
    }
}

} // verus!

// Not checked by Verus: outside `verus!`.
impl Drop for Guard {
    fn drop(&mut self) {
        sync_warp();
    }
}

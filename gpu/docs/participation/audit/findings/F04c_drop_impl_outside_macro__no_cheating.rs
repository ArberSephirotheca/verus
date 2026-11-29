use vstd::prelude::*;

verus! {

#[verus::trusted]
pub mod gpu {
    use vstd::prelude::*;

    #[verifier::warp(primitive)]
    #[verifier::external_body]
    pub fn sync_warp() { unimplemented!() }

    #[verifier::external_body]
    pub fn tid() -> u32 { unimplemented!() }
}

pub mod kernel {
    use vstd::prelude::*;
    use crate::gpu::*;

    pub struct Guard { pub x: u32 }

    #[verifier::block(convergent)]
    pub fn k() {
        if tid() < 16 {
            let _g = Guard { x: 0 };
            // _g is dropped here, by lanes 0..15 only
        }
    }
}

} // verus!

// Untrusted kernel crate code, not checked by Verus: outside `verus!`.
impl Drop for kernel::Guard {
    fn drop(&mut self) {
        gpu::sync_warp();
    }
}

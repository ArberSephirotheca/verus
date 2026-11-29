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

    // control: an untrusted trait declaration with a uniform method
    pub trait Policy {
        #[verifier::warp(uniform)]
        fn enabled(&self) -> bool;
    }

    pub struct Mine;

    impl Policy for Mine {
        fn enabled(&self) -> bool {
            tid() < 16
        }
    }

    #[verifier::block(convergent)]
    pub fn k(m: &Mine) {
        if m.enabled() {
            sync_warp();
        }
    }
}

} // verus!

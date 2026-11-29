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

    // A trusted declaration of a uniform trait method: "the result is the same in the warp".
    pub trait Policy {
        #[verifier::warp(uniform)]
        fn enabled(&self) -> bool;
    }
}

// untrusted kernel code
pub mod kernel {
    use vstd::prelude::*;
    use crate::gpu::*;

    pub struct Mine;

    // The role `uniform` is inherited from the trait. Nothing checks that this
    // implementation is trusted, and its result depends on the lane.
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

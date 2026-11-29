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

    // Trusted: a uniform trait method and two implementations. Each implementation
    // returns a constant, so each one is uniform by itself.
    pub trait Policy {
        #[verifier::warp(uniform)]
        fn enabled(&self) -> bool;
    }

    pub struct On;
    pub struct Off;

    impl Policy for On {
        fn enabled(&self) -> bool { true }
    }

    impl Policy for Off {
        fn enabled(&self) -> bool { false }
    }
}

// untrusted kernel code: only chooses the callee
pub mod kernel {
    use vstd::prelude::*;
    use crate::gpu::*;

    #[verifier::block(convergent)]
    pub fn k(on: &On, off: &Off) {
        let p: &dyn Policy = if tid() < 16 { on } else { off };
        if p.enabled() {
            // lanes 0..15 only
            sync_warp();
        }
    }
}

} // verus!

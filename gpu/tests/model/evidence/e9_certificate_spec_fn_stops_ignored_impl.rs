// EVIDENCE 9 (red-team repair): a library-only mitigation for EVIDENCE 6 that was tried and NOT
// adopted. The trait gets a required spec function `certified` and the generic entry point
// demands it. Verus knows the definition of `certified` for `S` only if it verified the impl,
// so an impl written outside `verus! { }` (or marked `#[verifier::external]`) cannot satisfy the
// precondition. In gpu.rs this would be `spec fn verified(&self) -> bool;` in `Kernel` and
// `requires k.verified()` on the launch rules: 3 lines per kernel. It was not adopted because
// it protects only traits the LIBRARY declares; an ignored impl of a USER trait reached through
// a verified generic helper (regress/n03x_user_trait_impl_external.rs) is out of its reach.
use vstd::prelude::*;

verus! {

pub trait T {
    spec fn certified(&self) -> bool;

    fn f(&self) -> (r: u32)
        ensures
            r == 1,
    ;
}

pub struct S;

pub fn g<A: T>(a: &A) -> (r: u32)
    requires
        a.certified(),
    ensures
        r == 1,
{
    a.f()
}

pub fn h() {
    let s = S;
    let r = g(&s);
    assert(r == 1);
}

} // verus!

impl T for S {
    fn f(&self) -> u32 {
        2
    }
}

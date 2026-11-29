// EVIDENCE 6 (found during the red-team repair): `verus --no-cheating` accepts a crate in which
// an UNVERIFIED trait impl satisfies the bound of verified generic code. No GPU library here.
//
// `impl T for S` is outside `verus! { }`, so Verus ignores it; `g` is verified against the
// contract of `T` (`f` returns 1) and instantiated with `S`, whose `f` returns 2. Verus proves
// `r == 1` in `h`; at run time r == 2. A DIRECT call `s.f()` is rejected ("cannot use function
// .. which is ignored"), the call through the generic function is not. The same happens with
// `#[verifier::external]` on the impl inside the macro.
// Consequence for any "library + trait contract" design: the impl of the user-facing trait
// (here: `Kernel::body`) may be code that nobody verified. Workarounds used by the checker:
// `--no-external-by-default` (items outside the macro are verified) and lint rule X (the VIR
// lists every ignored function). The proper fix is in `--no-cheating`.
use vstd::prelude::*;

verus! {

pub trait T {
    fn f(&self) -> (r: u32)
        ensures
            r == 1,
    ;
}

pub struct S;

pub fn g<A: T>(a: &A) -> (r: u32)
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

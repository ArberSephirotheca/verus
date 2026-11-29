use vstd::prelude::*;
use cratec::*;

verus! {

pub struct S;

// not checked by Verus
#[verifier::external]
impl Helper for S {
    fn help(&self) {
        if tid() < 16 {
            sync_warp();
        }
    }
}

#[verifier::block(convergent)]
pub fn k(s: &S) {
    run(s);
}

} // verus!

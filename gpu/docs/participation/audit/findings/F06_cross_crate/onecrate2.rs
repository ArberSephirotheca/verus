use vstd::prelude::*;

verus! {

#[verifier::warp(primitive)]
#[verifier::external_body]
pub fn sync_warp() { unimplemented!() }

#[verifier::external_body]
pub fn tid() -> u32 { unimplemented!() }

pub trait Helper {
    fn help(&self);
}

#[verifier::block(convergent)]
pub fn run<T: Helper>(t: &T) {
    t.help();
}

pub struct S;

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

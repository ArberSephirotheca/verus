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

trait Stage {
    #[verifier::warp(convergent)]
    fn run(&self);
}

struct A;
struct B;

impl Stage for A {
    fn run(&self) {
        sync_warp();
    }
}

impl Stage for B {
    fn run(&self) {
        sync_warp();
    }
}

// the lane-dependent trait object is produced by a trait method that returns `&Self::S`
trait Fam {
    type S: Stage + ?Sized;
    fn pick<'a>(&'a self, a: &'a A, b: &'a B) -> &'a Self::S;
}

struct F;

impl Fam for F {
    type S = dyn Stage;
    fn pick<'a>(&'a self, a: &'a A, b: &'a B) -> &'a (dyn Stage + 'static) {
        if tid() < 16 { a } else { b }
    }
}

#[verifier::block(convergent)]
fn go<X: Fam>(x: &X, a: &A, b: &B) {
    x.pick(a, b).run();
}

#[verifier::block(convergent)]
fn k(f: &F, a: &A, b: &B) {
    go(f, a, b);
}
} // verus!

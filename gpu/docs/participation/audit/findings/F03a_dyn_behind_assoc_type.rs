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

// a family whose stage type is chosen by an associated type
trait Fam {
    type S: Stage + ?Sized;
}

struct F;

impl Fam for F {
    type S = dyn Stage;
}

// the dispatch on `dyn` happens here, on a receiver of type `<X as Fam>::S`
#[verifier::warp(convergent)]
fn relay<X: Fam>(x: &X::S) {
    x.run();
}

// no `dyn` among the type arguments of this call: they are [F]
#[verifier::block(convergent)]
fn k(a: &A, b: &B) {
    let s: &dyn Stage = if tid() < 16 { a } else { b };
    relay::<F>(s);
}
} // verus!

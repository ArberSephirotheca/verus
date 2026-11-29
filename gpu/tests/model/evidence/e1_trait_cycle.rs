// EVIDENCE 1: why the contract and the body are two traits.
// With ONE trait (spec + proof + exec body), a body that calls a library generic
// instantiated with its own impl is rejected by Verus's trait-cycle (termination) check.
use vstd::prelude::*;

verus! {

#[verifier::external_body]
#[verifier::reject_recursive_types(K)]
pub struct Thread<K> {
    _k: core::marker::PhantomData<K>,
}

pub trait Kernel: Sized {
    spec fn barriers(&self) -> nat;

    fn body(&self, th: &mut Thread<Self>)
    ;
}

impl<K: Kernel> Thread<K> {
    #[verifier::external_body]
    pub fn sync_threads(&mut self) {
    }
}

pub struct Saxpy {}

impl Kernel for Saxpy {
    open spec fn barriers(&self) -> nat {
        1
    }

    fn body(&self, th: &mut Thread<Self>) {
        th.sync_threads();
    }
}

} // verus!

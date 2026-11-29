// EVIDENCE 2: why the per-thread handle is a zero-sized EXEC value and not a
// `Tracked<&mut Token<K>>` ghost argument.
// Verification of this file succeeds; then Verus's erasure check (the second rustc pass, on
// the program with ghost code erased) fails: the type parameter K of `thread_idx` occurs only
// in the erased argument, so rustc can no longer infer it (error E0283; E0282 if K has no bound).
use vstd::prelude::*;

verus! {

pub trait Protocol: Sized {
    spec fn dummy(&self) -> nat;
}

#[verifier::external_body]
#[verifier::reject_recursive_types(K)]
pub tracked struct Token<K> {
    _k: core::marker::PhantomData<K>,
}

impl<K> Token<K> {
    pub uninterp spec fn tid(&self) -> nat;
}

#[verifier::external_body]
pub fn thread_idx<K: Protocol>(Tracked(th): Tracked<&Token<K>>) -> (r: u32)
    ensures
        r == th.tid(),
{
    unimplemented!()
}

pub struct Saxpy {}

impl Protocol for Saxpy {
    open spec fn dummy(&self) -> nat {
        0
    }
}

pub fn body(Tracked(th): Tracked<&mut Token<Saxpy>>) {
    let tid = thread_idx(Tracked(&*th));
}

} // verus!

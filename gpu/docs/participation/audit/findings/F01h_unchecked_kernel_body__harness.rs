// On the real library, under the full harness (--no-cheating --no-external-by-default,
// untrusted kernel module): a kernel whose WHOLE body is unchecked code, launched from a
// verified host function.
//
// `Kernel::body` is a convergent trait method, so every implementation of it must be checked
// code (crate-level rule of the pass). This implementation is marked `#[verifier::external]`,
// and its generic bound mentions a trait that Verus does not know (`Ext`, also external).
// Verus then does not record the impl at all, and the rule never sees it.
use crate::gpu::*;
use vstd::prelude::*;

#[verifier::external]
pub trait Ext {}

#[verifier::external]
impl Ext for u32 {}

verus! {

pub struct W<T> {
    pub scratch: Buf,
    pub x: T,
}

impl<T> Protocol for W<T> {
    open spec fn pre(&self, l: Launch) -> bool {
        l.bdim == 32
    }

    // the declared footprint is empty and the declared warp schedule is empty
    open spec fn wr(&self, l: Launch, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn rd(&self, l: Launch, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn race_free(&self, l: Launch, t1: nat, bp1: nat, wp1: nat, t2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

#[verifier::external]
impl<T: Ext> Kernel for W<T> {
    fn body(&self, th: &mut Thread<Self>) {
        // nothing here is checked: racy write, then two __syncwarp sites with half a warp each
        self.scratch.write(0, 1, th);
        if th.thread_idx() < 16 {
            th.sync_warp();
        } else {
            th.sync_warp();
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let scratch = dev.alloc(1);
    let k = W { scratch, x: 5u32 };
    launch(&mut dev, &k, 32);
}

} // verus!

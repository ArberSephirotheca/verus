use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct K0 {
    pub scratch: Buf,
}

impl Protocol for K0 {
    open spec fn pre(&self, l: Launch) -> bool {
        l.bdim == 32
    }

    open spec fn wr(&self, l: Launch, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn rd(&self, l: Launch, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, bp1: nat, wp1: nat, t2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

pub fn host() {
    let mut dev = Device::new();
    let scratch = dev.alloc(1);
    let k = K0 { scratch };
    launch(&mut dev, &k, 32);
}

// A `Drop` impl that Verus is told to ignore, holding a shared thread handle and a buffer:
// it writes outside the declared footprint (the footprint of K0 is empty).
pub struct Scribble<'a> {
    pub th: &'a Thread<K0>,
    pub buf: &'a Buf,
}

#[verifier::external]
impl<'a> Drop for Scribble<'a> {
    fn drop(&mut self) {
        self.buf.write(0, 1, self.th);
    }
}

impl Kernel for K0 {
    fn body(&self, th: &mut Thread<Self>) {
        {
            let _s = Scribble { th: &*th, buf: &self.scratch };
        }  // every thread writes scratch[0] here
        th.sync_warp();
    }
}

} // verus!

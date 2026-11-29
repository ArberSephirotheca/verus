// P3  PROBE of the repair: host-side work in a `Drop` impl that runs implicitly when a local of
//     the kernel body dies (no call appears in the body). Verus requires a `Drop` impl to be
//     `opens_invariants none` and `no_unwind`, and then rejects the host-side call inside it.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Evil {
    pub out: Buf,
}

impl Protocol for Evil {
    open spec fn pre(&self, l: Launch) -> bool {
        l.bdim <= self.out.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

pub struct Bomb {}

impl Drop for Bomb {
    fn drop(&mut self)
        opens_invariants none
        no_unwind
    {
        let mut d = Device::new(); //~ ERROR[msg:callee may open invariants that caller cannot] //~ ERROR[msg:cannot show this call will not unwind]
    }
}

impl Kernel for Evil {
    fn body(&self, th: &mut Thread<Self>) {
        let b = Bomb {  };
    }
}

pub fn host() {
    let mut dev = Device::new();
    let out = dev.alloc(32);
    let k = Evil { out };
    launch(&mut dev, &k, 32);
}

} // verus!


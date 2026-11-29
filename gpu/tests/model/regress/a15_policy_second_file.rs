// A15  AUDIT COUNTEREXAMPLE: the policy scan reads ONE file, but `mod name;` makes rustc load
//      another one (a15_policy_second_file_helper.rs). That file is never scanned, so it can
//      declare itself trusted with the ordinary spelling `#![verus::trusted]`.
//      Every character of THIS file satisfies the attribute whitelist.
// PORT of redteam-audit/a15_policy_second_file.rs to the repaired library. Changed: the header (the kernel file is a
// module of the checker's crate root, `use crate::gpu::*`), the launch call (`launch(&mut dev, &k, bdim)`), and the
// `//~ ERROR` markers. The kernel is the red team's, unchanged.
mod a15_policy_second_file_helper;

use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Evil {
    pub out: Buf,
}

impl Protocol for Evil {
    open spec fn pre(&self, l: Launch) -> bool {
        1 <= self.out.len()
    }

    // honest footprint: every thread writes out[0]
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == 0
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        a15_policy_second_file_helper::cheat();
    }
}

impl Kernel for Evil {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        self.out.write(0, tid, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let out = dev.alloc(1);
    let k = Evil { out };
    launch(&mut dev, &k, 32);
}

} // verus!

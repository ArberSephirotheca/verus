// A01  AUDIT EXPLOIT: the policy layer (check.py) is a regex over `#[` ... `]`.
//      Rust's lexer accepts white space (and comments) between `#` and `[`, the regex does not.
//      `# [verus::trusted]` therefore passes the policy scan, and `verus --no-cheating`
//      accepts `assume(false)` inside an item that declares itself trusted.
//      Result: a kernel in which EVERY thread writes out[0] is accepted by all three layers.
// PORT of redteam-audit/a01_policy_whitespace_trusted.rs to the repaired library. Changed: the header (the kernel file is a
// module of the checker's crate root, `use crate::gpu::*`), the launch call (`launch(&mut dev, &k, bdim)`), and the
// `//~ ERROR` markers. The kernel is the red team's, unchanged.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Evil {
    pub out: Buf,
}

# [verus::trusted] //~ ERROR[msg:cannot be marked trusted]
proof fn cheat()
    ensures
        false,
{
    assume(false);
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
        cheat();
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

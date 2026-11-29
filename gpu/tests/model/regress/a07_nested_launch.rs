// A07  AUDIT COUNTEREXAMPLE: `launch_block` can be called from inside a kernel body.
//      Its contract mentions neither a host-only capability nor the buffers the launched
//      kernel will touch, so every thread of `Outer` may launch its own block of `Inner`.
//
//   Inner (one block of 32 threads):  out[threadIdx.x] = 7;      // race free on its own
//   Outer (one block of 32 threads):  launch Inner;              // 32 concurrent launches
//                                     x = out[0];                // declared quiescent
//
// Outer declares NO write to `out`, so (a) its race_free obligation is trivial although 32
// concurrently running Inner blocks all write out[0..32), and (b) `out[0]` counts as
// quiescent for Outer, so Outer's read is given the warp-uniform value `run.stable(..)`
// while the nested blocks are writing that very cell.
// PORT of redteam-audit/a07_nested_launch.rs to the repaired library. Changed: the header (the kernel file is a
// module of the checker's crate root, `use crate::gpu::*`), the launch calls (the nested one uses a fresh `Device::new()`, the strongest form of the
// attack: the red team's own fix, a `&mut Device` argument, does not stop it), and the
// `//~ ERROR` markers. The kernel is the red team's, unchanged.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Inner<'a> {
    pub out: &'a Buf,
}

impl<'a> Protocol for Inner<'a> {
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

impl<'a> Kernel for Inner<'a> {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        self.out.write(tid, 7, th);
    }
}

pub struct Outer {
    pub out: Buf,
}

impl Protocol for Outer {
    open spec fn pre(&self, l: Launch) -> bool {
        32 <= self.out.len()
    }

    // Outer itself never writes
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == 0
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Outer {
    fn body(&self, th: &mut Thread<Self>) {
        let inner = Inner { out: &self.out };
        let mut inner_dev = Device::new(); //~ ERROR[device-code]
        launch(&mut inner_dev, &inner, 32);  // a launch from inside a kernel thread //~ ERROR[device-code] //~ ERROR[launch-buffers]
        let x = self.out.read(0, th);
        // the library states that x is the same in every lane of this warp
        assert(x == th@.launch.run.stable(self.out.id(), 0, th@.cphase, th@.bphase, th@.warp(), th@.wphase));
    }
}

pub fn host() {
    let mut dev = Device::new();
    let out = dev.alloc(32);
    let k = Outer { out };
    launch(&mut dev, &k, 32);
}

} // verus!

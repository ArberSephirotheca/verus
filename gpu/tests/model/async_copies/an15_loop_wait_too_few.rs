// AN15  the loop of AP5 with `cp_async_wait<2>` for `cp_async_wait<1>`
//       -> rejected [async-footprint] at the first barrier of the loop
//
//       cp_async_commit();
//       cp_async_wait<2>();              // tile t is among the two most recent groups
//       __syncthreads();
//       acc += s[t % 2][(threadIdx.x + 1) % 64];      // tile t may not have landed
//
// Tile t is still in flight in phase 2t+1, where the footprints give its half of `s` to
// the loads of the other threads. The loop invariant, which describes AP5, fails with it.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Tiles {
    pub tiles: u32,
    pub x: Buf,
    pub out: Buf,
    pub s0: Buf,  // s[0]
    pub s1: Buf,  // s[1]
}

impl Tiles {
    /// The half of `s` that tile `t` is copied to.
    pub open spec fn half(&self, t: int) -> nat {
        if t % 2 == 0 {
            self.s0.id()
        } else {
            self.s1.id()
        }
    }

    /// The copy of tile `t` by thread `tid` is the one copy in flight, in its group and not
    /// waited for. (What it carries is not said: the kernel is checked for safety only.)
    pub open spec fn fetching(&self, f: Map<(nat, int), Flight>, t: int, tid: int) -> bool {
        &&& f.dom() =~= set![(self.half(t), tid)]
        &&& f[(self.half(t), tid)].src == self.x.id()
        &&& f[(self.half(t), tid)].at == t * 64 + tid
        &&& f[(self.half(t), tid)].group == Some(0nat)
    }
}

impl Protocol for Tiles {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim == 64
        &&& 1 <= self.tiles <= 1000
        &&& self.s0.len() == 64 && self.s0.shared()
        &&& self.s1.len() == 64 && self.s1.shared()
        &&& self.s0.id() != self.s1.id()
        &&& self.tiles * 64 <= self.x.len() && !self.x.shared()
        &&& 64 <= self.out.len() && !self.out.shared()
        &&& self.x.id() != self.out.id()
    }

    open spec fn async_copies(&self) -> bool {
        true
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| i == tid && (buf == self.s0.id() || buf == self.s1.id()) && (bp % 2 == 0 || buf == self.half((bp / 2) as int + 1))
        ||| bp == 2 * self.tiles && wp == 0 && buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| buf == self.x.id()
        ||| bp % 2 == 1 && wp == 0 && buf == self.half((bp / 2) as int) && i == (tid + 1) % 64
    }

    // [guard(true), sync, sync] * tiles, then guard(false)
    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        Seq::new(
            (3 * self.tiles + 1) as nat,
            |k: int|
                if k == 3 * self.tiles {
                    BlockEv::Guard(false)
                } else if k % 3 == 0 {
                    BlockEv::Guard(true)
                } else {
                    BlockEv::Sync
                },
        )
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Tiles {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let nb = (tid + 1) % 64;
        let mut acc: u32 = 0;
        let v0 = self.s0.cp_async(tid, &self.x, tid, th);
        th.cp_async_commit();
        assert(self.fetching(th.flights(), 0, tid as int));
        let mut t: u32 = 0;
        while th.uniform_block(t < self.tiles)
            invariant
                t <= self.tiles,
                th@ == (State { bphase: 2 * t as nat, bpc: 3 * t as nat, ..old(th)@ }),
                t < self.tiles ==> self.fetching(th.flights(), t as int, tid as int), //~ ERROR?[msg:invariant not satisfied]
                t == self.tiles ==> th.flights() == Map::<(nat, int), Flight>::empty(), //~ ERROR?[msg:invariant not satisfied]
            decreases self.tiles - t,
        {
            // phase 2t: fetch tile t+1, and wait for tile t
            if t + 1 < self.tiles {
                if (t + 1) % 2 == 0 {
                    let v = self.s0.cp_async(tid, &self.x, (t + 1) * 64 + tid, th);
                } else {
                    let v = self.s1.cp_async(tid, &self.x, (t + 1) * 64 + tid, th);
                }
            }
            th.cp_async_commit();
            th.cp_async_wait(2);
            th.sync_threads(); //~ ERROR[async-footprint]
            // phase 2t+1
            let w = if t % 2 == 0 {
                self.s0.read(nb, th)
            } else {
                self.s1.read(nb, th)
            };
            acc = acc.wrapping_add(w);
            th.sync_threads();
            t += 1;
        }
        self.out.write(tid, acc, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(640);
    let out = dev.alloc(64);
    let s0 = dev.alloc_shared(64);
    let s1 = dev.alloc_shared(64);
    let k = Tiles { tiles: 10, x, out, s0, s1 };
    launch(&mut dev, &k, 64);
}

} // verus!

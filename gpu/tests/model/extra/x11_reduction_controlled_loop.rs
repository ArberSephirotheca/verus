// X11  a loop whose exit is controlled by a reduction result (data-dependent, warp-uniform)
//      -> verifies
//
//   // blockDim.x a multiple of 32
//   int acc = 0, done = 0;
//   for (int i = 0; i < n && !done; ++i) {
//     acc = warp_reduce_sum(data[threadIdx.x] + i);
//     done = (acc == 0);                 // same value in every lane: a uniform exit
//   }
//   out[threadIdx.x] = acc;
//
// The shape of the llama.cpp softmax / top-k loops (faial accepts "a `break` controlled by a
// warp_reduce_all result"). How many warp events a warp performs depends on the DATA, and
// may differ from warp to warp. The warp schedule is therefore defined from the reduction
// results themselves: `alive(w, i)` says whether warp w executes iteration i, `count` how
// many iterations remain. No lemma is needed; the loop invariant relates the two.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct UntilDone {
    pub n: u32,
    pub data: Buf,
    pub out: Buf,
}

impl UntilDone {
    /// Result of the reduction of iteration i in warp w (warp-schedule position 2i+1).
    pub open spec fn red(&self, l: Launch, w: nat, i: nat) -> u32 {
        reduce_result(l.run, w, 2 * i + 1)
    }

    /// Does warp w execute iteration i?
    pub open spec fn alive(&self, l: Launch, w: nat, i: nat) -> bool
        decreases i,
    {
        if i == 0 {
            0 < self.n
        } else {
            self.alive(l, w, (i - 1) as nat) && self.red(l, w, (i - 1) as nat) != 0 && i < self.n
        }
    }

    /// Number of iterations warp w executes from iteration i on.
    pub open spec fn count(&self, l: Launch, w: nat, i: nat) -> nat
        decreases self.n - i,
    {
        if i < self.n && self.alive(l, w, i) {
            1 + self.count(l, w, i + 1)
        } else {
            0
        }
    }
}

impl Protocol for UntilDone {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim % 32 == 0  // complete warps only
        &&& self.data.id() != self.out.id()
        &&& l.bdim <= self.data.len()
        &&& l.bdim <= self.out.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.data.id() && i == tid
    }

    // guard(alive(0)), reduce, guard(alive(1)), reduce, ..., guard(false)
    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        Seq::new(
            2 * self.count(l, warp, 0) + 1,
            |k: int|
                if k % 2 == 1 {
                    WarpEv::Reduce
                } else {
                    WarpEv::Guard(self.alive(l, warp, (k / 2) as nat))
                },
        )
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for UntilDone {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let ghost l = th@.launch;
        let ghost w = th@.warp();
        let mut acc: u32 = 0;
        let mut done = false;
        let mut i: u32 = 0;
        while th.uniform_warp(i < self.n && !done)
            invariant
                i <= self.n,
                th@ == (State { wpc: 2 * i as nat, ..old(th)@ }),
                (i < self.n && !done) == self.alive(l, w, i as nat),
                self.count(l, w, 0) == i + self.count(l, w, i as nat),
            decreases self.n - i,
        {
            let x = self.data.read(tid, th);
            acc = th.reduce_sum(x.wrapping_add(i));
            done = acc == 0;
            i += 1;
        }
        self.out.write(tid, acc, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let data = dev.alloc(96);
    let out = dev.alloc(96);
    let k = UntilDone { n: 100, data, out };
    launch(&mut dev, &k, 96);
}

} // verus!

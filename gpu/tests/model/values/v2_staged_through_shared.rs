// V2  a value staged through shared memory decides a barrier, on a grid  -> verifies
//
//   __global__ void k(const int *in) {       // launched <<<3, 64>>>
//     __shared__ int s[1];
//     if (threadIdx.x == 0) s[0] = in[blockIdx.x];
//     __syncthreads();
//     int r = s[0];                          // every thread of the block, in block phase 1
//     if (r == 0) __syncthreads();
//   }
//
// s[0] is written in block phase 0 (by thread 0) and loaded in block phase 1 (by every
// thread). During block phase 1 nobody may write it, so the load is the value the cell has
// for the whole block in that phase, `run.block_stable(s, 0, 0, 1)`, and the second barrier
// is reached by all threads of the block or by none. Every block has its own s, so the
// blocks do not disturb each other: `block_quiescent` asks about other blocks only for
// global buffers. The value has no launch-wide counterpart: the blocks may well disagree.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Staged {
    pub inp: Buf,
    pub s: Buf,
}

impl Protocol for Staged {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& self.s.shared()  // __shared__ int s[1]
        &&& self.inp.id() != self.s.id()
        &&& 1 <= self.s.len()
        &&& l.gdim <= self.inp.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        bp == 0 && tid == 0 && buf == self.s.id() && i == 0
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| bp == 0 && tid == 0 && buf == self.inp.id() && i == l.bidx
        ||| bp == 1 && buf == self.s.id() && i == 0
    }

    // one barrier, then the guard `s[0] == 0` on the value s[0] has during block phase 1
    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        if l.run.block_stable(self.s.id(), 0, 0, 1) == 0 {
            seq![BlockEv::Sync, BlockEv::Guard(true), BlockEv::Sync]
        } else {
            seq![BlockEv::Sync, BlockEv::Guard(false)]
        }
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for Staged {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Staged {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        if tid == 0 {
            let v = self.inp.read(th.block_idx(), th);
            self.s.write(0, v, th);
        }
        th.sync_threads();
        let r = self.s.read(0, th);
        assert(th@.block_quiescent(self.s.id(), 0));
        if th.uniform_block(r == 0) {
            th.sync_threads();
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let inp = dev.alloc(3);
    let s = dev.alloc_shared(1);
    let k = Staged { inp, s };
    launch_grid(&mut dev, &k, 3, 64);
}

} // verus!

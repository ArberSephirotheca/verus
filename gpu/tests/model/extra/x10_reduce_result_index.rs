// X10  an output index that depends on a full-warp reduction result  -> verifies
//
//   // one warp per block
//   int nex_prev = warp_reduce_sum(counts[threadIdx.x]);   // same value in every lane
//   ids_dst[nex_prev + threadIdx.x] = threadIdx.x;
//
// The "ID output indexing" pattern of mm_ids_helper (`ids_dst[nex_prev + itc]`). WarpDRF-Faial
// reports it (3 false positives in the paper's Table 5) because it "treats a full-warp
// reduction result as potentially different in each thread". Here the reduction result is
// `reduce_result(run, warp, pos)`, a term without a lane parameter, so the footprint can be
// stated with it and two lanes of one warp provably write different cells.
// (Rust safety needs a bounds check before the store; the CUDA original has none.)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct IdsOut {
    pub counts: Buf,
    pub ids_dst: Buf,
    pub dst_len: u32,
}

impl Protocol for IdsOut {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32  // one warp per block
        &&& self.counts.id() != self.ids_dst.id()
        &&& 32 <= self.counts.len()
        &&& self.dst_len == self.ids_dst.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.ids_dst.id() && i == reduce_result(l.run, tid / 32, 0).wrapping_add(tid as u32)
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.counts.id() && i == tid
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Reduce]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for IdsOut {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let nex_prev = th.reduce_sum(self.counts.read(tid, th));
        let idx = nex_prev.wrapping_add(tid);
        if idx < self.dst_len {
            self.ids_dst.write(idx, tid, th);
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let counts = dev.alloc(32);
    let ids_dst = dev.alloc(1024);
    let k = IdsOut { counts, ids_dst, dst_len: 1024 };
    launch(&mut dev, &k, 32);
}

} // verus!

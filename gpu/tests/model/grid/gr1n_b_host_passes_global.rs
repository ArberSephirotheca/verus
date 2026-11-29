// GR1n-b  GR1 launched with a GLOBAL buffer where the contract says `__shared__`
//         -> rejected at the launch
//
//   __global__ void block_broadcast(int *in, int *out) {      // launched <<<4, 64>>>
//     __shared__ int s[1];
//     if (threadIdx.x == 0) s[0] = in[blockIdx.x];
//     __syncthreads();
//     out[blockIdx.x * blockDim.x + threadIdx.x] = s[0];
//   }
//
// Inside a block the barrier orders the write of s[0] before the reads (race_free). Between
// two blocks nothing is ordered (grid_free): the blocks meet on `s`, of which each block has
// its own instance, and never on `out`.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct BlockBroadcast {
    pub input: Buf,
    pub out: Buf,
    pub s: Buf,  // __shared__ int s[1]
}

impl Protocol for BlockBroadcast {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& self.s.shared()
        &&& self.s.id() != self.out.id()
        &&& self.s.id() != self.input.id()
        &&& self.input.id() != self.out.id()
        &&& 1 <= self.s.len()
        &&& l.bidx < self.input.len()
        &&& l.bidx * l.bdim + l.bdim <= self.out.len()
        &&& l.bidx * l.bdim + l.bdim <= 0xffff_ffff
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| bp == 0 && tid == 0 && buf == self.s.id() && i == 0
        ||| bp == 1 && buf == self.out.id() && i == l.bidx * l.bdim + tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| bp == 0 && tid == 0 && buf == self.input.id() && i == l.bidx
        ||| bp == 1 && buf == self.s.id() && i == 0
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for BlockBroadcast {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        lemma_block_offset(l1.bidx, t1, l2.bidx, t2, l1.bdim);
    }
}

impl Kernel for BlockBroadcast {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let b = th.block_idx();
        if tid == 0 {
            let v = self.input.read(b, th);
            self.s.write(0, v, th);
        }
        th.sync_threads();
        let v = self.s.read(0, th);
        let i = b * th.block_dim() + tid;
        self.out.write(i, v, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let input = dev.alloc(4);
    let out = dev.alloc(256);
    let s = dev.alloc(1);  // not a __shared__ array
    let k = BlockBroadcast { input, out, s };
    launch_grid(&mut dev, &k, 4, 64); //~ ERROR[launch-contract]
}

} // verus!

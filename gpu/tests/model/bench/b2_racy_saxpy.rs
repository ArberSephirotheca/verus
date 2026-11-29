// B2  racy-saxpy.cu  -> rejected (Condition 1: the two-thread obligation fails)
//
//   __global__ void saxpy(float a, float *x, float *y) {
//     int i = blockIdx.x*blockDim.x + threadIdx.x;
//     y[i] = a*x[i] + y[i + 1];
//   }
//
// The footprint is HONEST (it covers every access of the body, so the body conforms).
// Thread t reads y[i+1], which thread t+1 writes in the same phase: race_free must fail.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Saxpy {
    pub a: u32,
    pub x: Buf,
    pub y: Buf,
}

impl Protocol for Saxpy {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bidx * l.bdim + l.bdim + 1 <= 0xffff_ffff
        &&& l.bidx * l.bdim + l.bdim <= self.x.len()
        &&& l.bidx * l.bdim + l.bdim + 1 <= self.y.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.y.id() && i == l.bidx * l.bdim + tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| buf == self.x.id() && i == l.bidx * l.bdim + tid
        ||| buf == self.y.id() && i == l.bidx * l.bdim + tid + 1
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[race-free]
    }
}

impl Kernel for Saxpy {
    fn body(&self, th: &mut Thread<Self>) {
        let i = th.block_idx() * th.block_dim() + th.thread_idx();
        let v = self.a.wrapping_mul(self.x.read(i, th)).wrapping_add(self.y.read(i + 1, th));
        self.y.write(i, v, th);
    }
}

} // verus!

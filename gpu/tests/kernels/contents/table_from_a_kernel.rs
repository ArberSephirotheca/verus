// One kernel writes the page table, and the next one requires a fact about it
// (gpu/rfcs/0013).
// CUDA:
//   __global__ void assign(unsigned *pt) { pt[threadIdx.x] = (3 * threadIdx.x) % 4; }
//   __global__ void gather(unsigned *pt, unsigned *kv, unsigned *out) {
//     unsigned r = threadIdx.x / 8, c = threadIdx.x % 8;
//     out[blockIdx.x * 64 + threadIdx.x] = kv[pt[r] * 8 + c];
//   }
// The host uploads nothing to the table. The launch of `assign` tells it what every cell of
// `pt` holds afterwards, from that it shows the clause of `gather`, and the launch of
// `gather` is accepted: the two kernels and the host are checked as one program.
// So is the result. Thread 13 of a block of `gather` has row 1, `assign` put row 1 in page 3,
// and the host reads from the cell of that thread the 77 that it put in cell 5 of page 3.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn assign(pt: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 8,
        pt.len() == 8,
{
    pt[thread_idx()] = (3 * thread_idx()) % 4;
}

kernel fn gather(pt: &Buf, kv: &Buf, out: &Buf)
    requires
        grid_dim() <= 2,
        block_dim() == 64,
        pt.len() == 8,
        kv.len() == 4 * 8,
        out.len() == 2 * 64,
        forall|i: int| 0 <= i < 8 ==> pt[i] < 4,
{
    let r = thread_idx() / 8;
    let c = thread_idx() % 8;
    out[block_idx() * 64 + thread_idx()] = kv[pt[r] * 8 + c];
}

pub fn host() {
    let mut dev = Device::new();
    let pt = dev.alloc(8);
    let kv = dev.alloc(32);
    let out = dev.alloc(128);
    // one kernel writes the table
    assign::launch(&mut dev, 1, 8, &pt);
    // what it left is what the next one requires
    assert forall|i: int| 0 <= i < 8 implies #[trigger] dev.mem(pt.id(), i) < 4 by {
        assert(assign::pt_cell(0, i as nat));
    }
    dev.upload(&kv, 3 * 8 + 5, 77);
    gather::launch(&mut dev, 2, 64, &pt, &kv, &out);
    assert(assign::pt_cell(0, 1));
    assert(gather::out_cell(1, 13));
    let v = dev.download(&out, 64 + 13);
    assert(v == 77);
}

} // verus!

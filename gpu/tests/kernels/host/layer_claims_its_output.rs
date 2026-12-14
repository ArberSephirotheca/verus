// A host function that launches a kernel cannot say of the buffer the kernel stores to that
// it holds what it held: the launch says it only of the buffers that are not its arguments.
// CUDA:
//   __global__ void scale(unsigned *w, unsigned *x, unsigned *y) {
//     y[threadIdx.x] = w[threadIdx.x] * x[threadIdx.x];
//   }
// `layer` claims in its contract that every buffer of the device is as it was, `y` included.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn scale(w: &Buf, x: &Buf, y: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 4,
        4 <= w.len(),
        4 <= x.len(),
        4 <= y.len(),
{
    y[thread_idx()] = w[thread_idx()].wrapping_mul(x[thread_idx()]);
}

pub fn layer(dev: &mut Device, w: &Buf, x: &Buf, y: &Buf) //~ ERROR[postcondition]
    requires
        old(dev).allocated().contains(w.id()),
        old(dev).allocated().contains(x.id()),
        old(dev).allocated().contains(y.id()),
        !w.shared() && !x.shared() && !y.shared(),
        w.id() != x.id() && w.id() != y.id() && x.id() != y.id(),
        w.len() == 4 && x.len() == 4 && y.len() == 4,
    ensures
        final(dev).allocated() == old(dev).allocated(),
        forall|buf: nat, i: int|
            old(dev).allocated().contains(buf) && !is_shared(buf) ==> #[trigger] final(dev).mem(buf, i) == old(dev).mem(buf, i),
{
    scale::launch(dev, 1, 4, w, x, y);
}

} // verus!

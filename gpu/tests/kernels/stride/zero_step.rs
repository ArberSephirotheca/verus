// A step that may be zero: the loop would not advance.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fill(n: u32, s: u32, a: &Buf)
    requires
        grid_dim() == 1,
        n <= a.len(),
{
    for i in (thread_idx()..n).step_by(s) { //~ ERROR[msg:the step of a counted loop must be positive]
        let v = a[i];
    }
}

} // verus!

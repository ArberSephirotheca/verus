// A `&mut` to a variable of a kernel, given to a function. What the function does through it,
// it does to the variable. The check that compares the expansion of a kernel with its body
// (the erasure check) reads a call of a function it does not know as something that takes
// values and gives one, in its place among the operations of the device; it has no rule for
// a variable that is changed from elsewhere. A body that check cannot read is rejected by
// name. The kernel is to assign what the function gives: `i = next(i);`.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

fn bump(x: &mut u32)
    requires
        *old(x) < 100,
    ensures
        *x == *old(x) + 1,
{
    *x = *x + 1;
}

kernel fn write_next(output: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        output.len() == 64,
{
    let mut i = thread_idx();
    bump(&mut i); //~ ERROR[msg:capability `unchecked`]
    output[i] = 1;
}

} // verus!

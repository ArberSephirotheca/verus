// A compound assignment whose right side assigns to its left side. The right side of a
// compound assignment to a number is evaluated before the left side is read: the local is
// 2 + 3 afterwards, where reading the left side first gives 1 + 3. A right side that assigns
// to anything is rejected by name; the kernel is to assign it to a local first.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn compound(output: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 1,
        output.len() >= 1,
{
    let mut x: f32 = 1.0f32;
    x += { x = 2.0f32; 3.0f32 }; //~ ERROR[msg:capability `compound-operand`]
    output[thread_idx()] = x;
}

} // verus!

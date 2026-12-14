// An exit in the `else` of an early exit. It has to skip what follows the whole conditional
// as well: thread 0 stores nothing. An early exit is followed where it is a statement of
// the body itself, `if c { ..; return; }`; a `return` anywhere else is rejected by name.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn write_except_first(output: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        output.len() == 32,
{
    if block_idx() > 0 {
        return;
    } else {
        if thread_idx() == 0 {
            return; //~ ERROR[msg:capability `early-exit`]
        }
    }
    output[thread_idx()] = 1;
}

} // verus!

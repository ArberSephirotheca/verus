// A macro in a kernel. The kernel syntax does not read its text: the `return` in this one
// leaves the kernel for thread 0, and neither what is inferred about the kernel nor the
// rewriting of its body would know. A macro in a kernel is rejected by name, wherever it
// is; the kernel is to say what the macro expands to.
use crate::gpu::*;
use vstd::prelude::*;

macro_rules! leave {
    () => {
        return
    };
}

verus! {

kernel fn write_except_first(output: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        output.len() == 32,
{
    if thread_idx() == 0 {
        leave!(); //~ ERROR[msg:capability `macro`]
    }
    output[thread_idx()] = 1;
}

} // verus!

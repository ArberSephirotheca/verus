// QN11 a host that calls the runtime itself, and so would copy into a buffer that it was never
//      given, without a contract that says so.
//      -> rejected: the runtime is outside of what Verus lets a program call.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub fn copy(b: &Buf) -> u32 {
    let d = crate::gpu::rt::device_new();  //~ ERROR[msg:cannot use function `kcrate::gpu::rt::device_new`] //~ ERROR?[msg:cannot use type `kcrate::gpu::rt::State`]
    crate::gpu::rt::download(&d, b, 1000)  //~ ERROR[msg:cannot use function `kcrate::gpu::rt::download`]
}

} // verus!

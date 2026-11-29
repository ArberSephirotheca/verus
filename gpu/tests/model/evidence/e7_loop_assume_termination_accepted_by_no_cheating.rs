// EVIDENCE 7 (found during the red-team repair): `verus --no-cheating` rejects
// `#[verifier::assume_termination]` on a FUNCTION but accepts it on a LOOP, and it accepts
// `#[verifier::exec_allows_no_decreases_clause]` everywhere. Both switch off the termination
// check of exec code. For WarpDRF a thread that never returns never reaches its next
// primitive, so the checker must reject both (lint rule A).
// Control (function-level assume_termination, rejected): e7c_function_assume_termination_control.rs
use vstd::prelude::*;

verus! {

pub fn spin_loop_attribute(x: u32) -> (r: u32)
    ensures
        r == 7,
{
    #[verifier::assume_termination]
    loop {
    }
}

#[verifier::exec_allows_no_decreases_clause]
pub fn spin_function_attribute(x: u32) -> (r: u32)
    ensures
        r == 7,
{
    loop {
    }
}

} // verus!

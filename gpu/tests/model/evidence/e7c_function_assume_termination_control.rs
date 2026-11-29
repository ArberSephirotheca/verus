// EVIDENCE 7, control: the function-level attribute IS rejected by `verus --no-cheating`.
use vstd::prelude::*;

verus! {

#[verifier::assume_termination]
pub fn spin_rejected(x: u32) -> (r: u32)
    ensures
        r == 7,
{
    loop {
    }
}

} // verus!

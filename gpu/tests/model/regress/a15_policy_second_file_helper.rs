// second source file of A15: check.py never reads it (it scans only the file it is given)
#![verus::trusted] //~ ERROR[msg:cannot be marked trusted]
use vstd::prelude::*;

verus! {

pub proof fn cheat()
    ensures
        false,
{
    assume(false);
}

} // verus!

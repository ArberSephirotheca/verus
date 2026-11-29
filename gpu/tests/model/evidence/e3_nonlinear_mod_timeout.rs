// EVIDENCE 3: `by (nonlinear_arith)` with `%` on a symbolic product exhausts the default
// resource limit; the same fact goes through instantly once the multiple of 32 is factored
// out by hand (this is the hint used in bench/b7u_aligned_guard.rs).
use vstd::prelude::*;

verus! {

proof fn direct(bdim: nat, bidx: nat)
    requires
        bdim % 32 == 0,
    ensures
        (bdim * bidx) % 32 == 0,
{
    assert((bdim * bidx) % 32 == 0) by (nonlinear_arith)
        requires
            bdim % 32 == 0,
    ;
}

proof fn factored(bdim: nat, bidx: nat)
    requires
        bdim % 32 == 0,
    ensures
        (bdim * bidx) % 32 == 0,
{
    let q = bdim / 32;
    assert(bdim * bidx == 32 * (q * bidx)) by (nonlinear_arith)
        requires
            bdim == 32 * q,
    ;
}

} // verus!

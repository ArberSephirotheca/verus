// SV1  PROBES: is the contract of the square root contradictory, or does it prove too much?
//      -> rejected
//
// Each function uses the new operation. Every assertion marked below must FAIL; the ones
// marked "holds" must not.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

// the root is named, and nothing is contradictory
pub fn p_root(x: f32)
    opens_invariants none
{
    let r = f_sqrt(x);
    assert(r == fsqrt(x));  // holds
    assert(false);  //~ ERROR[msg:assertion failed]
}

// one operand, one result
pub fn p_twice(x: f32)
    opens_invariants none
{
    let r = f_sqrt(x);
    let s = f_sqrt(x);
    assert(r == s);  // holds
}

// the root is named, not computed: of no float is it known what its root is
pub proof fn p_not_computed() {
    assert(fsqrt(4.0f32) == 2.0f32);  //~ ERROR[msg:assertion failed]
}

// no law relates it to the product
pub proof fn p_no_square(x: f32) {
    assert(fmul(fsqrt(x), fsqrt(x)) == x);  //~ ERROR[msg:assertion failed]
}

pub proof fn p_no_root_of_a_square(x: f32) {
    assert(fsqrt(fmul(x, x)) == x);  //~ ERROR[msg:assertion failed]
}

// two floats may have one root, and nothing says that they have
pub proof fn p_not_injective(x: f32, y: f32)
    requires
        fsqrt(x) == fsqrt(y),
{
    assert(x == y);  //~ ERROR[msg:assertion failed]
}

pub proof fn p_not_constant(x: f32, y: f32)
    requires
        x != y,
{
    assert(fsqrt(x) == fsqrt(y));  //~ ERROR[msg:assertion failed]
}

// nor is it one of the operations that were there
pub proof fn p_not_another_operation(x: f32) {
    assert(fsqrt(x) == fexp2(x));  //~ ERROR[msg:assertion failed]
}

} // verus!

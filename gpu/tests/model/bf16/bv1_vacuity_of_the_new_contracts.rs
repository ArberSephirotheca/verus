// BV1  PROBES: is a contract of the conversions contradictory, or does it prove too much?
//      -> rejected
//
// Each function uses the new operations under their preconditions. Every assertion marked
// below must FAIL; the ones marked "holds" must not.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

// the conversion to 16 bits: its result has 16 bits, and nothing is contradictory
pub fn p_to(x: f32)
    opens_invariants none
{
    let h = f_to_bf16(x);
    assert(h <= 0xffff);  // holds
    assert(h == bf16_of_f32(x));  // holds
    assert(false);  //~ ERROR[msg:assertion failed]
}

// the conversion from 16 bits
pub fn p_from(h: u32)
    requires
        h <= 0xffff,
    opens_invariants none
{
    let f = bf16_to_f(h);
    assert(f == f32_of_bf16(h));  // holds
    assert(false);  //~ ERROR[msg:assertion failed]
}

// two floats may have one pattern, and nothing says that they have
pub proof fn p_not_injective(x: f32, y: f32)
    requires
        bf16_of_f32(x) == bf16_of_f32(y),
{
    assert(x == y);  //~ ERROR[msg:assertion failed]
}

// two patterns are not known to stand for different floats, nor for the same
pub proof fn p_patterns(g: u32, h: u32)
    requires
        g != h,
        g <= 0xffff,
        h <= 0xffff,
{
    assert(f32_of_bf16(g) != f32_of_bf16(h));  //~ ERROR[msg:assertion failed]
}

// the pattern of a float is not its upper 16 bits by assumption
pub proof fn p_not_truncation(x: f32) {
    assert(bf16_of_f32(x) == f32_to_bits(x) >> 16);  //~ ERROR[msg:assertion failed]
}

// the three lemmas together prove nothing false
pub proof fn p_lemmas(x: f32, lo: u32, hi: u32, w: u32) {
    lemma_bf16_is_16_bits(x);
    lemma_half_of_pack16(lo, hi);
    lemma_half_of_pack16(bf16_of_f32(x), hi);
    lemma_half_is_16_bits(w, 0);
    lemma_half_is_16_bits(w, 1);
    assert(half(pack16(bf16_of_f32(x), hi), 0) == bf16_of_f32(x));  // holds
    assert(false);  //~ ERROR[msg:assertion failed]
}

} // verus!

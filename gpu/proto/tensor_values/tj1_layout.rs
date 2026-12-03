// TJ1  the layout of the model is the layout of PTX (a proof, no kernel).
//
// PTX says, for a lane and one of its elements, which row and column of the matrix the
// element is (`a_row`, `a_col`, `b_row`, `b_col` below are that text; for C and D the model
// has it as `mma_row`, `mma_col`). The model says, for a row and a column, which lane holds
// the element and where (`mma_a`, `mma_b`, `mma_c`). Proved here: the two agree, and every
// element of every matrix is held by exactly one lane in exactly one place. So `mma_d`, which
// collects a row of A and a column of B through the model's reading, collects the elements
// that the lanes hold according to PTX.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

// ---- PTX ISA, "Matrix Fragments for mma.m16n8k16 with floating point type"
//      groupID = %laneid >> 2, threadID_in_group = %laneid % 4
/// row = groupID for ai where 0 <= i < 2 || 4 <= i < 6; groupID + 8 otherwise
pub open spec fn a_row(lane: nat, i: nat) -> int {
    lane / 4 + (if i < 2 || (4 <= i && i < 6) { 0int } else { 8 })
}

/// col = threadID_in_group * 2 + (i & 1) for ai where i < 4; ... + 8 for ai where i >= 4
pub open spec fn a_col(lane: nat, i: nat) -> int {
    (lane % 4) * 2 + i % 2 + (if i < 4 { 0int } else { 8 })
}

/// row = threadID_in_group * 2 + (i & 1) for bi where i < 2; ... + 8 for bi where i >= 2
pub open spec fn b_row(lane: nat, i: nat) -> int {
    (lane % 4) * 2 + i % 2 + (if i < 2 { 0int } else { 8 })
}

/// col = groupID
pub open spec fn b_col(lane: nat, i: nat) -> int {
    (lane / 4) as int
}

/// Element a_i of lane `lane`: register i / 2, the lower half first.
pub open spec fn a_of(run: Run, warp: nat, pos: nat, lane: nat, i: nat) -> u32 {
    half(run.mma_operand(warp, pos, lane, i / 2), i % 2)
}

pub open spec fn b_of(run: Run, warp: nat, pos: nat, lane: nat, i: nat) -> u32 {
    half(run.mma_operand(warp, pos, lane, 4 + i / 2), i % 2)
}

pub open spec fn c_of(run: Run, warp: nat, pos: nat, lane: nat, i: nat) -> f32 {
    f32_of_bits(run.mma_operand(warp, pos, lane, 6 + i))
}

/// What PTX calls a_i of a lane is what the model reads at that row and column.
pub proof fn a_agrees(run: Run, warp: nat, pos: nat, lane: nat, i: nat)
    requires
        lane < 32,
        i < 8,
    ensures
        0 <= a_row(lane, i) < 16,
        0 <= a_col(lane, i) < 16,
        mma_a(run, warp, pos, a_row(lane, i), a_col(lane, i)) == a_of(run, warp, pos, lane, i),
{
}

/// Every element of A is some a_i of some lane.
pub proof fn a_covered(r: int, k: int) -> (at: (nat, nat))
    requires
        0 <= r < 16,
        0 <= k < 16,
    ensures
        at.0 < 32,
        at.1 < 8,
        a_row(at.0, at.1) == r,
        a_col(at.0, at.1) == k,
{
    (
        ((r % 8) * 4 + (k % 8) / 2) as nat,
        ((if k >= 8 { 4int } else { 0 }) + (if r >= 8 { 2int } else { 0 }) + k % 2) as nat,
    )
}

pub proof fn b_agrees(run: Run, warp: nat, pos: nat, lane: nat, i: nat)
    requires
        lane < 32,
        i < 4,
    ensures
        0 <= b_row(lane, i) < 16,
        0 <= b_col(lane, i) < 8,
        mma_b(run, warp, pos, b_row(lane, i), b_col(lane, i)) == b_of(run, warp, pos, lane, i),
{
}

pub proof fn b_covered(k: int, j: int) -> (at: (nat, nat))
    requires
        0 <= k < 16,
        0 <= j < 8,
    ensures
        at.0 < 32,
        at.1 < 4,
        b_row(at.0, at.1) == k,
        b_col(at.0, at.1) == j,
{
    ((j * 4 + (k % 8) / 2) as nat, ((if k >= 8 { 2int } else { 0 }) + k % 2) as nat)
}

pub proof fn c_agrees(run: Run, warp: nat, pos: nat, lane: nat, i: nat)
    requires
        lane < 32,
        i < 4,
    ensures
        0 <= mma_row(lane, i) < 16,
        0 <= mma_col(lane, i) < 8,
        mma_c(run, warp, pos, mma_row(lane, i), mma_col(lane, i)) == c_of(run, warp, pos, lane, i),
{
}

pub proof fn c_covered(r: int, j: int) -> (at: (nat, nat))
    requires
        0 <= r < 16,
        0 <= j < 8,
    ensures
        at.0 < 32,
        at.1 < 4,
        mma_row(at.0, at.1) == r,
        mma_col(at.0, at.1) == j,
{
    (((r % 8) * 4 + j / 2) as nat, ((if r >= 8 { 2int } else { 0 }) + j % 2) as nat)
}

} // verus!

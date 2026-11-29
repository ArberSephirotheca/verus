// A14  AUDIT PROBE: is any trusted contract of gpu.rs contradictory? Each function calls one
//      trusted operation under its precondition and then asserts `false`. If the operation's
//      postcondition (together with the entry hypotheses) were inconsistent, the assertion
//      would verify. Every assertion below must FAIL. The last function repeats the two
//      operand facts of one lane at two schedule positions and at one position via shfl.
// PORT of redteam-audit/a14_vacuity_of_trusted_specs.rs (a CONTROL, not an attack) to the
// repaired library: header changed, and three functions added at the end for the operations
// the repair introduced or changed (alloc_shared, the grid part of `quiescent`).
use crate::gpu::*;
use vstd::prelude::*;

verus! {

#[verifier::block(convergent)]
pub fn p_sync_threads<K: Protocol>(th: &mut Thread<K>)
    requires
        old(th)@.block_ev(BlockEv::Sync),
{
    th.sync_threads();
    assert(false); //~ ERROR[msg:assertion failed]
}

#[verifier::block(convergent)]
pub fn p_sync_warp<K: Protocol>(th: &mut Thread<K>)
    requires
        old(th)@.warp_ev(WarpEv::Sync),
{
    th.sync_warp();
    assert(false); //~ ERROR[msg:assertion failed]
}

#[verifier::block(convergent)]
pub fn p_uniform_block<K: Protocol>(th: &mut Thread<K>, c: bool)
    requires
        old(th)@.block_ev(BlockEv::Guard(c)),
{
    let r = th.uniform_block(c);
    assert(false); //~ ERROR[msg:assertion failed]
}

#[verifier::block(convergent)]
pub fn p_uniform_warp<K: Protocol>(th: &mut Thread<K>, c: bool)
    requires
        old(th)@.warp_ev(WarpEv::Guard(c)),
{
    let r = th.uniform_warp(c);
    assert(false); //~ ERROR[msg:assertion failed]
}

#[verifier::block(convergent)]
pub fn p_shfl<K: Protocol>(th: &mut Thread<K>, v: u32)
    requires
        old(th)@.warp_ev(WarpEv::Shfl),
        old(th)@.operand_ok(old(th)@.lane(), v),
        old(th)@.launch.wf(),
        old(th)@.tid < old(th)@.launch.bdim,
{
    let me = th.thread_idx() % 32;
    let r = th.shfl(v, me);
    assert(r == v);  // own lane: holds
    assert(false); //~ ERROR[msg:assertion failed]
}

#[verifier::block(convergent)]
pub fn p_shfl_xor<K: Protocol>(th: &mut Thread<K>, v: u32)
    requires
        old(th)@.warp_ev(WarpEv::ShflXor),
        old(th)@.operand_ok(old(th)@.lane(), v),
        old(th)@.launch.wf(),
        old(th)@.tid < old(th)@.launch.bdim,
{
    let r = th.shfl_xor(v, 1);
    assert(false); //~ ERROR[msg:assertion failed]
}

#[verifier::block(convergent)]
pub fn p_reduce<K: Protocol>(th: &mut Thread<K>, v: u32)
    requires
        old(th)@.warp_ev(WarpEv::Reduce),
        old(th)@.operand_ok(old(th)@.lane(), v),
        old(th)@.launch.wf(),
        old(th)@.tid < old(th)@.launch.bdim,
        old(th)@.launch.bdim == 32,
{
    let r = th.reduce_sum(v);
    assert(false); //~ ERROR[msg:assertion failed]
}

#[verifier::block(convergent)]
pub fn p_read_twice<K: Protocol>(th: &mut Thread<K>, b: &Buf)
    requires
        0 < b.len(),
        old(th)@.may_read(b.id(), 0),
        old(th)@.quiescent(b.id(), 0),
{
    let x = b.read(0, th);
    let y = b.read(0, th);
    assert(x == y);  // quiescent cell: holds
    assert(false); //~ ERROR[msg:assertion failed]
}

#[verifier::block(convergent)]
pub fn p_write_then_read<K: Protocol>(th: &mut Thread<K>, b: &Buf)
    requires
        0 < b.len(),
        old(th)@.may_write(b.id(), 0),
{
    b.write(0, 5, th);
    let y = b.read(0, th);
    assert(false); //~ ERROR[msg:assertion failed]
}

#[verifier::block(convergent)]
pub fn p_two_shuffles<K: Protocol>(th: &mut Thread<K>)
    requires
        old(th)@.warp_ev(WarpEv::Shfl),
        old(th)@.warp_step().warp_ev(WarpEv::Shfl),
        old(th)@.operand_ok(old(th)@.lane(), 0),
        old(th)@.warp_step().operand_ok(old(th)@.lane(), 1),
        old(th)@.launch.wf(),
        old(th)@.tid < old(th)@.launch.bdim,
{
    let me = th.thread_idx() % 32;
    let r0 = th.shfl(0, me);
    let r1 = th.shfl(1, me);
    assert(false); //~ ERROR[msg:assertion failed]
}

pub fn p_alloc_two()
{
    let mut dev = Device::new();
    let a = dev.alloc(4);
    let b = dev.alloc(4);
    assert(a.id() != b.id());  // holds
    assert(false); //~ ERROR[msg:assertion failed]
}

pub fn p_alloc_shared_and_global()
{
    let mut dev = Device::new();
    let a = dev.alloc(4);
    let s = dev.alloc_shared(4);
    assert(a.id() != s.id());  // holds
    assert(s.shared() && !a.shared());  // holds
    assert(false); //~ ERROR[msg:assertion failed]
}

// a GLOBAL cell that is quiescent on a grid: the hypothesis speaks about every other block
#[verifier::block(convergent)]
pub fn p_read_global_on_grid<K: Protocol>(th: &mut Thread<K>, b: &Buf)
    requires
        0 < b.len(),
        !b.shared(),
        old(th)@.launch.wf(),
        old(th)@.launch.gdim == 3,
        old(th)@.may_read(b.id(), 0),
        old(th)@.quiescent(b.id(), 0),
{
    let x = b.read(0, th);
    assert(x == th@.launch.run.stable(b.id(), 0, th@.cphase, th@.bphase, th@.warp(), th@.wphase));  // holds
    assert(false); //~ ERROR[msg:assertion failed]
}

// without quiescence a read says nothing about the value
#[verifier::block(convergent)]
pub fn p_read_not_quiescent<K: Protocol>(th: &mut Thread<K>, b: &Buf)
    requires
        0 < b.len(),
        old(th)@.may_read(b.id(), 0),
{
    let x = b.read(0, th);
    assert(x == th@.launch.run.stable(b.id(), 0, th@.cphase, th@.bphase, th@.warp(), th@.wphase)); //~ ERROR[msg:assertion failed]
}

} // verus!

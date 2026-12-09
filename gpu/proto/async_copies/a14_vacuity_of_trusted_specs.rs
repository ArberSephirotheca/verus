// A14  AUDIT PROBE: is any trusted contract of gpu.rs contradictory? Each function calls one
//      trusted operation under its precondition and then asserts `false`. If the operation's
//      postcondition (together with the entry hypotheses) were inconsistent, the assertion
//      would verify. Every assertion below must FAIL. The last function repeats the two
//      operand facts of one lane at two schedule positions and at one position via shfl.
// PORT of redteam-audit/a14_vacuity_of_trusted_specs.rs (a CONTROL, not an attack) to the
// repaired library: header changed, and three functions added at the end for the operations
// the repair introduced or changed (alloc_shared, the grid part of `quiescent`).
//
// PROPOSAL (asynchronous copies): a copy of gpu/tests/model/regress/a14_vacuity_of_trusted_specs.rs with one more hypothesis in
// each function that loads, stores or executes a block barrier for a kernel it does not
// know: the kernel issues no copies, or the cell is not one of a copy in flight.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

#[verifier::block(convergent)]
pub fn p_sync_threads<K: Protocol>(th: &mut Thread<K>)
    requires
        old(th)@.block_ev(BlockEv::Sync),
        old(th).keeps_promise(),
        old(th)@.kernel.async_copies() ==> old(th).flights_declared(old(th)@.bphase + 1),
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
        old(th)@.kernel.async_copies() ==> !old(th).lands_in(b.id(), 0),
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
        old(th)@.kernel.async_copies() ==> !old(th).lands_in(b.id(), 0) && !old(th).feeds(b.id(), 0),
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
        old(th)@.kernel.async_copies() ==> !old(th).lands_in(b.id(), 0),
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
        old(th)@.kernel.async_copies() ==> !old(th).lands_in(b.id(), 0),
        old(th)@.may_read(b.id(), 0),
{
    let x = b.read(0, th);
    assert(x == th@.launch.run.stable(b.id(), 0, th@.cphase, th@.bphase, th@.warp(), th@.wphase)); //~ ERROR[msg:assertion failed]
}

// ---- the operations of the rule for values (RFC 0005)
// a store, then a load of the same cell that nobody else can have stored to
#[verifier::block(convergent)]
pub fn p_store_then_load<K: Protocol>(th: &mut Thread<K>, b: &Buf)
    requires
        0 < b.len(),
        old(th)@.kernel.async_copies() ==> !old(th).lands_in(b.id(), 0) && !old(th).feeds(b.id(), 0),
        old(th)@.may_write(b.id(), 0),
        old(th)@.undisturbed(b.id(), 0),
{
    b.write(0, 5, th);
    let y = b.read(0, th);
    assert(y == 5);  // holds
    assert(false); //~ ERROR[msg:assertion failed]
}

// the step of a phase that the thread has left, for every cell
#[verifier::block(convergent)]
pub fn p_left_phase<K: Protocol>(th: &mut Thread<K>, buf: Ghost<nat>, i: Ghost<int>, j: Ghost<int>)
    requires
        old(th)@.launch.wf(),
        old(th)@.kernel.pre(old(th)@.launch),
        2 <= old(th)@.bphase,
        old(th)@.block_phases_only(),
{
    th.left_phase(Ghost(0), buf, i);
    th.left_phase(Ghost(0), buf, j);
    th.left_phase(Ghost(1), buf, i);
    assert(false); //~ ERROR[msg:assertion failed]
}

// a launch with what it does to memory, on an arbitrary kernel, then the contents
pub fn p_launch_v<K: Kernel + Sync>(dev: &mut Device, k: &K, b: &Buf)
    requires
        forall|l: Launch| l.gdim == 1 && l.bidx == 0 && l.bdim == 32 && l.cdim == 1 ==> #[trigger] k.pre(l),
        footprint_within(*k, 1, 1, 32, old(dev).allocated()),
        forall|l: Launch|
            l.gdim == 1 && l.bidx == 0 && l.bdim == 32 && l.cdim == 1 ==> (#[trigger] k.last_phase(l)) is Some && k.csched(
                l.cluster(),
            ).len() == 0,
        old(dev).allocated().contains(b.id()),
        !b.shared(),
        1 < b.len(),
{
    dev.upload(b, 0, 7);
    let run = launch_v(dev, k, 32);
    let x = dev.download(b, 0);
    dev.upload(b, 1, 9);
    let y = dev.download(b, 1);
    assert(y == 9);  // holds
    assert(false); //~ ERROR[msg:assertion failed]
}

} // verus!

// AV1  PROBES: is a contract of the rule for asynchronous copies contradictory, or does it prove too much?
//      -> rejected
//
// Each function calls the new operations under their preconditions, for an arbitrary kernel.
// Every assertion marked below must FAIL; the ones marked "holds" must not.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

// a copy: it is in flight afterwards, and nothing is contradictory
pub fn p_copy<K: Protocol>(th: &mut Thread<K>, s: &Buf, x: &Buf)
    requires
        old(th)@.kernel.async_copies(),
        old(th)@.block_phases_only(),
        s.shared(),
        !x.shared(),
        0 < s.len(),
        0 < x.len(),
        old(th).declares(old(th)@.bphase, s.id(), 0, x.id(), 0),
        !old(th).lands_in(s.id(), 0),
        !old(th).feeds(s.id(), 0),
        !old(th).lands_in(x.id(), 0),
    opens_invariants none
{
    let v = s.cp_async(0, x, 0, th);
    assert(th.lands_in(s.id(), 0));  // holds
    assert(th.feeds(x.id(), 0)) by {
        assert(th.flights().contains_key((s.id(), 0int)));
    }  // holds
    assert(false); //~ ERROR[msg:assertion failed]
}

// without a fact about the source, the value of the copy is not known
pub fn p_value_unknown<K: Protocol>(th: &mut Thread<K>, s: &Buf, x: &Buf)
    requires
        old(th)@.kernel.async_copies(),
        old(th)@.block_phases_only(),
        s.shared(),
        !x.shared(),
        0 < s.len(),
        0 < x.len(),
        old(th).declares(old(th)@.bphase, s.id(), 0, x.id(), 0),
        old(th).flights() == Map::<(nat, int), Flight>::empty(),
    opens_invariants none
{
    let v = s.cp_async(0, x, 0, th);
    assert(v@ == th@.launch.run.at(x.id(), 0, th@.cphase, th@.bphase)); //~ ERROR[msg:assertion failed]
}

// commit and wait: the copy is no longer in flight, the thread loads what the copy stored,
// and nothing is contradictory
pub fn p_commit_wait_load<K: Protocol>(th: &mut Thread<K>, s: &Buf, x: &Buf)
    requires
        old(th)@.kernel.async_copies(),
        old(th)@.block_phases_only(),
        s.shared(),
        !x.shared(),
        0 < s.len(),
        0 < x.len(),
        old(th).declares(old(th)@.bphase, s.id(), 0, x.id(), 0),
        old(th).flights() == Map::<(nat, int), Flight>::empty(),
        old(th)@.may_read(s.id(), 0),
        old(th)@.undisturbed(s.id(), 0),
    opens_invariants none
{
    let v = s.cp_async(0, x, 0, th);
    th.cp_async_commit();
    th.cp_async_wait(0);
    assert(!th.lands_in(s.id(), 0));  // holds
    let r = s.read(0, th);
    assert(r == v@);  // holds
    assert(false); //~ ERROR[msg:assertion failed]
}

// a wait does not complete a copy that is in no group, or in one of the most recent groups
pub fn p_wait_keeps<K: Protocol>(th: &mut Thread<K>, s: &Buf, x: &Buf)
    requires
        old(th)@.kernel.async_copies(),
        old(th)@.block_phases_only(),
        s.shared(),
        !x.shared(),
        0 < s.len(),
        0 < x.len(),
        old(th).declares(old(th)@.bphase, s.id(), 0, x.id(), 0),
        old(th).flights() == Map::<(nat, int), Flight>::empty(),
    opens_invariants none
{
    let v = s.cp_async(0, x, 0, th);
    th.cp_async_wait(0);
    assert(th.lands_in(s.id(), 0));  // holds: not committed
    th.cp_async_commit();
    th.cp_async_wait(1);
    assert(th.lands_in(s.id(), 0));  // holds: the most recent group
    th.cp_async_commit();
    th.cp_async_wait(1);
    assert(!th.lands_in(s.id(), 0));  // holds: an empty group counts
    assert(false); //~ ERROR[msg:assertion failed]
}

// a commit alone completes nothing
pub fn p_commit_alone<K: Protocol>(th: &mut Thread<K>, s: &Buf, x: &Buf)
    requires
        old(th)@.kernel.async_copies(),
        old(th)@.block_phases_only(),
        s.shared(),
        !x.shared(),
        0 < s.len(),
        0 < x.len(),
        old(th).declares(old(th)@.bphase, s.id(), 0, x.id(), 0),
        old(th).flights() == Map::<(nat, int), Flight>::empty(),
    opens_invariants none
{
    let v = s.cp_async(0, x, 0, th);
    th.cp_async_commit();
    assert(!th.lands_in(s.id(), 0)); //~ ERROR[msg:assertion failed]
}

// before its wait a copy is not one of the thread's stores: the thread leaves the
// destination as it found it
pub fn p_not_stored_before_wait<K: Protocol>(th: &mut Thread<K>, s: &Buf, x: &Buf)
    requires
        old(th)@.kernel.async_copies(),
        old(th)@.block_phases_only(),
        s.shared(),
        !x.shared(),
        0 < s.len(),
        0 < x.len(),
        old(th).declares(old(th)@.bphase, s.id(), 0, x.id(), 0),
        old(th).flights() == Map::<(nat, int), Flight>::empty(),
        old(th).stores() == Map::<(nat, int), u32>::empty(),
    opens_invariants none
{
    let v = s.cp_async(0, x, 0, th);
    th.cp_async_commit();
    assert(!th.stores().contains_key((s.id(), 0int)));  // holds
    assert(th.leaves(s.id(), 0) == v@); //~ ERROR[msg:assertion failed]
}

// a barrier completes nothing either
#[verifier::block(convergent)]
pub fn p_barrier<K: Protocol>(th: &mut Thread<K>, s: &Buf, x: &Buf)
    requires
        old(th)@.kernel.async_copies(),
        old(th)@.block_phases_only(),
        s.shared(),
        !x.shared(),
        0 < s.len(),
        0 < x.len(),
        old(th).declares(old(th)@.bphase, s.id(), 0, x.id(), 0),
        old(th).declares(old(th)@.bphase + 1, s.id(), 0, x.id(), 0),
        old(th).flights() == Map::<(nat, int), Flight>::empty(),
        old(th)@.block_ev(BlockEv::Sync),
        old(th).keeps_promise(),
        // the kernel promises nothing about the destination in this phase
        forall|v: u32| #[trigger]
            old(th)@.kernel.next(old(th)@.launch, old(th)@.cphase, old(th)@.bphase, s.id(), 0, v),
{
    let v = s.cp_async(0, x, 0, th);
    th.cp_async_commit();
    th.sync_threads();
    assert(th.lands_in(s.id(), 0));  // holds
    assert(false); //~ ERROR[msg:assertion failed]
}

} // verus!

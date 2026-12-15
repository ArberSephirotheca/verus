// QJ1  the rule for queued copies, proved on an explicit model of a device with one queue.
//
// The model: device memory, host buffers, and a queue of operations (a copy from a host buffer,
// a copy to one, a launch). At any moment the device may run the operation at the front of the
// queue, or the host may take its next step: queue an operation, or write to a host buffer. A
// launch is any function of the memory; that the memory after a launch is a function of the
// memory before it is the launch's own contract, not a claim of this file.
//
// What is proved. Call a state `settled` when the rest of the queue has run. If the host never
// touches a buffer that the queue holds (`allowed`), then
//   every_interleaving   for every order in which the device gets ahead, the settled state is the
//                        one of a device that runs each operation inside the host's call. That is
//                        what `Device::mem` says;
//   what_the_host_reads  a buffer that the queue does not hold has its settled contents now: what
//                        `Queued::wait` returns;
//   rule_needed          without `allowed` this is false: the buffer refilled too early.
//
// What is NOT proved here and stays an assumption: that the device runs one operation at a time
// in the order of the calls, and that `wait` returns only after its copy has run.
use vstd::prelude::*;

verus! {

/// The cells of all global buffers, numbered.
pub type Mem = spec_fn(int) -> u32;

pub type Hosts = Map<nat, Seq<u32>>;

pub enum Op {
    In { h: nat, at: int },
    Out { h: nat, at: int },
    Launch { f: spec_fn(Mem) -> Mem },
}

pub enum Step {
    /// The device runs the operation at the front of the queue.
    Device,
    /// The host queues an operation.
    Queue(Op),
    /// The host writes to a host buffer.
    Write { h: nat, i: int, v: u32 },
}

pub struct State {
    pub mem: Mem,
    pub hosts: Hosts,
    pub queue: Seq<Op>,
}

/// What one operation does, at the moment the device runs it.
pub open spec fn run(s: (Mem, Hosts), op: Op) -> (Mem, Hosts) {
    let (mem, hosts) = s;
    match op {
        Op::In { h, at } => (
            |c: int| if at <= c < at + hosts[h].len() { hosts[h][c - at] } else { mem(c) },
            hosts,
        ),
        Op::Out { h, at } => (mem, hosts.insert(h, Seq::new(hosts[h].len(), |k: int| mem(at + k)))),
        Op::Launch { f } => (f(mem), hosts),
    }
}

pub open spec fn run_all(s: (Mem, Hosts), queue: Seq<Op>) -> (Mem, Hosts)
    decreases queue.len(),
{
    if queue.len() == 0 { s } else { run_all(run(s, queue[0]), queue.drop_first()) }
}

pub open spec fn settled(s: State) -> (Mem, Hosts) {
    run_all((s.mem, s.hosts), s.queue)
}

pub open spec fn uses(op: Op, h: nat) -> bool {
    match op {
        Op::In { h: x, .. } => x == h,
        Op::Out { h: x, .. } => x == h,
        Op::Launch { .. } => false,
    }
}

/// The queue holds the host buffer `h`.
pub open spec fn held(queue: Seq<Op>, h: nat) -> bool {
    exists|k: int| 0 <= k < queue.len() && uses(#[trigger] queue[k], h)
}

/// The rule: the host queues and writes to buffers that the queue does not hold.
pub open spec fn allowed(s: State, step: Step) -> bool {
    match step {
        Step::Device => s.queue.len() > 0,
        Step::Queue(op) => forall|h: nat| #[trigger] uses(op, h) ==> s.hosts.contains_key(h) && !held(s.queue, h),
        Step::Write { h, i, v } => s.hosts.contains_key(h) && !held(s.queue, h),
    }
}

pub open spec fn next(s: State, step: Step) -> State {
    match step {
        Step::Device => {
            let (mem, hosts) = run((s.mem, s.hosts), s.queue[0]);
            State { mem, hosts, queue: s.queue.drop_first() }
        },
        Step::Queue(op) => State { queue: s.queue.push(op), ..s },
        Step::Write { h, i, v } => State { hosts: s.hosts.insert(h, s.hosts[h].update(i, v)), ..s },
    }
}

/// The same step on a device without a queue: an operation runs inside the host's call.
pub open spec fn eager(s: (Mem, Hosts), step: Step) -> (Mem, Hosts) {
    match step {
        Step::Device => s,
        Step::Queue(op) => run(s, op),
        Step::Write { h, i, v } => (s.0, s.1.insert(h, s.1[h].update(i, v))),
    }
}

pub open spec fn after(s: State, steps: Seq<Step>) -> State
    decreases steps.len(),
{
    if steps.len() == 0 { s } else { next(after(s, steps.drop_last()), steps.last()) }
}

pub open spec fn after_eager(s: (Mem, Hosts), steps: Seq<Step>) -> (Mem, Hosts)
    decreases steps.len(),
{
    if steps.len() == 0 { s } else { eager(after_eager(s, steps.drop_last()), steps.last()) }
}

pub open spec fn all_allowed(s: State, steps: Seq<Step>) -> bool
    decreases steps.len(),
{
    steps.len() > 0 ==> all_allowed(s, steps.drop_last()) && allowed(after(s, steps.drop_last()), steps.last())
}

proof fn run_all_push(s: (Mem, Hosts), queue: Seq<Op>, op: Op)
    ensures
        run_all(s, queue.push(op)) == run(run_all(s, queue), op),
    decreases queue.len(),
{
    let longer = queue.push(op);
    if queue.len() == 0 {
        assert(longer.drop_first() =~= Seq::<Op>::empty());
        reveal_with_fuel(run_all, 2);
    } else {
        assert(longer.drop_first() =~= queue.drop_first().push(op));
        run_all_push(run(s, queue[0]), queue.drop_first(), op);
    }
}

/// The rest of the queue neither reads nor writes a buffer that it does not hold.
proof fn not_held(s: (Mem, Hosts), queue: Seq<Op>, h: nat, new: Seq<u32>)
    requires
        s.1.contains_key(h),
        !held(queue, h),
    ensures
        run_all(s, queue).1.contains_key(h),
        run_all(s, queue).1[h] == s.1[h],
        run_all((s.0, s.1.insert(h, new)), queue) == (run_all(s, queue).0, run_all(s, queue).1.insert(h, new)),
    decreases queue.len(),
{
    if queue.len() > 0 {
        let op = queue[0];
        let rest = queue.drop_first();
        assert(!uses(queue[0], h));
        assert(!held(rest, h)) by {
            if held(rest, h) {
                let k = choose|k: int| 0 <= k < rest.len() && uses(#[trigger] rest[k], h);
                assert(uses(queue[k + 1], h));
            }
        }
        let changed = (s.0, s.1.insert(h, new));
        let (one, other) = (run(s, op), run(changed, op));
        assert(other.0 =~= one.0);
        assert(other.1 =~= one.1.insert(h, new));
        not_held(one, rest, h, new);
    }
}

proof fn one_step(s: State, step: Step)
    requires
        allowed(s, step),
    ensures
        settled(next(s, step)) == eager(settled(s), step),
{
    match step {
        Step::Device => {},
        Step::Queue(op) => run_all_push((s.mem, s.hosts), s.queue, op),
        Step::Write { h, i, v } => not_held((s.mem, s.hosts), s.queue, h, s.hosts[h].update(i, v)),
    }
}

pub proof fn every_interleaving(s: State, steps: Seq<Step>)
    requires
        all_allowed(s, steps),
    ensures
        settled(after(s, steps)) == after_eager(settled(s), steps),
    decreases steps.len(),
{
    if steps.len() > 0 {
        every_interleaving(s, steps.drop_last());
        one_step(after(s, steps.drop_last()), steps.last());
    }
}

pub proof fn what_the_host_reads(s: State, h: nat)
    requires
        s.hosts.contains_key(h),
        !held(s.queue, h),
    ensures
        s.hosts[h] == settled(s).1[h],
{
    not_held((s.mem, s.hosts), s.queue, h, s.hosts[h]);
}

/// The host queues a copy of a buffer that holds 3 and then writes 5 to it: the device may end
/// with 5, where a device that copies inside the call ends with 3.
pub proof fn rule_needed()
    ensures
        exists|s: State, step: Step|
            #![trigger next(s, step)]
            !allowed(s, step) && settled(next(s, step)).0 != eager(settled(s), step).0,
{
    let hosts = Map::<nat, Seq<u32>>::empty().insert(0, seq![3u32]);
    let op = Op::In { h: 0, at: 0 };
    let s = State { mem: |c: int| 0u32, hosts, queue: seq![op] };
    let step = Step::Write { h: 0, i: 0, v: 5 };
    assert(uses(s.queue[0], 0));
    assert(!allowed(s, step));
    reveal_with_fuel(run_all, 2);
    let n = next(s, step);
    assert(s.queue.drop_first() =~= Seq::<Op>::empty());
    assert(settled(n).0(0) == 5);
    assert(eager(settled(s), step).0(0) == 3);
}

} // verus!

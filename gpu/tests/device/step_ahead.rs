// The loop of an engine that stays one step ahead of the device (`gpu/tests/model/queue/
// qp2_a_step_ahead.rs`), run: page p of the cache begins with 100 + p, and step s reads page s % 8.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn read_page(pt: &Buf, cache: &Buf, o: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        pt.len() == 1,
        cache.len() == 256,
        o.len() == 32,
        pt[0] < 8,
{
    o[thread_idx()] = cache[pt[0] * 32 + thread_idx()];
}

/// The page that step `s` reads.
pub open spec fn page(s: int) -> int {
    s % 8
}

/// The 32 words of that page, as `dev` holds them.
pub open spec fn words(dev: Device, cache: &Buf, s: int) -> Seq<u32> {
    Seq::new(32, |k: int| dev.mem(cache.id(), page(s) * 32 + k))
}

/// Queue one step: the page table from `input`, the launch, the result to `output`.
fn queue_step(dev: &mut Device, pt: &Buf, cache: &Buf, o: &Buf, s: u32, input: HostBuf, output: HostBuf) -> (r: (Queued, Queued))
    requires
        old(dev).allocated().contains(pt.id()),
        old(dev).allocated().contains(cache.id()),
        old(dev).allocated().contains(o.id()),
        !pt.shared(),
        !cache.shared(),
        !o.shared(),
        pt.id() != cache.id(),
        pt.id() != o.id(),
        cache.id() != o.id(),
        pt.len() == 1,
        cache.len() == 256,
        o.len() == 32,
        input@.len() == 1,
        output@.len() == 32,
    ensures
        final(dev).allocated() == old(dev).allocated(),
        forall|i: int| #[trigger] final(dev).mem(cache.id(), i) == old(dev).mem(cache.id(), i),
        r.0@.len() == 1,
        r.1@ == words(*old(dev), cache, s as int),
{
    let mut input = input;
    input.set(0, s % 8);
    let queued_in = dev.copy_in(input, pt, 0);
    read_page::launch(dev, 1, 32, pt, cache, o);
    assert forall|k: int| 0 <= k < 32 implies #[trigger] dev.mem(o.id(), k) == words(*old(dev), cache, s as int)[k] by {
        assert(read_page::o_cell(0, k as nat));
    }
    let queued_out = dev.copy_out(o, 0, output);
    assert(queued_out@ =~= words(*old(dev), cache, s as int));
    (queued_in, queued_out)
}

pub fn engine(dev: &mut Device, pt: &Buf, cache: &Buf, o: &Buf, steps: u32)
    requires
        old(dev).allocated().contains(pt.id()),
        old(dev).allocated().contains(cache.id()),
        old(dev).allocated().contains(o.id()),
        !pt.shared(),
        !cache.shared(),
        !o.shared(),
        pt.id() != cache.id(),
        pt.id() != o.id(),
        cache.id() != o.id(),
        pt.len() == 1,
        cache.len() == 256,
        o.len() == 32,
        steps >= 1,
{
    let ghost before = *dev;
    let input = dev.alloc_host(1);
    let output = dev.alloc_host(32);
    let mut free_in = dev.alloc_host(1);
    let mut free_out = dev.alloc_host(32);
    let (mut ahead_in, mut ahead_out) = queue_step(dev, pt, cache, o, 0, input, output);
    for s in 1..steps
        invariant
            dev.allocated() == before.allocated(),
            dev.allocated().contains(pt.id()),
            dev.allocated().contains(cache.id()),
            dev.allocated().contains(o.id()),
            !pt.shared(),
            !cache.shared(),
            !o.shared(),
            pt.id() != cache.id(),
            pt.id() != o.id(),
            cache.id() != o.id(),
            pt.len() == 1,
            cache.len() == 256,
            o.len() == 32,
            forall|i: int| #[trigger] dev.mem(cache.id(), i) == before.mem(cache.id(), i),
            free_in@.len() == 1,
            free_out@.len() == 32,
            ahead_in@.len() == 1,
            ahead_out@ == words(before, cache, s - 1),
    {
        assert(words(*dev, cache, s as int) =~= words(before, cache, s as int));
        let (queued_in, queued_out) = queue_step(dev, pt, cache, o, s, free_in, free_out);
        // only now the step before: the device had this one to go on with
        free_out = ahead_out.wait();
        assert(free_out@ == words(before, cache, s - 1));
        let _first = free_out.get(0);
        free_in = ahead_in.wait();
        ahead_in = queued_in;
        ahead_out = queued_out;
    }
    let last = ahead_out.wait();
    assert(last@ == words(before, cache, steps - 1));
    let _first = last.get(0);
}

pub fn host() {
    let mut dev = Device::new();
    let pt = dev.alloc(1);
    let cache = dev.alloc(256);
    let o = dev.alloc(32);
    let mut p: u32 = 0;
    while p < 8
        invariant
            p <= 8,
            cache.len() == 256,
            !cache.shared(),
            dev.allocated() =~= set![pt.id(), cache.id(), o.id()],
        decreases 8 - p,
    {
        dev.upload(&cache, p * 32, 100 + p);
        p += 1;
    }
    engine(&mut dev, &pt, &cache, &o, 20);
}

} // verus!

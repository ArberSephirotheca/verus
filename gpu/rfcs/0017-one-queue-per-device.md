# RFC 0017: one queue per device, and the host memory that a queued copy holds

Status: proposed (2026-12-15). Nothing of it is in the trusted model. The rules are in a copy
of the model, `gpu/proto/queue/gpu_queue.rs` (the model and 125 lines;
`diff gpu/lib/gpu.rs gpu/proto/queue/gpu_queue.rs` shows them), and the programs of
`gpu/proto/queue` are checked against that copy (`gpu/proto/queue/run.sh`). That a device has
one queue, and not several, is the maintainer's answer (2026-12-15) to the question this
started from.

## The problem

An engine does not wait for a step before it prepares the next. It queues the copies and the
launches of a step and goes on, and the device runs them when it gets there. Two steps, each
of which reads the page of a cache that a page table of one cell names:

```c
staging[0] = 3;                                      // step 1: the page of request A
cudaMemcpyAsync(pt, staging, 4, ..., stream);
read_page<<<1, 32, 0, stream>>>(pt, cache, o);
staging[0] = 5;                                      // step 2: the page of request B
```

`staging` is page-locked, so the copy reads it when its turn comes, and by then it holds 5:
step 1 reads the page of another request. `gpu/proto/queue/two_steps.cu` is this program with
an earlier step of about 24 ms in the queue, run 20 times in each of four ways on a device of
compute capability 11.0:

| the host | step 1 read | wrong | host free after |
|---|---|---|---|
| waits for the whole queue, then refills `staging` | page A | 0 of 20 | 25 ms |
| waits for the copy, then refills `staging` | page A | 0 of 20 | 24 ms |
| refills `staging` | page B | 20 of 20 | 0.04 ms |
| fills a second buffer for step 2 | page A | 0 of 20 | 0.04 ms |

The model has no word for the difference. Its host gives `upload` a value, and that is all
there is of host memory: the program in the third row cannot be written, and neither can the
fast one in the fourth. A backend that queued the calls of the model as it is would also have
to be told where that is allowed.

## What is proposed

### What the device holds

`Device::mem(buf, i)` is to be read as the contents of the cell **once everything that the
host has queued so far has run**. The launches and the copies of a `Device` run one after the
other, in the order in which the host calls them, and a call may return before they have run.

This changes a comment and no contract. A launch still starts from `old(dev).mem` and leaves
`final(dev).mem`, because what is in front of it in the queue has run when it starts. The
expansion of `kernel fn`, every contract it writes, and the specifications under `gpu/spec`
stay as they are. `upload` takes its value at the call. `download` waits for everything.

### Host memory that a copy holds

```rust
pub struct HostBuf { .. }            // an array of cells in page-locked host memory; h@ : Seq<u32>
impl HostBuf { fn len(&self); fn get(&self, i); fn set(&mut self, i, v); }

impl Device {
    pub fn alloc_host(&self, len: u32) -> (h: HostBuf)
        ensures h@.len() == len;

    pub fn copy_in(&mut self, h: HostBuf, b: &Buf, at: u32) -> (q: Queued)
        requires // `b` is a global buffer of this device with room for all of `h` from `at` on
        ensures
            q@ == h@,
            // the cells of `b` from `at` on hold h@, and nothing else has changed

    pub fn copy_out(&self, b: &Buf, at: u32, h: HostBuf) -> (q: Queued)
        requires // as above
        ensures
            q@.len() == h@.len(),
            forall|k: int| 0 <= k < h@.len() ==> q@[k] == self.mem(b.id(), at + k);
}

pub struct Queued { .. }             // a host buffer that a queued copy holds
impl Queued { pub fn wait(self) -> (h: HostBuf) ensures h@ == self@; }
```

A copy takes the host buffer away and gives a ticket. `wait` takes the ticket, waits until
that copy has run, and gives the buffer back. What the ticket says the buffer will hold is
fixed when the copy is queued: for a copy to the device what the host put there, for a copy
from the device what the device holds at that place of the queue.

The third row of the table is then not Rust (`QN1`):

```
error[E0382]: borrow of moved value: `staging`
```

and neither is a look at a result before it is there (`QN2`). The fourth row verifies (`QP1`).
`QP2` is the loop of an engine, for any number of steps: the host stays one step ahead of the
device with two buffers for the page table and two for the results, used in turn, queues step
`s` and only then waits for the result of step `s - 1`. It proves that the result of every
step is the page that the step asked for. Its loop, with the proof left out:

```rust
for s in 1..steps {
    let (queued_in, queued_out) = queue_step(dev, pt, cache, o, s, free_in, free_out);
    free_out = ahead_out.wait();          // the result of step s - 1
    let word = free_out.get(0);           // word == cache[page(s - 1) * 32]
    free_in = ahead_in.wait();
    ahead_in = queued_in;
    ahead_out = queued_out;
}
```

## Why the rule is right

`QJ1` proves it on an explicit model: device memory, host buffers, and a queue of copies and
launches. At any moment the device may run the operation at the front of the queue or the host
may take its next step. If the host never touches a buffer that the queue holds, then in every
interleaving

- the state in which the rest of the queue has run is the state of a device that runs each
  operation inside the host's call, which is what `mem` says;
- a buffer that the queue does not hold has its contents of that state already, which is what
  `wait` says.

Without the condition the first is false: the proof has the program above as its
counterexample. In the rules the condition is not a clause for the host to prove. It is the
ownership of the buffer, and Rust checks it.

## What is assumed

New in `ASSUMPTIONS.md` if this is accepted. The first two are CUDA's text, the others are
demands on a backend.

1. **Order.** The operations of a stream run in the order in which they were queued, and the
   next one finds what the one before left. The CUDA Programming Guide ("CUDA Stream
   Ordering"): "the order of execution of the operations in a stream is the same as the order
   in which those operations were enqueued"; "Memory operations (such as copies) are tracked
   by the runtime and will always complete before the next operation". The same section names
   two exceptions, and a backend must use neither: programmatic dependent launches, which let
   two kernels overlap, and the batched asynchronous copies.
2. **Completion.** `wait` returns after its copy has run. An error of an earlier operation may
   come to light only there ("These errors may not be propagated back to the user at run-time
   until the stream is synchronized"), so `wait` and `download` must look for one, and must
   not return if there is one: what they promise rests on everything before them.
3. **Arguments at the call.** A launch takes its arguments when it is called. This was true of
   a launch that returns when it is done, whatever the arguments are; it is a demand on one
   that is queued. In the kernel syntax the arguments are buffers and numbers, and CUDA copies
   those at the call. A kernel object written by hand can refer to a variable of the host:
   `QP3` verifies that the kernel stores the value from before the host changed it. A backend
   that cannot copy what such an object refers to must refuse it.
4. **A ticket that nobody waits for.** Safe Rust can drop a ticket, or forget it. No statement
   is lost, since nobody has the buffer. Its memory must not be given back before the copy has
   run.

Two `Device` values are two queues. That needs no rule: a launch or a copy may touch only
buffers of its own device, and a host buffer gets from one to the other through `wait`.

## What it does not do

- Several queues on one device, so that a copy runs beside a kernel. Two launches could then
  overlap, which needs a rule between launches like the one between the blocks of a grid.
- A look at a ticket without waiting. It would be one more operation and changes nothing here.
- Copies of a part of a host buffer, and host buffers of floats (a cell is its 32 bits, as
  everywhere in the model).
- Recorded CUDA graphs.
- Time. Nothing says that a call returns early; that it may is what the rule is for.

## What is checked

`gpu/proto/queue/run.sh`, against the copy of the model:

| item | | |
|---|---|---|
| `QJ1` | verifies | the proof above |
| `QP1` | verifies | step 2 prepared in a second buffer while step 1 may be queued |
| `QP2` | verifies | the loop that stays a step ahead, for any number of steps |
| `QP3` | verifies | arguments are taken at the call: a demand on a backend, see above |
| `QN1` | rejected | the buffer refilled while its copy is queued |
| `QN2` | rejected | the result read before it is there |
| `QN3` | rejected | one ticket waited for twice |
| `QN4` | rejected | a mutable borrow of the buffer kept across the copy |
| `QN5` | rejected | the result of a later step claimed of an earlier copy |
| `QN6` | rejected | a queued page table that is out of range, at the launch |
| `QN7` | rejected | copies past the end, of a shared array, of another device's buffer |
| `QN8`, `QN9` | rejected | a buffer or a ticket made by hand, or cloned |
| `QN10` | rejected | kernel code that reads a host buffer |
| `QV1` | rejected | probes: the contracts are not contradictory and do not prove too much |

The suites of `gpu/tests/model` and `gpu/tests/kernels` come out against the copy as they do
against the model (`run.sh --model`, `run.sh --kernels`).

## Decisions for the maintainer

1. **Does a copy take the buffer away, or borrow it?** Proposed: it takes it away. The other
   way is a ticket that borrows the buffer until it is waited for. It reads a little shorter
   for one step, and it is unsound: safe Rust may forget the ticket, and the borrow then ends
   while the copy is queued. Nor could a loop keep two such tickets in turn without a lifetime
   that covers the whole loop.
2. **Do `upload` and `download` stay?** Proposed: yes, as they are. Hosts that do not care
   about speed stay as short as they are, and no case and no specification changes.
3. **The names.** Proposed: `HostBuf`, `alloc_host`, `copy_in`, `copy_out`, `Queued`, `wait`.

If this is accepted, the 125 lines go into `gpu/lib/gpu.rs`, the programs become items of
`gpu/tests/model`, `ASSUMPTIONS.md` gets the four points above, and the prototype is deleted.
The expansion does not change. A backend is not part of this.

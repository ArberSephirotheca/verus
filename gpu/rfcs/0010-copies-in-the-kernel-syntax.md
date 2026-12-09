# RFC 0010: asynchronous copies in the kernel syntax

Status: proposed. The rule for copies is in the model (RFC 0009, accepted 2026-12-09). This
RFC is about the kernel syntax: what a `kernel fn` writes for a copy, and what the expansion
(`source/gpu_kernel`) finds out by itself. Two targets written by hand say what the
expansion is to write for the two examples below, `AT1` and `AT2` of
`gpu/tests/model/async_copies`; both verify against the model. Nothing is built yet.

## The question

A kernel written against the model says three things about its copies: that it issues
copies (`async_copies`); in its footprints, the two cells of every copy for every block
phase in which the copy is in flight; and, in a loop, which copies are in flight when an
iteration starts. In the kernel syntax the author writes no footprint and no phase.

The answer proposed: the author writes the three instructions, as in CUDA, and nothing
else. The expansion walks the body once, as it does today for the phases, and keeps the
list of the copies in flight; everything the model asks follows from that list.

## The syntax

```rust
cp_async(&s[i], &x[j]);   // cp.async.cg.shared.global [s + i], [x + j], 4
cp_async_commit();        // cp.async.commit_group
cp_async_wait(1);         // cp.async.wait_group 1
```

`s` is a shared array of the kernel (`shared_buf`), `x` a buffer argument, and the argument
of `cp_async_wait` a literal. `&s[i]` names a cell; it is accepted only as an argument of
`cp_async`, so a kernel still has no references to cells.

## Example 1: a copy in place of a load and a store

```rust
kernel fn rotate(x: &Buf, out: &Buf)
    requires
        block_dim() <= 64,
        grid_dim() * block_dim() <= x.len(),
        grid_dim() * block_dim() <= out.len(),
        grid_dim() * block_dim() <= u32::MAX,
{
    let s = shared_buf(64);
    let base = block_idx() * block_dim();
    cp_async(&s[thread_idx()], &x[base + thread_idx()]);
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    out[base + thread_idx()] = s[(thread_idx() + 1) % block_dim()];
}
```

The host learns what it learns of the kernel with `s[thread_idx()] = x[base + thread_idx()]`
in place of the three lines: after `rotate::launch(&mut dev, 2, 2, &x, &out)`,

    out[b * block_dim + t] == x[b * block_dim + (t + 1) % block_dim]        (x as before the launch)

The expansion differs from that kernel's in three places (`AT1`):

- the protocol says `async_copies`;
- the two cells of the copy are declared from the block phase of the issue to the block
  phase of the wait, here phase 0 to phase 0, and in every warp phase: their specification
  functions say `0 <= bp <= 0` and nothing of `wp`;
- the body calls `Buf::cp_async`, `Thread::cp_async_commit`, `Thread::cp_async_wait`.

The value needs nothing new. The model makes the copy the thread's store at the wait, with
the value the copy took at the issue, and that value is what a load of `x` returns there.

## Example 2: a loop that fetches one tile ahead

The shape of an attention kernel's loop over the tiles of keys and values.

```rust
kernel fn tiles(n: u32, x: &Buf, out: &Buf)
    requires
        block_dim() == 64,
        1 <= n,
        n <= 1000,
        n * 64 <= x.len(),
        grid_dim() * 64 <= out.len(),
        grid_dim() * 64 <= u32::MAX,
{
    let s0 = shared_buf(64);
    let s1 = shared_buf(64);
    let mut acc = 0u32;
    cp_async(&s0[thread_idx()], &x[thread_idx()]);                          // tile 0
    cp_async_commit();
    for t in 0..n {
        if t + 1 < n {                                                      // tile t + 1, ahead
            if (t + 1) % 2 == 0 {
                cp_async(&s0[thread_idx()], &x[(t + 1) * 64 + thread_idx()]);
            } else {
                cp_async(&s1[thread_idx()], &x[(t + 1) * 64 + thread_idx()]);
            }
        }
        cp_async_commit();
        cp_async_wait(1);                                                   // tile t is complete
        sync_threads();
        if t % 2 == 0 {
            acc = acc.wrapping_add(s0[(thread_idx() + 1) % 64]);
        } else {
            acc = acc.wrapping_add(s1[(thread_idx() + 1) % 64]);
        }
        sync_threads();                                                     // before the half is reused
    }
    out[block_idx() * 64 + thread_idx()] = acc;
}
```

What the walk finds, for one thread:

- before the loop: the copy of tile 0 is in flight, of group 0;
- in iteration `t`, after the commit: the copy that was in flight at the head is of group
  1, the copy of tile `t + 1` of group 0; `cp_async_wait(1)` ends the first;
- so at the head of iteration `t + 1` the copy of tile `t + 1` is in flight, of group 0:
  the head of an iteration looks the same for every `t > 0`;
- the copy of tile `t + 1` is issued in block phase `2t` and ended in block phase
  `2t + 2`, which the walk knows when it meets the wait of the next iteration.

From that the expansion writes (`AT2`, 19 functions, verified):

- the two cells of the copy of iteration `t`, declared for `2t <= bp <= 2t + 2`;
- for a copy and the load of another thread, a race lemma that asks whether the phase of
  the load is inside the interval of the copy. Here the copy of tile `t + 1` goes to the
  half that tile `t` is not in, which is what the lemma proves;
- the loop invariant: which copies are in flight at the head, as a function of `t`, in two
  cases, the first iteration and the later ones;
- in the body, after each of the three operations, the copies in flight; before a barrier,
  the site and iteration at which each of them is declared.

The author wrote none of it. `acc` is carried across barriers, so the host learns nothing
of `out` here without an invariant (RFC 0007, kind C); the kernel is checked for safety.

## What the expansion does

**The walk.** The state is the list of copies in flight. Each has the site that issued it,
the conditions and loop variables it is under, and its group (open, or the number of
commits since).

- `cp_async` adds a copy, of the open group.
- `cp_async_commit` closes the open group and ages the others by one.
- `cp_async_wait(n)` ends every copy of a group numbered `n` or more. The two sites of an
  ended copy get their interval of block phases: from the phase of the issue to the phase
  of this wait.
- A copy issued in a branch is in flight under the condition of the branch.
- A loop with barriers. The copies that an iteration issues and does not end are in flight
  at the head of the next one; at the head of the first iteration, the copies in flight
  before the loop. The body is walked with both, each under its case. Every copy at the
  head must be ended inside the iteration: a copy lives across one back edge, not two.
- After the loop: the copies before it if it may not run at all, and the copies of its last
  iteration.

**Footprints and race lemmas.** A copy has two sites, a store to its destination and a load
of its source, with an interval of block phases and no warp phase (the model asks for every
warp phase: a warp barrier does not end a copy). A race lemma of a pair with a copy has
the hypothesis that the phase of the other access is in the interval, or, for two copies,
that the intervals meet.

**Values.** A copy from a buffer that the kernel does not store to is followed like a store
of a load: the destination holds what the source held before the launch. A copy from a
buffer that the kernel stores to is not followed; the launch then says nothing of the cells
that depend on it, with the reason, as today for such a load.

**Errors.** The three obligations of the model are checked by Verus and reported under
their names, at the line that is wrong: a load of a cell a copy is in flight to
(`async-in-flight`), a kernel that ends with a copy it has not waited for
(`async-awaited`), another thread's access to a cell of a copy in flight (`race-free`,
with a message that names the copy). The expansion declares every copy where it is in
flight, so `async-footprint` is not an error an author can cause.

## What a kernel cannot contain at first

Each is rejected by name, and listed by `gpu/x capabilities`:

- `async-wait-form`: an argument of `cp_async_wait` that is not a literal.
- `async-conditional`: `cp_async_commit` or `cp_async_wait` under a condition, or in a loop
  without barriers. (`cp_async` under a condition is accepted.)
- `async-long-flight`: a copy that is in flight at the head of a loop iteration and that
  the iteration does not end.
- `async-loop`: `cp_async` in a loop without barriers, which issues a family of copies.
- `async-kind`: a destination that is not a shared array of the kernel, or a source that is
  not a buffer argument.

And what the model does not have (RFC 0009): zero fill, copies of more than four bytes in
one instruction, cluster barriers in a kernel with copies, `mbarrier`, bulk copies.

## The reference

Every case in the kernel syntax has a CUDA twin, and the record of what faial-subgroup says
about the twin. The commit of faial-subgroup that the records are of has no asynchronous
copies; its present tip has, for copies written as inline PTX
(`asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ..)`).

Proposed: until the records move to a commit with copies, a kernel with a copy has no twin,
which is the state of every kernel with a construct that has no C form in the twin emitter
today. The port's verdict on these cases then stands alone, checked by the items and their
markers. Moving the records is a separate step, because it records all cases again.

## Stages

1. Copies in straight-line code and under conditions; values followed. Example 1.
2. Loops with barriers and a copy in flight across the back edge. Example 2.
3. Families of copies: `cp_async` in a loop without barriers, and a copy of 16 bytes as
   four cells. The loop invariant then speaks of a set of copies indexed by the loop
   variable. This is what a real tile fetch needs, together with zero fill (a rule of the
   model, so an RFC of its own) and buffers of other types than `u32`.

## Left to decide

1. The spelling. Proposed: `cp_async(&s[i], &x[j])`, the form of the CUDA helpers. The
   alternative follows the model: `s.cp_async(i, x, j)`.
2. The reference: no twin for kernels with copies until the records move (proposed), or
   move the records to the tip of faial-subgroup first.
3. The stages and their order; stages 1 and 2 would be built on acceptance.

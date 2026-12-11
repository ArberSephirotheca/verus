# RFC 0013: what a buffer holds, in the launch contract

Status: accepted by the maintainer (2026-12-10), with the three choices as recommended: a
cell is written `pt[i]`; only a buffer argument that the kernel never stores to can be
named, and a clause about another buffer is refused by name; a kernel that is race free
because of a clause is recorded as an intended difference from the reference. Both stages
are in the expansion (`source/gpu_kernel`): the clause (stage 1), and what the host learns
about a store whose value, index or condition was loaded through such a buffer (stage 2).
The cases are `gpu/tests/kernels/contents` (`KR1` to `KR14`) and `KU7`. Nothing changed in
the trusted model. The targets that were written by hand before the build stay as items of
the model (`CT1` to `CT6`, `CTN1` to `CTN5` in `gpu/tests/model/contents`). This file keeps
what was decided and what is not built.

## The question

The `requires` of a kernel could speak of the launch (`block_dim()`, `grid_dim()`,
`block_idx()`), of the scalar parameters and of the lengths of the buffers. It could not
speak of what a buffer holds. A kernel that uses a loaded value as an index therefore had to
check it at run time, or was rejected:

- `KL7` (`loads/csr_row_sum.rs`) tests `j < nnz` in every iteration of its loop, because
  nothing in it says that the row pointers stay inside `val`;
- `KL2` (`loads/page_per_block.rs`) is rejected: its blocks store into the pages that a table
  names, which is race free only for a table without a page twice.

The attention kernel this port aims at first reads its keys and values through a page table.
Its author knows that every entry of the table is a page that exists, because the host built
the table. This RFC is about how the kernel says so, and who has to show it.

## The example

One warp scores 16 queries against 8 keys on the tensor cores (RFC 0012). The keys are not
in order: key `j` is in page `pt[j]` of `kv`.

```rust
kernel fn scores(q: &Buf, pt: &Buf, kv: &Buf, s: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        q.len() == 128,       // 16 queries of 16 elements of 16 bits, two to a cell
        pt.len() == 8,        // key j is in page pt[j]
        kv.len() == 4 * 8,    // four pages of one key: 16 elements, two to a cell
        s.len() == 128,       // 16 x 8 scores
        forall|j: int| 0 <= j < 8 ==> pt[j] < 4,
{
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [q[g * 8 + t], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
    let page = pt[g];
    let b = [kv[page * 8 + t], kv[page * 8 + t + 4]];
    let d = mma_bf16([0.0; 4], a, b);
    s[g * 8 + 2 * t] = d[0];
    s[g * 8 + 2 * t + 1] = d[1];
    s[(g + 8) * 8 + 2 * t] = d[2];
    s[(g + 8) * 8 + 2 * t + 1] = d[3];
}
```

The last clause of `requires` is the new thing. With it the two loads of `kv` are in bounds,
and the body has no test of `page`. With a clause one page too weak, `pt[j] <= 4`, the
kernel is rejected at those loads (`KR3`, on a smaller kernel).

The host builds the table, and the launch asks it for the clause:

```rust
let mut j: u32 = 0;
while j < 8
    invariant
        j <= 8,
        // (and that the four buffers belong to the device)
        forall|i: int| 0 <= i < j ==> dev.mem(pt.id(), i) == (3 * i) % 4,
    decreases 8 - j,
{
    dev.upload(&pt, j, (3 * j) % 4);          // key j is in page 3 * j mod 4
    j += 1;
}
scores::launch(&mut dev, 1, 32, &q, &pt, &kv, &s);
let r = uint_as_float(dev.download(&s, 9 * 8 + 3));
// qm, km: `q` and `kv` as they were before the launch; row(m, r): the 16 elements of row r
assert(r == mma_bf16_elem(9, 3, row(qm, 9), row(km, 1), 0.0f32));
```

The last line is what the host learns: the score of query 9 against key 3 is the device's
function of row 9 of `q` and of the key in page 1 of `kv`, which is where the table puts
key 3. A host that claims page 2 is rejected (`KR8`). A host that puts page 4 into an entry
of the table is refused the launch (`KR2`, on the smaller kernel `gather` of `KR1`):

```
error: launch of `gather`: the kernel requires `forall | i: int | 0 <= i < 8 ==> pt[i] < 4`,
       and this launch does not establish it for every block
```

`KR7` is this kernel, with this host and the lemma about the layout of the fragments that it
needs.

## What the author writes

In a clause of `requires`, `BUF[e]` is the cell `e` of the buffer argument `BUF` as the
launch finds it. `BUF` is a buffer that the kernel never stores to. A cell of a `&Buf` is a
`u32`, a cell of a `&Buf<f32>` a float, as in an `ensures` (RFC 0011). Everything else in
the clause is what a clause could have before: quantifiers, the launch queries, the
parameters, several buffers.

Refused, each with a message that says why:

- a cell of a buffer that the kernel stores to, by name (capability `stored-contents`,
  `KU7`);
- `old(pt)[i]`, the spelling of a specification inside the body: in `requires` the cell is
  `pt[i]`;
- a cell of a `__shared__` array: it is the kernel's own, every block gets its instance
  when it starts, and it holds nothing at the launch.

## What the kernel gets

Nobody stores to the buffer, so every load of the cell, by any thread of any block at any
time, returns that value. The clause is therefore a fact about every `pt[g]` that the body
loads:

- the bound of a load (`KR1`, `KR7`) or of a store (`KR4`) at an index that was loaded;
- the bound of a loop whose limits were loaded (`KR6`: the row sums of `KL7` with
  `forall|i: int| 0 <= i <= n ==> row[i] <= nnz` and no test in the loop);
- that an operation on a loaded value does not overflow, also where the inference has no
  name for the value (`KR10`: a sum of `x[j] + 1` in a loop);
- race freedom, also between blocks: `KR4` is the kernel of `KL2` with a clause in the place
  of its test of the page, and with
  `forall|i: int, j: int| 0 <= i < j < table.len() ==> table[i] != table[j]`. The proof
  that two blocks do not store to the same cell is the one the generator printed before.

Every load of a buffer that a clause names comes, in the expansion, with the step that shows
the model that nobody stores to the cell, so that the load is the value of the clause.

In a specification inside the body, `old(pt)[i]` (RFC 0007) names the same value, so an
assertion or an invariant can use the clause.

## What the host is asked

At every launch: the clause, of what the device holds at that moment. It is an ordinary
precondition of the generated `launch`, with the message above. How the host knows is its
own business:

- it uploaded the cells (`KR1`, `KR4`, `KR6`, `KR7`);
- an earlier launch wrote them. In `KR9` a kernel `assign` writes the table, its
  postcondition tells the host what every cell holds, the host shows the clause from that,
  and the launch of the kernel that loads through the table is accepted. No cell of the
  table is uploaded: the two kernels and the host are checked as one program.

## What the host learns

A buffer that the kernel never stores to holds, during the whole launch, what the device held
before it. So what a thread loaded from it is, for the host, a cell of the device before the
launch, and the postcondition of the generated `launch` is written with those cells. That
covers the value of a store, its index and its condition, and a loaded value that is itself
the index of a load.

The value. A gather through a page table:

```rust
kernel fn gather(pt: &Buf, kv: &Buf, out: &Buf)
    requires
        grid_dim() <= 2,
        block_dim() == 64,
        pt.len() == 8,
        kv.len() == 4 * 8,
        out.len() == 2 * 64,
        forall|i: int| 0 <= i < 8 ==> pt[i] < 4,
{
    let r = thread_idx() / 8;
    let c = thread_idx() % 8;
    out[block_idx() * 64 + thread_idx()] = kv[pt[r] * 8 + c];
}
```

Its launch says, for thread `t` of block `b`, with `old(dev)` the device before the launch:

```
final(dev).mem(out.id(), b * 64 + t)
    == old(dev).mem(kv.id(), old(dev).mem(pt.id(), t / 8) * 8 + t % 8)
```

In `KR1` the host puts row 1 in page 3 and the value 77 in cell 5 of that page, and after
the launch it reads 77 from the cell of thread 13 of block 1, which has row 1 and column 5:

```rust
dev.upload(&kv, 3 * 8 + 5, 77);
gather::launch(&mut dev, 2, 64, &pt, &kv, &out);
assert(gather::out_cell(1, 13));
let v = dev.download(&out, 64 + 13);
assert(v == 77);
```

A host that claims the value it put in page 1 is rejected (`KR11`). In `KR9` the table was
written by another kernel, and the host reads the result of the gather through it.

The index. In `KR4` block `b` stores into the page that `table[b]` names. The launch says
that the cell `old(dev).mem(table.id(), b) * 16 + t` holds `t`, and that a cell of `out`
which is that cell for no thread of no block holds what it held. The host of `KR4` reads the
5 that thread 5 of block 1 stored into its page, and the 9 that it had put into a page that
its table does not name. A host that claims a cell of a block's page to be as it was is
rejected (`KR12`).

The condition. In `KR13` thread `t` loads an index and stores `x[j]` only if `j < n`. The
launch says what the cell of the thread holds if `old(dev).mem(idx.id(), t) < n`, and that
the cell is as it was otherwise. A host that gives a thread an index that `x` does not have
and claims that it stored all the same is rejected (`KR14`).

Not followed, as before: a store whose index or condition depends on a value loaded from a
buffer that the kernel stores to, and a load at a loaded index from such a buffer or from a
shared array. What the host knows of such a cell depends on when the thread loaded it.

## Why nothing new is trusted

The model asks for the precondition of a kernel only of the runs that start from the
device's memory (`starts_from` in `launch_grid_v`, RFC 0006), and for such a run the value
that a cell nobody stores to has during the whole launch (`GridRun::stable`) is what the
device held. The expansion named every load of such a cell by that value already. So the
generator does two things:

1. it writes the cell `pt[j]` of the clause as that value;
2. it asks the host for the clause only of the runs that start from the device's memory.

If it did either wrongly, the generated `launch` or the kernel would not verify. Two
experiments of `gpu/tools/tamper.py` play that: a launch that does not ask the host for the
clause is rejected at the model's own precondition of a launch, and a contract written one
page weaker than the kernel says it, so that a wrong table passes, is rejected at the load.
The model does not rely on the generator refusing a clause about a buffer that the kernel
stores to, either: in `CTN3` (written by hand, the generator refuses it) the kernel stores
to the table, passes a barrier and loads through the table. The value of the clause is not
what that load returns, and the kernel is rejected at the load of `kv`.

What the host learns is a postcondition of the generated `launch`, proved in the expansion
from what the model says of a launch that ran: the run started from the device's memory, so
the value that a cell nobody stores to has during the launch is the cell of the device
before it. A third experiment plays a generator that follows a gather through the wrong
entry of the table, in the value of the store, in the lemma for its cell and in the
postcondition, so that a wrong claim of the host would follow: it is rejected where the
model asks a thread to leave the value that the kernel promises.

## Rejected

| Case | What | Rejected where |
|---|---|---|
| `KR2` | the host puts page 4 into an entry of the table | the launch, by the clause |
| `KR3` | the clause is `pt[i] <= 4` | the load of `kv` (bounds) |
| `KR5` | the host's table for `KR4` names a page twice | the launch, by the clause |
| `KR8` | the host claims the score against the key of another page | the host's assertion |
| `KR11` | the host of `KR1` claims the value that it put in another page | the host's assertion |
| `KR12` | the host of `KR4` claims that a cell of a block's page is as it was | the host's assertion |
| `KR14` | the host of `KR13` claims a store by a thread whose index is out of range | the host's assertion |
| `KU7` | the clause is about a buffer that the kernel stores to | the expansion, by name |

## The reference

The twin prints a clause that C cannot say as a comment, as it does for a clause about a
length, and the reference does not ask about bounds. Where a clause is why an access is in
bounds, the two agree, verdict and events (`KR1`, `KR6`, `KR10`, `KR13`). For the twin of
`KR4` the reference reports a race: nothing tells it that two entries of the table differ.
That is the row `KR4` of `gpu/tests/kernels/DISAGREEMENTS.md`, of class *intended*. `KR7`
has no twin (tensor cores), and of the two kernels of `KR9` the verdicts are compared and
the events are not, as for every case with two kernels. What a launch leaves in memory is
not a question the reference has: where only a claim of the host fails (`KR11`, `KR12`,
`KR14`), the port checks more.

## Decided

1. **The spelling** is `pt[i]`, not `old(pt)[i]`: a `requires` has only one moment to speak
   of.
2. **Which buffers**: only buffer arguments that the kernel never stores to, so that a
   clause has one meaning for the whole body. A clause about what a buffer that the kernel
   stores to holds at the launch (it would help a load before the first barrier and before
   any store to the cell) waits until a kernel needs it. `CT5` shows that it needs nothing
   new in the model.
3. **A kernel that is race free because of a clause** is a row of class *intended* in
   `gpu/tests/kernels/DISAGREEMENTS.md`. The reference is not changed for it.

## Not built

- A clause about a buffer that the kernel stores to (point 2 above).
- What the host learns where a loaded index or condition comes from a buffer that the
  kernel stores to, or where a table is first staged in shared memory (above).
- A value that a loop adds up from loaded cells (the row sums of `KR6`): the inference does
  not know a value computed in a loop, and the launch of that kernel says nothing about `y`.

## Not in this RFC

- Reasoning about contents by induction. A clause says what the kernel needs
  (`row[i] <= nnz` for every `i`), and how that follows from other facts (pointers that
  only grow) is the host's proof.

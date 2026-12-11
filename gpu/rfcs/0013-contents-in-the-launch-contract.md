# RFC 0013: what a buffer holds, in the launch contract

Status: proposed (2026-12-10). Nothing of it is in the expansion (`source/gpu_kernel`). It
changes nothing in the trusted model: six targets written by hand and five rejected variants
are items of the model (`CT1` to `CT6`, `CTN1` to `CTN5` in `gpu/tests/model/contents`), and
Verus accepts and rejects them against the model as it is today. Three choices at the end
are the maintainer's.

## The question

The `requires` of a kernel can speak of the launch (`block_dim()`, `grid_dim()`,
`block_idx()`), of the scalar parameters and of the lengths of the buffers. It cannot speak
of what a buffer holds. A kernel that uses a loaded value as an index therefore checks it at
run time, or is rejected:

- `KL7` (`loads/csr_row_sum.rs`) tests `j < nnz` in every iteration of its loop, because
  nothing says that the row pointers stay inside `val`;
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
kernel is rejected at those loads (`CTN2`, on a smaller kernel).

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
key 3. A host that claims page 2 is rejected (`CTN4`). A host that puts page 4 into an entry
of the table is refused the launch (`CTN1`, on the smaller kernel `gather` of `CT1`):

```
error: launch of `gather`: the kernel requires `forall | i: int | 0 <= i < 8 ==> pt[i] < 4`,
       and this launch does not establish it for every block
```

`CT2` is this kernel as the expansion is to write it, with this host and the lemma about the
layout of the fragments that it needs.

## What the author writes

In a clause of `requires`, `BUF[e]` is the cell `e` of the buffer argument `BUF` as the
launch finds it. `BUF` is a buffer that the kernel never stores to (choice 2 is about the
others). A cell of a `&Buf` is a `u32`, a cell of a `&Buf<f32>` a float, as in an `ensures`
(RFC 0011). Everything else in the clause is what a clause may have today: quantifiers, the
launch queries, the parameters, several buffers.

## What the kernel gets

Nobody stores to the buffer, so every load of the cell, by any thread of any block at any
time, returns that value. The clause is therefore a fact about every `pt[g]` that the body
loads:

- the bound of a load (`CT1`, `CT2`) or of a store (`CT3`) at an index that was loaded;
- the bound of a loop whose limits were loaded (`CT4`: the row sums of `KL7` with
  `forall|i: int| 0 <= i <= n ==> row[i] <= nnz` and no test in the loop);
- race freedom, also between blocks: `CT3` is the kernel of `KL2` with a clause in the place
  of its test of the page, and with
  `forall|i: int, j: int| 0 <= i < j < table.len() ==> table[i] != table[j]`. The proof
  that two blocks do not store to the same cell, as the generator prints it today, goes
  through.

In a specification inside the body, `old(pt)[i]` (RFC 0007) names the same value, so an
assertion or an invariant can use the clause.

## What the host is asked

At every launch: the clause, of what the device holds at that moment. It is an ordinary
precondition of the generated `launch`, with the message above. How the host knows is its
own business:

- it uploaded the cells (`CT1`, `CT2`, `CT3`, `CT4`);
- an earlier launch wrote them. In `CT6` a kernel `assign` writes the table, its
  postcondition tells the host what every cell holds, the host shows the clause from that,
  and the launch of the kernel that loads through the table is accepted. No cell of the
  table is uploaded: the two kernels and the host are checked as one program.

## Why nothing new is trusted

The model asks for the precondition of a kernel only of the runs that start from the
device's memory (`starts_from` in `launch_grid_v`, RFC 0006), and for such a run the value
that a cell nobody stores to has during the whole launch (`GridRun::stable`) is what the
device held. The expansion already names every load of such a cell by that value. So the
generator is to do two things, and the targets do them by hand:

1. write the cell `pt[j]` of the clause as that value;
2. ask the host for the clause only of the runs that start from the device's memory.

If it did either wrongly, the generated `launch` or the kernel would not verify. The model
does not rely on the generator refusing a clause about a buffer that the kernel stores to,
either: in `CTN3` the kernel stores to the table, passes a barrier and loads through the
table, with the clause said as in `CT1`. The value of the clause is not what that load
returns, and the kernel is rejected at the load of `kv`.

## Rejected

| Item | What | Rejected where |
|---|---|---|
| `CTN1` | the host puts page 4 into an entry of the table | the launch, by the clause |
| `CTN2` | the clause is `pt[i] <= 4` | the load of `kv` (bounds) |
| `CTN3` | the kernel stores to the table before it loads through it | the load of `kv` (bounds), and the index (overflow) |
| `CTN4` | the host claims the score against the key of another page | the host's assertion |
| `CTN5` | the host's table for `CT3` names a page twice | the launch, by the clause |

## The reference

The twin prints a clause that C cannot say as a comment, as it does for a clause about a
length today, and the reference does not ask about bounds. For the twins of the kernels of
`CT1` and `CT4` it reports no race, as the port. For the twin of the kernel of `CT3` it
reports a race: nothing tells it that two entries of the table differ (choice 3).

## Choices for the maintainer

1. **The spelling.** Either `pt[i]`, or `old(pt)[i]`. `old(pt)[i]` is what a specification
   inside the body writes for the same value, and what Verus asks for in the `requires` of a
   function with a `&mut` argument. `pt[i]` is shorter, and a `requires` has only one moment
   to speak of. Recommended: `pt[i]`.

2. **Which buffers.** Either only buffer arguments that the kernel never stores to, and a
   clause about another buffer is refused by name. Or also a buffer that the kernel stores
   to, where the clause speaks of what the cell holds at the launch and helps only a load
   before the first barrier and before any store to the cell (`CT5`: every thread adds one to
   its cell, and the clause `x[i] < 1000` is why the sum does not overflow). The first has
   one meaning for the whole body. Recommended: the first now, the second when a kernel
   needs it; `CT5` shows that it needs nothing new in the model.

3. **A kernel that is race free because of a clause** (`CT3`). The reference reports a race
   for its twin. Either such a case gets a row in `gpu/tests/kernels/DISAGREEMENTS.md` of
   class *intended* (the reference cannot be given the fact), or the reference learns to
   assume a fact about the contents of an array and the twin prints the clause for it.
   Recommended: the row now. The second is a change of the reference and its maintainer's
   to decide.

## Not proposed

- A clause about a `__shared__` array: it is declared in the body and has no contents at
  the launch.
- What the host learns about a plain store whose value or index was loaded through a table.
  The kernels of `CT1` and `CT3` are checked for safety, and their launches say nothing
  about `out`: the inference does not follow such a store today. Where the loaded cells are
  operands of the tensor cores it does (`CT2`). Closing that gap needs no new syntax
  (stage 2).
- Reasoning about contents by induction. A clause says what the kernel needs
  (`row[i] <= nnz` for every `i`), and how that follows from other facts (pointers that
  only grow) is the host's proof.

## Stages

1. The clause in `requires`, the launch that asks for it, the refusals by name, the comment
   in the twin. `KL2` and `KL7` get siblings with a clause, and the targets become cases of
   `gpu/tests/kernels`.
2. The value of a plain store that was loaded at a loaded index, so that the launch of a
   gather has a postcondition.

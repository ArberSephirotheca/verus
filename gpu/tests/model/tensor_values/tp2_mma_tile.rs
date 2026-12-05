// TP2  one tensor-core multiply-accumulate of a warp, with its value.
//
//   // one block of 32 threads; a: 16 x 16 and b: 16 x 8 of 16-bit elements, c and d: 16 x 8
//   // floats; lane = threadIdx.x, g = lane / 4, t = lane % 4
//   __global__ void tile(const unsigned *a, const unsigned *b, const float *c, float *d) {
//     unsigned a0 = pack(a[g][2t],       a[g][2t + 1]);
//     unsigned a1 = pack(a[g + 8][2t],   a[g + 8][2t + 1]);
//     unsigned a2 = pack(a[g][2t + 8],   a[g][2t + 9]);
//     unsigned a3 = pack(a[g + 8][2t + 8], a[g + 8][2t + 9]);
//     unsigned b0 = pack(b[2t][g],       b[2t + 1][g]);
//     unsigned b1 = pack(b[2t + 8][g],   b[2t + 9][g]);
//     float c0 = c[g][2t], c1 = c[g][2t + 1], c2 = c[g + 8][2t], c3 = c[g + 8][2t + 1];
//     mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {d0..d3}, {a0..a3}, {b0, b1}, {c0..c3};
//     d[g][2t] = d0; d[g][2t + 1] = d1; d[g + 8][2t] = d2; d[g + 8][2t + 1] = d3;
//   }
//
// Every lane loads the elements that PTX's layout gives it, and stores its four elements of
// the result. What a lane gets depends on what the other 31 lanes supply. The kernel says
// what every lane supplies (`mma_inv`: which elements of the uploaded matrices, in which
// register); every lane proves it for its own ten words and may assume it of the others'.
// With that, the element D[r][j] a lane receives is `mma_bf16_elem` of row r of the uploaded
// A, column j of the uploaded B and C[r][j]: the promise for the cell d[r][j], and what the
// host learns.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Tile {
    pub a: Buf,  // 16 x 16, row-major, one 16-bit element in the low half of each cell
    pub b: Buf,  // 16 x 8
    pub c: Buf,  // 16 x 8, the bits of floats
    pub d: Buf,  // 16 x 8, the bits of floats
}

/// Two 16-bit elements in one register, the first in the lower half.
pub open spec fn pack(lo: u32, hi: u32) -> u32 {
    (lo & 0xffff) | ((hi & 0xffff) << 16)
}

pub fn pack_exec(lo: u32, hi: u32) -> (r: u32)
    ensures
        r == pack(lo, hi),
    opens_invariants none
{
    (lo & 0xffff) | ((hi & 0xffff) << 16)
}

pub proof fn lemma_pack(x: u32, y: u32)
    ensures
        half(pack(x, y), 0) == x & 0xffff,
        half(pack(x, y), 1) == y & 0xffff,
{
    assert(((x & 0xffff) | ((y & 0xffff) << 16)) & 0xffff == x & 0xffff) by (bit_vector);
    assert(((x & 0xffff) | ((y & 0xffff) << 16)) >> 16 == y & 0xffff) by (bit_vector);
}

impl Tile {
    /// The cells as every thread of the launch loads them (nobody stores to a, b, c).
    pub open spec fn a_cell(&self, l: Launch, r: int, k: int) -> u32 {
        l.run.grid().stable(self.a.id(), r * 16 + k)
    }

    pub open spec fn b_cell(&self, l: Launch, k: int, j: int) -> u32 {
        l.run.grid().stable(self.b.id(), k * 8 + j)
    }

    pub open spec fn c_cell(&self, l: Launch, r: int, j: int) -> u32 {
        l.run.grid().stable(self.c.id(), r * 8 + j)
    }

    /// D[r][j]: the function of the instruction, of row r of A, column j of B and C[r][j].
    pub open spec fn d_spec(&self, l: Launch, r: int, j: int) -> f32 {
        mma_bf16_elem(
            r,
            j,
            Seq::new(16, |k: int| self.a_cell(l, r, k) & 0xffff),
            Seq::new(16, |k: int| self.b_cell(l, k, j) & 0xffff),
            f32_of_bits(self.c_cell(l, r, j)),
        )
    }

    /// The premise that every lane kept `mma_inv`, as the multiply-accumulate gives it.
    pub open spec fn all_kept(&self, l: Launch, warp: nat, pos: nat) -> bool {
        forall|j: nat, s: nat|
            j < 32 && s < 10 ==> self.mma_inv(l, warp, pos, j, s, #[trigger] l.run.mma_operand(warp, pos, j, s))
    }

    /// The A that the instruction multiplies is the uploaded one.
    pub proof fn tile_a(&self, l: Launch, warp: nat, pos: nat, r: int, k: int)
        requires
            0 <= r < 16,
            0 <= k < 16,
            self.all_kept(l, warp, pos),
        ensures
            mma_a(l.run, warp, pos, r, k) == self.a_cell(l, r, k) & 0xffff,
    {
        let lane = ((r % 8) * 4 + (k % 8) / 2) as nat;
        let i = ((if k >= 8 { 4int } else { 0 }) + (if r >= 8 { 2int } else { 0 }) + k % 2) as nat;
        let (g, t) = ((lane / 4) as int, (lane % 4) as int);
        assert(g == r % 8 && t == (k % 8) / 2);
        assert(self.mma_inv(l, warp, pos, lane, i / 2, l.run.mma_operand(warp, pos, lane, i / 2)));
        lemma_pack(self.a_cell(l, g, 2 * t), self.a_cell(l, g, 2 * t + 1));
        lemma_pack(self.a_cell(l, g + 8, 2 * t), self.a_cell(l, g + 8, 2 * t + 1));
        lemma_pack(self.a_cell(l, g, 2 * t + 8), self.a_cell(l, g, 2 * t + 9));
        lemma_pack(self.a_cell(l, g + 8, 2 * t + 8), self.a_cell(l, g + 8, 2 * t + 9));
    }

    pub proof fn tile_b(&self, l: Launch, warp: nat, pos: nat, k: int, j: int)
        requires
            0 <= k < 16,
            0 <= j < 8,
            self.all_kept(l, warp, pos),
        ensures
            mma_b(l.run, warp, pos, k, j) == self.b_cell(l, k, j) & 0xffff,
    {
        let lane = (j * 4 + (k % 8) / 2) as nat;
        let i = ((if k >= 8 { 2int } else { 0 }) + k % 2) as nat;
        let (g, t) = ((lane / 4) as int, (lane % 4) as int);
        assert(g == j && t == (k % 8) / 2);
        assert(self.mma_inv(l, warp, pos, lane, 4 + i / 2, l.run.mma_operand(warp, pos, lane, 4 + i / 2)));
        lemma_pack(self.b_cell(l, 2 * t, g), self.b_cell(l, 2 * t + 1, g));
        lemma_pack(self.b_cell(l, 2 * t + 8, g), self.b_cell(l, 2 * t + 9, g));
    }

    pub proof fn tile_c(&self, l: Launch, warp: nat, pos: nat, r: int, j: int)
        requires
            0 <= r < 16,
            0 <= j < 8,
            self.all_kept(l, warp, pos),
        ensures
            mma_c(l.run, warp, pos, r, j) == f32_of_bits(self.c_cell(l, r, j)),
    {
        let lane = ((r % 8) * 4 + j / 2) as nat;
        let i = ((if r >= 8 { 2int } else { 0 }) + j % 2) as nat;
        assert(self.mma_inv(l, warp, pos, lane, 6 + i, l.run.mma_operand(warp, pos, lane, 6 + i)));
    }

    /// So what the instruction computes at (r, j) is `d_spec`.
    pub proof fn tile_d(&self, l: Launch, warp: nat, pos: nat, r: int, j: int)
        requires
            0 <= r < 16,
            0 <= j < 8,
            self.all_kept(l, warp, pos),
        ensures
            mma_d(l.run, warp, pos, r, j) == self.d_spec(l, r, j),
    {
        assert forall|k: int| 0 <= k < 16 implies mma_a(l.run, warp, pos, r, k) == self.a_cell(l, r, k) & 0xffff by {
            self.tile_a(l, warp, pos, r, k);
        }
        assert forall|k: int| 0 <= k < 16 implies mma_b(l.run, warp, pos, k, j) == self.b_cell(l, k, j) & 0xffff by {
            self.tile_b(l, warp, pos, k, j);
        }
        self.tile_c(l, warp, pos, r, j);
        assert(Seq::new(16, |k: int| mma_a(l.run, warp, pos, r, k)) =~= Seq::new(16, |k: int| self.a_cell(l, r, k) & 0xffff));
        assert(Seq::new(16, |k: int| mma_b(l.run, warp, pos, k, j)) =~= Seq::new(16, |k: int| self.b_cell(l, k, j) & 0xffff));
    }
}

impl Protocol for Tile {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim == 32
        &&& self.a.len() == 256 && !self.a.shared()
        &&& self.b.len() == 128 && !self.b.shared()
        &&& self.c.len() == 128 && !self.c.shared()
        &&& self.d.len() == 128 && !self.d.shared()
        &&& self.a.id() != self.d.id() && self.b.id() != self.d.id() && self.c.id() != self.d.id()
        &&& self.a.id() != self.b.id() && self.a.id() != self.c.id() && self.b.id() != self.c.id()
    }

    // lane tid stores its four elements of D: rows g and g + 8, columns 2t and 2t + 1
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 0 && buf == self.d.id() && exists|e: nat|
            e < 4 && i == #[trigger] mma_row(tid, e) * 8 + mma_col(tid, e)
    }

    // nobody stores to a, b, c: any thread may load any of their cells
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 0 && (buf == self.a.id() || buf == self.b.id() || buf == self.c.id())
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Mma]
    }

    // what every lane supplies: the elements PTX's layout gives it, of the uploaded matrices
    open spec fn mma_inv(&self, l: Launch, warp: nat, pos: nat, lane: nat, slot: nat, v: u32) -> bool {
        let (g, t) = ((lane / 4) as int, (lane % 4) as int);
        &&& slot == 0 ==> v == pack(self.a_cell(l, g, 2 * t), self.a_cell(l, g, 2 * t + 1))
        &&& slot == 1 ==> v == pack(self.a_cell(l, g + 8, 2 * t), self.a_cell(l, g + 8, 2 * t + 1))
        &&& slot == 2 ==> v == pack(self.a_cell(l, g, 2 * t + 8), self.a_cell(l, g, 2 * t + 9))
        &&& slot == 3 ==> v == pack(self.a_cell(l, g + 8, 2 * t + 8), self.a_cell(l, g + 8, 2 * t + 9))
        &&& slot == 4 ==> v == pack(self.b_cell(l, 2 * t, g), self.b_cell(l, 2 * t + 1, g))
        &&& slot == 5 ==> v == pack(self.b_cell(l, 2 * t + 8, g), self.b_cell(l, 2 * t + 9, g))
        &&& 6 <= slot < 10 ==> v == self.c_cell(l, mma_row(lane, (slot - 6) as nat), mma_col(lane, (slot - 6) as nat))
    }

    // the cell d[r][j] holds the bits of D[r][j]
    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        bp == 0 && buf == self.d.id() && 0 <= i < 128 ==> v == f32_to_bits(self.d_spec(l, i / 8, i % 8))
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(0)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Tile {
    fn body(&self, th: &mut Thread<Self>) {
        let lane = th.thread_idx();
        let (g, t) = (lane / 4, lane % 4);
        // the loads; a, b and c are global buffers that no thread stores to, so what is
        // loaded is the value of the launch
        let x0 = self.a.read(g * 16 + 2 * t, th);
        assert(th@.grid_quiescent(self.a.id(), (g * 16 + 2 * t) as int));
        let x1 = self.a.read(g * 16 + 2 * t + 1, th);
        assert(th@.grid_quiescent(self.a.id(), (g * 16 + 2 * t + 1) as int));
        let x2 = self.a.read((g + 8) * 16 + 2 * t, th);
        assert(th@.grid_quiescent(self.a.id(), ((g + 8) * 16 + 2 * t) as int));
        let x3 = self.a.read((g + 8) * 16 + 2 * t + 1, th);
        assert(th@.grid_quiescent(self.a.id(), ((g + 8) * 16 + 2 * t + 1) as int));
        let x4 = self.a.read(g * 16 + 2 * t + 8, th);
        assert(th@.grid_quiescent(self.a.id(), (g * 16 + 2 * t + 8) as int));
        let x5 = self.a.read(g * 16 + 2 * t + 9, th);
        assert(th@.grid_quiescent(self.a.id(), (g * 16 + 2 * t + 9) as int));
        let x6 = self.a.read((g + 8) * 16 + 2 * t + 8, th);
        assert(th@.grid_quiescent(self.a.id(), ((g + 8) * 16 + 2 * t + 8) as int));
        let x7 = self.a.read((g + 8) * 16 + 2 * t + 9, th);
        assert(th@.grid_quiescent(self.a.id(), ((g + 8) * 16 + 2 * t + 9) as int));
        let y0 = self.b.read(2 * t * 8 + g, th);
        assert(th@.grid_quiescent(self.b.id(), (2 * t * 8 + g) as int));
        let y1 = self.b.read((2 * t + 1) * 8 + g, th);
        assert(th@.grid_quiescent(self.b.id(), ((2 * t + 1) * 8 + g) as int));
        let y2 = self.b.read((2 * t + 8) * 8 + g, th);
        assert(th@.grid_quiescent(self.b.id(), ((2 * t + 8) * 8 + g) as int));
        let y3 = self.b.read((2 * t + 9) * 8 + g, th);
        assert(th@.grid_quiescent(self.b.id(), ((2 * t + 9) * 8 + g) as int));
        let z0 = self.c.read(g * 8 + 2 * t, th);
        assert(th@.grid_quiescent(self.c.id(), (g * 8 + 2 * t) as int));
        let z1 = self.c.read(g * 8 + 2 * t + 1, th);
        assert(th@.grid_quiescent(self.c.id(), (g * 8 + 2 * t + 1) as int));
        let z2 = self.c.read((g + 8) * 8 + 2 * t, th);
        assert(th@.grid_quiescent(self.c.id(), ((g + 8) * 8 + 2 * t) as int));
        let z3 = self.c.read((g + 8) * 8 + 2 * t + 1, th);
        assert(th@.grid_quiescent(self.c.id(), ((g + 8) * 8 + 2 * t + 1) as int));

        let a = [pack_exec(x0, x1), pack_exec(x2, x3), pack_exec(x4, x5), pack_exec(x6, x7)];
        let b = [pack_exec(y0, y1), pack_exec(y2, y3)];
        let c = [uint_as_float(z0), uint_as_float(z1), uint_as_float(z2), uint_as_float(z3)];
        let ghost l = th@.launch;
        let ghost (warp, pos) = (th@.warp(), th@.wpc);
        let d = th.mma_bf16(c, a, b);
        proof {
            // what this lane received is the function of the uploaded matrices
            assert(self.all_kept(l, warp, pos));
            self.tile_d(l, warp, pos, mma_row(lane as nat, 0), mma_col(lane as nat, 0));
            self.tile_d(l, warp, pos, mma_row(lane as nat, 1), mma_col(lane as nat, 1));
            self.tile_d(l, warp, pos, mma_row(lane as nat, 2), mma_col(lane as nat, 2));
            self.tile_d(l, warp, pos, mma_row(lane as nat, 3), mma_col(lane as nat, 3));
        }
        self.d.write(g * 8 + 2 * t, float_as_uint(d[0]), th);
        self.d.write(g * 8 + 2 * t + 1, float_as_uint(d[1]), th);
        self.d.write((g + 8) * 8 + 2 * t, float_as_uint(d[2]), th);
        self.d.write((g + 8) * 8 + 2 * t + 1, float_as_uint(d[3]), th);
    }
}

/// The cell d[r][j] after the launch, in the block's view.
pub proof fn tile_post(k: Tile, l: Launch, r: int, j: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= r < 16,
        0 <= j < 8,
        step(k, l, 0, 0, k.d.id(), r * 8 + j),
    ensures
        l.run.at(k.d.id(), r * 8 + j, 0, 1) == f32_to_bits(k.d_spec(l, r, j)),
{
    // the lane that holds D[r][j], and where
    let lane = ((r % 8) * 4 + j / 2) as nat;
    let e = ((if r >= 8 { 2int } else { 0 }) + j % 2) as nat;
    assert(mma_row(lane, e) * 8 + mma_col(lane, e) == r * 8 + j);
    assert(k.wr(l, 0, 0, 0, lane, k.d.id(), r * 8 + j));
    assert forall|t2: nat, q2: nat| t2 < l.bdim && t2 != lane implies !#[trigger] k.wr(l, 0, 0, q2, t2, k.d.id(), r * 8 + j) by {
        if k.wr(l, 0, 0, q2, t2, k.d.id(), r * 8 + j) {
            k.race_free(l, lane, 0, 0, 0, t2, 0, 0, q2, k.d.id(), r * 8 + j);
        }
    }
    assert(sole_writer(k, l, 0, 0, lane, k.d.id(), r * 8 + j));
}

pub fn host() {
    let mut dev = Device::new();
    let a = dev.alloc(256);
    let b = dev.alloc(128);
    let c = dev.alloc(128);
    let d = dev.alloc(128);
    dev.upload(&a, 9 * 16 + 5, 0x3f80);  // A[9][5]: the 16-bit pattern of 1.0
    dev.upload(&b, 5 * 8 + 3, 0x4000);  // B[5][3]: 2.0
    dev.upload(&c, 9 * 8 + 3, 0x4040_0000);  // C[9][3]: 3.0f
    let k = Tile { a, b, c, d };
    let ghost before = dev;
    let run = launch_v(&mut dev, &k, 32);
    proof {
        let l = Launch { gdim: 1, bidx: 0, bdim: 32, cdim: 1, run: run@ };
        tile_post(k, l, 9, 3);
        // the uploaded matrices are what the launch loaded
        assert(Seq::new(16, |kk: int| k.a_cell(l, 9, kk) & 0xffff) =~= Seq::new(
            16,
            |kk: int| before.mem(k.a.id(), 9 * 16 + kk) & 0xffff,
        ));
        assert(Seq::new(16, |kk: int| k.b_cell(l, kk, 3) & 0xffff) =~= Seq::new(
            16,
            |kk: int| before.mem(k.b.id(), kk * 8 + 3) & 0xffff,
        ));
    }
    let r = dev.download(&k.d, 9 * 8 + 3);
    // d[9][3] holds the bits of the instruction's function of row 9 of A, column 3 of B and
    // C[9][3], as the device held them before the launch
    assert(r == f32_to_bits(
        mma_bf16_elem(
            9,
            3,
            Seq::new(16, |kk: int| before.mem(k.a.id(), 9 * 16 + kk) & 0xffff),
            Seq::new(16, |kk: int| before.mem(k.b.id(), kk * 8 + 3) & 0xffff),
            f32_of_bits(0x4040_0000),
        ),
    ));
}

} // verus!

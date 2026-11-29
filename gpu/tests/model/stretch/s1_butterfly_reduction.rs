// S1  a 32-lane butterfly reduction written with xor-shuffles (masks 16, 8, 4, 2, 1)
//     -> verifies, INCLUDING functional correctness: every lane ends with the wrapping sum
//     of the 32 inputs.
//
//   __global__ void warp_sum(const int *input, int *out) {   // one warp per block
//     int v = input[threadIdx.x];
//     v += __shfl_xor_sync(0xffffffff, v, 16);
//     v += __shfl_xor_sync(0xffffffff, v, 8);
//     v += __shfl_xor_sync(0xffffffff, v, 4);
//     v += __shfl_xor_sync(0xffffffff, v, 2);
//     v += __shfl_xor_sync(0xffffffff, v, 1);
//     out[threadIdx.x] = v;                                   // v == input[0] + ... + input[31]
//   }
//
// Reasoning about what the OTHER lanes send is a rely/guarantee argument through the
// contract's `operand_inv`: at step k every lane sends psum(k, lane), the sum of the inputs
// of the lanes that agree with it modulo 32 >> k; each lane proves that for its own operand
// and may assume it of the operand it receives.
use crate::gpu::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub struct Butterfly {
    pub input: Buf,
    pub out: Buf,
}

/// Shuffle mask of step k.
pub open spec fn mask(k: nat) -> u32 {
    if k == 0 {
        16
    } else if k == 1 {
        8
    } else if k == 2 {
        4
    } else if k == 3 {
        2
    } else {
        1
    }
}

/// After k steps a lane holds the sum over the lanes congruent to it modulo dmod(k).
pub open spec fn dmod(k: nat) -> int {
    if k == 0 {
        32
    } else if k == 1 {
        16
    } else if k == 2 {
        8
    } else if k == 3 {
        4
    } else if k == 4 {
        2
    } else {
        1
    }
}

pub open spec fn sel(k: nat, lane: nat, j: nat) -> bool {
    (j as int) % dmod(k) == (lane as int) % dmod(k)
}

impl Butterfly {
    /// Input of lane j: the content of input[j] (never written, hence phase-stable).
    pub open spec fn inp(&self, l: Launch, j: nat) -> u32 {
        l.run.stable(self.input.id(), j as int, 0, 0, 0, 0)
    }

    /// SPECIFICATION: the wrapping sum of the inputs of lanes 0..n.
    pub open spec fn total(&self, l: Launch, n: nat) -> u32
        decreases n,
    {
        if n == 0 {
            0
        } else {
            self.total(l, (n - 1) as nat).wrapping_add(self.inp(l, (n - 1) as nat))
        }
    }

    /// Value held by `lane` after k butterfly steps.
    pub open spec fn psum(&self, l: Launch, k: nat, lane: nat) -> u32
        decreases k,
    {
        if k == 0 {
            self.inp(l, lane)
        } else {
            self.psum(l, (k - 1) as nat, lane).wrapping_add(
                self.psum(l, (k - 1) as nat, xor_lane(lane, mask((k - 1) as nat))),
            )
        }
    }

    /// Unbounded integer sum of the inputs of the lanes j < n selected for `lane` at step k.
    pub open spec fn isum(&self, l: Launch, k: nat, lane: nat, n: nat) -> int
        decreases n,
    {
        if n == 0 {
            0
        } else {
            self.isum(l, k, lane, (n - 1) as nat) + if sel(k, lane, (n - 1) as nat) {
                self.inp(l, (n - 1) as nat) as int
            } else {
                0
            }
        }
    }

    proof fn lemma_isum_base(&self, l: Launch, lane: nat, n: nat)
        requires
            lane < 32,
            n <= 32,
        ensures
            self.isum(l, 0, lane, n) == if lane < n {
                self.inp(l, lane) as int
            } else {
                0
            },
        decreases n,
    {
        if n > 0 {
            self.lemma_isum_base(l, lane, (n - 1) as nat);
        }
    }

    proof fn lemma_isum_step(&self, l: Launch, k: nat, lane: nat, n: nat)
        requires
            k < 5,
            lane < 32,
            n <= 32,
        ensures
            self.isum(l, k + 1, lane, n) == self.isum(l, k, lane, n) + self.isum(l, k, xor_lane(lane, mask(k)), n),
        decreases n,
    {
        if n > 0 {
            self.lemma_isum_step(l, k, lane, (n - 1) as nat);
            lemma_coset(k, lane as u32, (n - 1) as u32);
        }
    }

    proof fn lemma_psum(&self, l: Launch, k: nat, lane: nat)
        requires
            k <= 5,
            lane < 32,
        ensures
            self.psum(l, k, lane) as int == self.isum(l, k, lane, 32) % 0x1_0000_0000,
        decreases k,
    {
        if k == 0 {
            self.lemma_isum_base(l, lane, 32);
        } else {
            let k1 = (k - 1) as nat;
            let other = xor_lane(lane, mask(k1));
            lemma_coset(k1, lane as u32, 0);
            self.lemma_psum(l, k1, lane);
            self.lemma_psum(l, k1, other);
            self.lemma_isum_step(l, k1, lane, 32);
            lemma_add_mod_noop(self.isum(l, k1, lane, 32), self.isum(l, k1, other, 32), 0x1_0000_0000);
        }
    }

    proof fn lemma_total(&self, l: Launch, lane: nat, n: nat)
        requires
            n <= 32,
        ensures
            self.total(l, n) as int == self.isum(l, 5, lane, n) % 0x1_0000_0000,
        decreases n,
    {
        if n > 0 {
            self.lemma_total(l, lane, (n - 1) as nat);
            lemma_add_mod_noop(
                self.isum(l, 5, lane, (n - 1) as nat),
                self.inp(l, (n - 1) as nat) as int,
                0x1_0000_0000,
            );
        }
    }

    /// The butterfly computes the specification.
    proof fn lemma_butterfly(&self, l: Launch, lane: nat)
        requires
            lane < 32,
        ensures
            self.psum(l, 5, lane) == self.total(l, 32),
    {
        self.lemma_psum(l, 5, lane);
        self.lemma_total(l, lane, 32);
    }
}

/// Bit-level core: flipping bit mask(k) of a lane splits its coset modulo dmod(k+1) into
/// two cosets modulo dmod(k).
proof fn lemma_coset(k: nat, lane: u32, j: u32)
    requires
        k < 5,
        lane < 32,
        j < 32,
    ensures
        (lane ^ mask(k)) < 32,
        sel(k + 1, lane as nat, j as nat) == (sel(k, lane as nat, j as nat) || sel(k, (lane ^ mask(k)) as nat, j as nat)),
        !(sel(k, lane as nat, j as nat) && sel(k, (lane ^ mask(k)) as nat, j as nat)),
{
    if k == 0 {
        assert((lane ^ 16) < 32 && ((j % 16 == lane % 16) == (j % 32 == lane % 32 || j % 32 == (lane ^ 16) % 32)) && !(j % 32
            == lane % 32 && j % 32 == (lane ^ 16) % 32)) by (bit_vector)
            requires
                lane < 32,
                j < 32,
        ;
    } else if k == 1 {
        assert((lane ^ 8) < 32 && ((j % 8 == lane % 8) == (j % 16 == lane % 16 || j % 16 == (lane ^ 8) % 16)) && !(j % 16
            == lane % 16 && j % 16 == (lane ^ 8) % 16)) by (bit_vector)
            requires
                lane < 32,
                j < 32,
        ;
    } else if k == 2 {
        assert((lane ^ 4) < 32 && ((j % 4 == lane % 4) == (j % 8 == lane % 8 || j % 8 == (lane ^ 4) % 8)) && !(j % 8 == lane % 8
            && j % 8 == (lane ^ 4) % 8)) by (bit_vector)
            requires
                lane < 32,
                j < 32,
        ;
    } else if k == 3 {
        assert((lane ^ 2) < 32 && ((j % 2 == lane % 2) == (j % 4 == lane % 4 || j % 4 == (lane ^ 2) % 4)) && !(j % 4 == lane % 4
            && j % 4 == (lane ^ 2) % 4)) by (bit_vector)
            requires
                lane < 32,
                j < 32,
        ;
    } else {
        assert((lane ^ 1) < 32 && (j % 2 == lane % 2 || j % 2 == (lane ^ 1) % 2) && !(j % 2 == lane % 2 && j % 2 == (lane ^ 1)
            % 2)) by (bit_vector)
            requires
                lane < 32,
                j < 32,
        ;
    }
}

impl Protocol for Butterfly {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32  // one warp per block
        &&& self.input.id() != self.out.id()
        &&& 32 <= self.input.len()
        &&& 32 <= self.out.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.input.id() && i == tid
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::ShflXor, WarpEv::ShflXor, WarpEv::ShflXor, WarpEv::ShflXor, WarpEv::ShflXor]
    }

    // at step `pos` every lane sends its partial sum psum(pos, lane)
    open spec fn operand_inv(&self, l: Launch, warp: nat, pos: nat, lane: nat, v: u32) -> bool {
        pos < 5 ==> v == self.psum(l, pos, lane)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Butterfly {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let mut v = self.input.read(tid, th);
        let ghost l = th@.launch;
        proof {
            // the partner lanes exist
            assert((tid ^ 16) < 32 && (tid ^ 8) < 32 && (tid ^ 4) < 32 && (tid ^ 2) < 32 && (tid ^ 1) < 32) by (bit_vector)
                requires
                    tid < 32,
            ;
            assert(th@.lane() == tid);  // one warp per block
        }
        assert(v == self.psum(l, 0, tid as nat));
        v = v.wrapping_add(th.shfl_xor(v, 16));
        assert(v == self.psum(l, 1, tid as nat));
        v = v.wrapping_add(th.shfl_xor(v, 8));
        assert(v == self.psum(l, 2, tid as nat));
        v = v.wrapping_add(th.shfl_xor(v, 4));
        assert(v == self.psum(l, 3, tid as nat));
        v = v.wrapping_add(th.shfl_xor(v, 2));
        assert(v == self.psum(l, 4, tid as nat));
        v = v.wrapping_add(th.shfl_xor(v, 1));
        assert(v == self.psum(l, 5, tid as nat));
        proof {
            self.lemma_butterfly(l, tid as nat);
        }
        assert(v == self.total(l, 32));  // FUNCTIONAL CORRECTNESS: the wrapping sum of the 32 inputs
        self.out.write(tid, v, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let input = dev.alloc(32);
    let out = dev.alloc(32);
    let k = Butterfly { input, out };
    launch(&mut dev, &k, 32);
}

} // verus!

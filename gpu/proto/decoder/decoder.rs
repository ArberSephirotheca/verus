//! SPECIFICATION (a draft: it needs the square root of RFC 0019). A decoder with the layers
//! of Qwen2.5 at toy sizes: which tokens it continues a prompt with.
//!
//! The sizes: 2 layers; a row of 32 numbers; 4 query heads of 8 numbers that share 2 heads of
//! keys and values, two each; an MLP of width 64; 64 tokens; 64 positions.
//!
//! A layer takes the row of a position to the next row: norm, the projections to queries, a
//! key and a value, the rotary turn of queries and key by the position, attention of every
//! query head over the keys and values of this and all earlier positions, the output
//! projection added to the row; then norm, the gated MLP, added again. The row of a token is
//! its row of the embedding. After the last layer and a last norm, the logit of a token is the
//! product of the row with that token's row of the embedding, and the token that continues
//! the prompt is the one a comparison of the logits picks.
//!
//! The operations of the device on floats are names here, not numbers. Sums and maxima may be
//! taken in any order (`sum_of`, `max_of` of `gpu/spec/attention.rs`), and so may the
//! comparisons of the pick (`pick_of`): of several largest logits any may win. Where a sum or
//! a maximum is named more than once, the mentions may come from different orders. What is
//! fixed is what goes into them and every other operation: which numbers are multiplied, with
//! the weight first; that the norm divides by the root (`fsqrt`) of the mean square plus 1e-6
//! before it multiplies by its weight; that a weight of attention is 2^(score - maximum)
//! with the score scaled by log2(e) / sqrt(8); that the gate is g / (1 + 2^(-g * log2(e))).
//! Everything is a float of 32 bits, the weights too. The cosines and sines of the rotary
//! turn are numbers of the model like its weights: nothing here says what they are.
//! Nothing is said of the distance from the result in real numbers, and nothing of how the
//! tokens are found: a decoder that keeps the keys and values of earlier positions and one
//! that computes them again both meet this.
use crate::gpu::*;
use crate::host::*;
use crate::spec::attention::{max_of, sum_of, Order};
use vstd::prelude::*;

verus! {

/// The index that wins when the numbers `x` are compared two at a time in this order: of two
/// winners the second, if the first is less than it (`flt`), and else the first.
pub open spec fn winner(o: Order, x: spec_fn(int) -> f32) -> int
    decreases o,
{
    match o {
        Order::Number(i) => i,
        Order::Both(a, b) => if flt(x(winner(*a, x)), x(winner(*b, x))) {
            winner(*b, x)
        } else {
            winner(*a, x)
        },
    }
}

/// `t` is the index that wins among the numbers `x(i)`, for `i` in `over`, in some order.
pub open spec fn pick_of(over: Set<int>, x: spec_fn(int) -> f32, t: int) -> bool {
    exists|o: Order| o.takes(over) && t == #[trigger] winner(o, x)
}

/// `y` is the sum, in some order, of the products of the first `n` numbers of `a` with those
/// of `x`, and of `b` if there is one.
pub open spec fn dot_of(n: int, a: spec_fn(int) -> f32, x: spec_fn(int) -> f32, b: Option<f32>, y: f32) -> bool {
    match b {
        Some(b) => sum_of(Set::range(-1, n), |c: int| if c < 0 { b } else { fmul(a(c), x(c)) }, y),
        None => sum_of(Set::range(0, n), |c: int| fmul(a(c), x(c)), y),
    }
}

/// log2(e), and log2(e) / sqrt(8).
pub open spec fn log2e() -> f32 {
    1.442695f32
}

pub open spec fn scale() -> f32 {
    0.51006973f32
}

/// The gate of the MLP: `g / (1 + 2^(-g * log2(e)))`, times `u`.
pub open spec fn gated(g: f32, u: f32) -> f32 {
    fmul(fdiv(g, fadd(1.0f32, fexp2(fsub(0.0f32, fmul(g, log2e()))))), u)
}

/// What a run of the decoder on one sequence computes at every position `p` and layer `l`:
/// `x(p, l)` is the row that enters layer `l` (and `x(p, 2)` the row that leaves the last),
/// `k(p, l)` and `v(p, l)` are the key, turned, and the value that layer `l` has for the
/// position, 8 numbers for each of the two heads of keys and values.
pub struct Run {
    pub x: spec_fn(int, int) -> Seq<f32>,
    pub k: spec_fn(int, int) -> Seq<f32>,
    pub v: spec_fn(int, int) -> Seq<f32>,
}

/// The rows inside a layer, at one position.
pub struct Inside {
    /// the row after the first norm
    pub a: Seq<f32>,
    /// the four queries and the two keys, before the turn
    pub q: Seq<f32>,
    pub k: Seq<f32>,
    /// what the four query heads give
    pub o: Seq<f32>,
    /// that, through the output projection, and added to the row that entered
    pub r: Seq<f32>,
    pub h: Seq<f32>,
    /// the row after the second norm
    pub b: Seq<f32>,
    /// the two branches of the MLP, and what it gives
    pub g: Seq<f32>,
    pub u: Seq<f32>,
    pub d: Seq<f32>,
}

/// The model: the cells of its buffer.
///   0      the embedding, 32 numbers for each of 64 tokens
///   2048   the rotary table, for each of 64 positions 4 cosines and 4 sines
///   2560   the weights of the last norm
///   2592   layer 0, and layer 1 from 2592 + 9344 on. From the start of a layer:
///          0 first norm; 32 queries (32 rows of 32), 1056 their biases; 1088 keys (16 rows of
///          32), 1600 their biases; 1616 values (16 rows of 32), 2128 their biases; 2144 output
///          (32 rows of 32); 3168 second norm; 3200 gate (64 rows of 32); 5248 up (64 rows of
///          32); 7296 down (32 rows of 64)
pub struct Model {
    pub w: spec_fn(int) -> u32,
}

impl Model {
    pub open spec fn at(self, i: int) -> f32 {
        f32_of_bits((self.w)(i))
    }

    /// The row of a token.
    pub open spec fn embedded(self, tok: int) -> Seq<f32> {
        Seq::new(32, |i: int| self.at(tok * 32 + i))
    }

    /// `s` is the sum of the squares of the row `x`.
    pub open spec fn squares(self, x: Seq<f32>, s: f32) -> bool {
        sum_of(Set::range(0, 32), |i: int| fmul(x[i], x[i]), s)
    }

    /// `y` is the norm of the row `x`, with the weights from cell `at` on.
    pub open spec fn norm(self, at: int, x: Seq<f32>, y: Seq<f32>) -> bool {
        exists|s: f32| #[trigger]
            self.squares(x, s) && y.len() == 32 && forall|i: int|
                0 <= i < 32 ==> #[trigger] y[i] == fmul(
                    fdiv(x[i], fsqrt(fadd(fdiv(s, 32.0f32), 0.000001f32))),
                    self.at(at + i),
                )
    }

    /// Number `e` of a head of 8 numbers that starts at number `at` of the row `x`, turned by
    /// the angles of position `p`: the numbers `e` and `e + 4` of a head are a pair.
    pub open spec fn turned(self, p: int, x: Seq<f32>, at: int, e: int) -> f32 {
        let c = self.at(2048 + p * 8 + e % 4);
        let s = self.at(2048 + p * 8 + 4 + e % 4);
        if e < 4 {
            fsub(fmul(x[at + e], c), fmul(x[at + e + 4], s))
        } else {
            fadd(fmul(x[at + e], c), fmul(x[at + e - 4], s))
        }
    }

    /// `d` is the product of the query `q` (8 numbers, turned) with the key of position `j`.
    pub open spec fn key_product(self, run: Run, l: int, head: int, q: spec_fn(int) -> f32, j: int, d: f32) -> bool {
        dot_of(8, q, |e: int| (run.k)(j, l)[(head / 2) * 8 + e], None, d)
    }

    /// `t` is the score of the query against the key of position `j`: the product, scaled.
    pub open spec fn score(self, run: Run, l: int, head: int, q: spec_fn(int) -> f32, j: int, t: f32) -> bool {
        exists|d: f32| #[trigger] self.key_product(run, l, head, q, j, d) && t == fmul(d, scale())
    }

    /// With the scores `t` of the positions up to `p`, their maximum `m`, the sum `den` of the
    /// weights and the sum `num` of the weighted values: `y` is number `c` of what query head
    /// `head` gives at position `p` in layer `l`.
    pub open spec fn attended(
        self,
        run: Run,
        l: int,
        p: int,
        head: int,
        q: spec_fn(int) -> f32,
        c: int,
        t: Seq<f32>,
        m: f32,
        den: f32,
        num: f32,
        y: f32,
    ) -> bool {
        &&& t.len() == p + 1
        &&& forall|j: int| 0 <= j <= p ==> self.score(run, l, head, q, j, #[trigger] t[j])
        &&& max_of(Set::range(0, p + 1), |j: int| t[j], m)
        &&& sum_of(Set::range(0, p + 1), |j: int| fexp2(fsub(t[j], m)), den)
        &&& sum_of(
            Set::range(0, p + 1),
            |j: int| fmul(fexp2(fsub(t[j], m)), (run.v)(j, l)[(head / 2) * 8 + c]),
            num,
        )
        &&& y == fdiv(num, den)
    }

    pub open spec fn attends(self, run: Run, l: int, p: int, head: int, q: spec_fn(int) -> f32, c: int, y: f32) -> bool {
        exists|t: Seq<f32>, m: f32, den: f32, num: f32| #[trigger] self.attended(run, l, p, head, q, c, t, m, den, num, y)
    }

    /// Layer `l` at position `p`, with the rows `i` inside it: from `x(p, l)` and the keys and
    /// values of the positions up to `p` to `x(p, l + 1)`, and the key and value of `p` itself.
    pub open spec fn layer_with(self, run: Run, p: int, l: int, i: Inside) -> bool {
        let at = 2592 + l * 9344;
        let x = (run.x)(p, l);
        &&& i.q.len() == 32 && i.k.len() == 16 && i.o.len() == 32 && i.r.len() == 32 && i.h.len() == 32
        &&& i.g.len() == 64 && i.u.len() == 64 && i.d.len() == 32
        &&& (run.k)(p, l).len() == 16 && (run.v)(p, l).len() == 16 && (run.x)(p, l + 1).len() == 32
        &&& self.norm(at, x, i.a)
        // the projections, each with its bias
        &&& forall|r: int|
            0 <= r < 32 ==> dot_of(
                32,
                |c: int| self.at(at + 32 + r * 32 + c),
                |c: int| i.a[c],
                Some(self.at(at + 1056 + r)),
                #[trigger] i.q[r],
            )
        &&& forall|r: int|
            0 <= r < 16 ==> dot_of(
                32,
                |c: int| self.at(at + 1088 + r * 32 + c),
                |c: int| i.a[c],
                Some(self.at(at + 1600 + r)),
                #[trigger] i.k[r],
            )
        &&& forall|r: int|
            0 <= r < 16 ==> dot_of(
                32,
                |c: int| self.at(at + 1616 + r * 32 + c),
                |c: int| i.a[c],
                Some(self.at(at + 2128 + r)),
                #[trigger] (run.v)(p, l)[r],
            )
        // the key that is kept is the turned one
        &&& forall|r: int| 0 <= r < 16 ==> #[trigger] (run.k)(p, l)[r] == self.turned(p, i.k, (r / 8) * 8, r % 8)
        // attention: number `r % 8` of query head `r / 8`
        &&& forall|r: int|
            0 <= r < 32 ==> self.attends(
                run,
                l,
                p,
                r / 8,
                |e: int| self.turned(p, i.q, (r / 8) * 8, e),
                r % 8,
                #[trigger] i.o[r],
            )
        &&& forall|r: int|
            0 <= r < 32 ==> dot_of(32, |c: int| self.at(at + 2144 + r * 32 + c), |c: int| i.o[c], None, #[trigger] i.r[r])
        &&& forall|r: int| 0 <= r < 32 ==> #[trigger] i.h[r] == fadd(x[r], i.r[r])
        // the MLP
        &&& self.norm(at + 3168, i.h, i.b)
        &&& forall|r: int|
            0 <= r < 64 ==> dot_of(32, |c: int| self.at(at + 3200 + r * 32 + c), |c: int| i.b[c], None, #[trigger] i.g[r])
        &&& forall|r: int|
            0 <= r < 64 ==> dot_of(32, |c: int| self.at(at + 5248 + r * 32 + c), |c: int| i.b[c], None, #[trigger] i.u[r])
        &&& forall|r: int|
            0 <= r < 32 ==> dot_of(
                64,
                |c: int| self.at(at + 7296 + r * 64 + c),
                |c: int| gated(i.g[c], i.u[c]),
                None,
                #[trigger] i.d[r],
            )
        &&& forall|r: int| 0 <= r < 32 ==> #[trigger] (run.x)(p, l + 1)[r] == fadd(i.h[r], i.d[r])
    }

    pub open spec fn layer(self, run: Run, p: int, l: int) -> bool {
        exists|i: Inside| #[trigger] self.layer_with(run, p, l, i)
    }

    /// `run` is a run of the decoder on the tokens `toks`.
    pub open spec fn runs(self, toks: Seq<u32>, run: Run) -> bool {
        &&& forall|p: int| 0 <= p < toks.len() ==> #[trigger] (run.x)(p, 0) == self.embedded(toks[p] as int)
        &&& forall|p: int, l: int| 0 <= p < toks.len() && 0 <= l < 2 ==> #[trigger] self.layer(run, p, l)
    }

    /// With the run `run`, the last row `f` after the last norm and the logits `z`: `tok` is
    /// the token that the decoder continues the tokens `toks` with.
    pub open spec fn continued(self, toks: Seq<u32>, run: Run, f: Seq<f32>, z: Seq<f32>, tok: u32) -> bool {
        &&& toks.len() >= 1
        &&& self.runs(toks, run)
        &&& self.norm(2560, (run.x)(toks.len() - 1, 2), f)
        &&& z.len() == 64
        &&& forall|t: int| 0 <= t < 64 ==> dot_of(32, |c: int| self.at(t * 32 + c), |c: int| f[c], None, #[trigger] z[t])
        &&& pick_of(Set::range(0, 64), |t: int| z[t], tok as int)
    }

    /// `tok` is the token that the decoder continues the tokens `toks` with.
    pub open spec fn continues(self, toks: Seq<u32>, tok: u32) -> bool {
        exists|run: Run, f: Seq<f32>, z: Seq<f32>| #[trigger] self.continued(toks, run, f, z, tok)
    }
}

/// The model that the buffer `w` holds.
pub open spec fn held(dev: Device, w: &Buf) -> Model {
    Model { w: |i: int| dev.mem(w.id(), i) }
}

/// What the decoder is given: the model in a global buffer of this device, and up to 16
/// prompts of tokens below 64, each with room for `steps` more tokens within 64 positions.
pub open spec fn fits(dev: Device, w: &Buf, prompts: Seq<Vec<u32>>, steps: nat) -> bool {
    &&& dev.allocated().contains(w.id()) && !w.shared() && 21280 <= w.len()
    &&& 1 <= prompts.len() <= 16
    &&& forall|b: int|
        0 <= b < prompts.len() ==> 1 <= (#[trigger] prompts[b]).len() && prompts[b].len() + steps <= 64 && forall|i: int|
            0 <= i < prompts[b].len() ==> #[trigger] prompts[b][i] < 64
}

pub trait Decoder {
    /// Continues every prompt by `steps` tokens.
    fn generate(dev: &mut Device, w: &Buf, prompts: &Vec<Vec<u32>>, steps: usize) -> (out: Vec<Vec<u32>>)
        requires
            fits(*old(dev), w, prompts@, steps as nat),
        ensures
            out.len() == prompts.len(),
            forall|b: int| 0 <= b < out.len() ==> (#[trigger] out[b]).len() == steps,
            // every token: it is one of the 64, and it continues the prompt and the tokens before it
            forall|b: int, n: int|
                0 <= b < out.len() && 0 <= n < steps ==> #[trigger] out[b][n] < 64 && held(*old(dev), w).continues(
                    prompts[b]@ + out[b]@.take(n),
                    out[b][n],
                ),
            // the model and every other buffer that was there hold what they held
            only_changed(*old(dev), *final(dev), set![]),
    ;
}

/// The client. A host that knows the decoder by this specification alone gives it two
/// prompts and asks for two tokens each; it reads back a cell of the model and a cell of a
/// buffer that the decoder was not given, and knows of the second token of the first
/// sequence that it continues the prompt and the first.
pub fn client<T: Decoder>() {
    let mut dev = Device::new();
    let w = dev.alloc(21280);
    let other = dev.alloc(4);
    dev.upload(&w, 5, 7);
    dev.upload(&other, 0, 11);
    let ghost before = dev;
    let mut first: Vec<u32> = Vec::new();
    first.push(1);
    first.push(2);
    let mut second: Vec<u32> = Vec::new();
    second.push(3);
    let mut prompts: Vec<Vec<u32>> = Vec::new();
    prompts.push(first);
    prompts.push(second);
    let out = T::generate(&mut dev, &w, &prompts, 2);
    let weight = dev.download(&w, 5);
    assert(weight == 7);
    let kept = dev.download(&other, 0);
    assert(kept == 11);
    let row = out.as_slice()[0].as_slice();
    let a = row[0];
    let b = row[1];
    assert(prompts[0]@ + out[0]@.take(1) =~= seq![1u32, 2u32, a]);
    assert(held(before, &w).continues(seq![1u32, 2u32, a], b));
    assert(a < 64 && b < 64);
}

} // verus!

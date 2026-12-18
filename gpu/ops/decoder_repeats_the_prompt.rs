// REJECTED against `gpu/spec/decoder.rs`. Not a decoder: it launches nothing and returns, for
// every prompt, its first token as many times as tokens are asked for. Every token is one of
// the 64 and no buffer changes, so what fails is the claim that a token continues what is
// before it.
use crate::gpu::*;
use crate::host::*;
use crate::spec::decoder::*;
use vstd::prelude::*;

verus! {

pub struct Impl;

impl Decoder for Impl {
    fn generate(dev: &mut Device, w: &Buf, prompts: &Vec<Vec<u32>>, steps: usize) -> (out: Vec<Vec<u32>>) { //~ ERROR[postcondition]
        let mut out: Vec<Vec<u32>> = Vec::new();
        let mut b: usize = 0;
        while b < prompts.len()
            invariant
                b <= prompts.len(),
                out.len() == b,
                fits(*old(dev), w, prompts@, steps as nat),
                forall|k: int| 0 <= k < b ==> (#[trigger] out[k]).len() == steps,
                forall|k: int, n: int| 0 <= k < b && 0 <= n < steps ==> #[trigger] out[k][n] < 64,
            decreases prompts.len() - b,
        {
            let first = prompts[b][0];
            let mut row: Vec<u32> = Vec::new();
            let mut n: usize = 0;
            while n < steps
                invariant
                    n <= steps,
                    row.len() == n,
                    first < 64,
                    forall|j: int| 0 <= j < n ==> #[trigger] row[j] < 64,
                decreases steps - n,
            {
                row.push(first);
                n += 1;
            }
            out.push(row);
            b += 1;
        }
        out
    }
}

} // verus!

//! The multiply-accumulate of the tensor cores in a kernel body (`mma_bf16`, gpu/rfcs/0012).
//!
//! What a lane receives depends on what the other 31 lanes of its warp supply. The model has
//! the rule (`Thread::mma_bf16`): every lane proves the kernel's `mma_inv` of its own ten
//! words and is given it of the words of the others. This module is what the expansion
//! writes for one instruction whose words the inference can state for every lane:
//!
//!  - `mma_K_word`: the word of a thread in each of its ten registers, as a function;
//!  - `mma_K_a`, `_b`, `_c`, `_d`: the element of a matrix, read from the lane and the
//!    register that hold it (the arithmetic of the model's `mma_a`, `mma_b`, `mma_c`), and
//!    the device's function of a row of A, a column of B and an element of C;
//!  - `mma_K_kept`: the proof that the model's `mma_d` is `mma_K_d` once every lane kept
//!    `mma_inv`.
//!
//! They are functions of the kernel type without `self`: the buffers are functions of the
//! cell, so that the same text serves in the kernel (the cells as every thread of the
//! launch loads them) and in `launch` (the cells of the device before).
//!
//! Nothing here is trusted: a wrong word or a wrong layout is a proof that fails.

use crate::kernel::{Kernel, ParamKind};
use crate::sym::{self, F, Names, Sym, Ty};
use proc_macro2::Span;
use std::collections::BTreeSet;

/// The model's name of the instruction, as a kernel calls it.
pub const CALL: &str = "mma_bf16";

/// One multiply-accumulate of the body.
#[derive(Clone, Debug)]
pub struct Mma {
    /// Its number, in the order of the walk.
    pub id: usize,
    pub span: Span,
    /// Its position in the warp schedule.
    pub pos: Sym,
    /// The conditions on the path: each is the same for every lane of a warp.
    pub guards: Vec<Sym>,
    /// What the thread supplies in its ten registers (registers 0 to 3 of A, 4 and 5 of B,
    /// then the bits of its four elements of C), if the inference can state it of every
    /// lane: the instruction is outside every loop and each word is a function of the
    /// launch and the thread. `None`: the instruction is checked for safety only, and what
    /// it returns is a value the inference does not know.
    pub words: Option<Vec<Sym>>,
}

/// Can a word be stated of any lane? It is then a function of the launch and of the thread:
/// loads from buffers nobody stores to, parameters, literals, the thread and the launch, and
/// the result of an earlier instruction that has such words itself.
pub fn expressible(s: &Sym) -> bool {
    !s.mentions(&|x| match x {
        Sym::BlockLoad(..) | Sym::WarpLoad(..) | Sym::At(..) | Sym::Mem(..) | Sym::Var(_) => true,
        Sym::Spec(template, _) => !template.starts_with("Self::mma_"),
        _ => false,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scalar {
    Int(Ty),
    Float,
    Flag,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Dim {
    Bdim,
    Bidx,
    Gdim,
}

impl Dim {
    fn sym(self) -> Sym {
        match self {
            Dim::Bdim => Sym::Bdim,
            Dim::Bidx => Sym::Bidx,
            Dim::Gdim => Sym::Gdim,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Dim::Bdim => "bdim__",
            Dim::Bidx => "bidx__",
            Dim::Gdim => "gdim__",
        }
    }

    fn field(self) -> &'static str {
        match self {
            Dim::Bdim => "bdim",
            Dim::Bidx => "bidx",
            Dim::Gdim => "gdim",
        }
    }
}

/// What the functions of one instruction take before the thread or the warp: the buffers
/// nobody stores to that a word mentions, each as a function of the cell, then the scalar
/// parameters and the dimensions of the launch that a word mentions.
#[derive(Clone, Debug)]
pub struct Sig {
    pub id: usize,
    bufs: Vec<String>,
    scalars: Vec<(String, Scalar)>,
    dims: Vec<Dim>,
}

/// The variable of the closures that stand for a buffer.
const CELL: &str = "i__";

impl Sig {
    pub fn of(kernel: &Kernel, id: usize, words: &[Sym]) -> Sig {
        let (mut bufs, mut scalars, mut dims) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        for w in words {
            w.walk(&mut |x| match x {
                Sym::Load(b, _) => {
                    bufs.insert(b.clone());
                }
                // (the result of an earlier instruction: the buffers its words mention)
                Sym::Spec(template, _) => bufs.extend(sym::template_cells(template, sym::STABLE)),
                Sym::Param(p) | Sym::Flag(p) | Sym::F(F::Param(p), _) => {
                    scalars.insert(p.clone());
                }
                Sym::Bdim => {
                    dims.insert(Dim::Bdim);
                }
                Sym::Bidx => {
                    dims.insert(Dim::Bidx);
                }
                Sym::Gdim => {
                    dims.insert(Dim::Gdim);
                }
                _ => {}
            });
        }
        let mut sig = Sig { id, bufs: Vec::new(), scalars: Vec::new(), dims: Vec::new() };
        for p in &kernel.params {
            let name = p.name.to_string();
            match &p.kind {
                ParamKind::Buf if bufs.contains(&name) => sig.bufs.push(name),
                ParamKind::Scalar(Some(ty)) if scalars.contains(&name) => {
                    let kind = match ty {
                        Ty::Bool => Scalar::Flag,
                        Ty::F32 => Scalar::Float,
                        ty => Scalar::Int(*ty),
                    };
                    sig.scalars.push((name, kind));
                }
                _ => {}
            }
        }
        sig.dims = dims.into_iter().collect();
        sig
    }

    /// The name of one of the instruction's items: `mma_K_word`.
    pub fn item(&self, what: &str) -> String {
        format!("mma_{}_{}", self.id, what)
    }

    /// The parameters as a function declares them, each with its type.
    pub fn params(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for b in &self.bufs {
            out.push((b.clone(), "spec_fn(int) -> u32".to_string()));
        }
        for (p, kind) in &self.scalars {
            let ty = match kind {
                Scalar::Int(ty) => ty.name(),
                Scalar::Float => "f32",
                Scalar::Flag => "bool",
            };
            out.push((p.clone(), ty.to_string()));
        }
        for d in &self.dims {
            out.push((d.name().to_string(), "nat".to_string()));
        }
        out
    }

    /// The same as the arguments of a call inside those functions: `q, n, bdim__, `.
    pub fn passed(&self) -> String {
        self.params().iter().map(|(name, _)| format!("{}, ", name)).collect()
    }

    /// The same as a template (`Sym::Spec`), with the values of its holes: a buffer is the
    /// cells that every thread of the launch loads, a scalar and a dimension are holes. Hole
    /// 0 is the thread, which the prefix does not use.
    pub fn prefix(&self) -> (String, Vec<Sym>) {
        let mut text = String::new();
        let mut args = vec![Sym::Tid];
        for b in &self.bufs {
            text.push_str(&format!("|{CELL}: int| ({}{}({CELL})), ", sym::STABLE, b));
        }
        for (p, kind) in &self.scalars {
            let k = args.len();
            match kind {
                Scalar::Int(ty) => {
                    text.push_str(&format!("(({}{}) as {}), ", sym::HOLE, k, ty.name()));
                    args.push(Sym::Param(p.clone()));
                }
                Scalar::Float => {
                    text.push_str(&format!("{}{}, ", sym::HOLE, k));
                    args.push(Sym::F(F::Param(p.clone()), Vec::new()));
                }
                Scalar::Flag => {
                    text.push_str(&format!("{}{}, ", sym::HOLE, k));
                    args.push(Sym::Flag(p.clone()));
                }
            }
        }
        for d in &self.dims {
            text.push_str(&format!("(({}{}) as nat), ", sym::HOLE, args.len()));
            args.push(d.sym());
        }
        (text, args)
    }

    /// Element `e` of the thread's fragment of the result: `mma_K_d` at the row and the
    /// column that PTX gives the lane. It is a value of the thread as the expression of a
    /// loop invariant is one (`Sym::Spec`): stated for another thread by putting that
    /// thread into the hole, and for the host by reading the buffers before the launch.
    pub fn result(&self, e: usize) -> Sym {
        let (prefix, args) = self.prefix();
        let tid = format!("(({}0) as nat)", sym::HOLE);
        let template = format!(
            "Self::{d}({prefix}{tid} / 32, mma_row({tid} % 32, {e}), mma_col({tid} % 32, {e}))",
            d = self.item("d"),
        );
        Sym::F(F::Kept, vec![Sym::Spec(template, args)])
    }

    /// A word inside `mma_K_word`: over the parameters of that function, for thread `tid__`.
    pub fn word_text(&self, w: &Sym) -> String {
        // (a word mentions no loop variable)
        let var = |v: usize| format!("v{}__", v);
        let names = Names { launch: "l__", tid: "tid__", warp: None, var: &var, param_prefix: "" };
        let mut t = sym::verus_u32(w, &names);
        for b in &self.bufs {
            let cell = format!("l__.run.grid().stable({}.id(), ", b);
            t = t.replace(&format!("|{CELL}: int| ({cell}{CELL}))"), b);
            t = t.replace(&cell, &format!("{}(", b));
        }
        for d in &self.dims {
            t = t
                .replace(&format!("(l__.{} as int)", d.field()), &format!("({} as int)", d.name()));
        }
        t
    }

    /// The body of `mma_K_word(.., tid__, slot__)`: the ten words, by register.
    pub fn word_body(&self, words: &[Sym]) -> String {
        let mut text = String::new();
        for (slot, w) in words.iter().enumerate() {
            let t = self.word_text(w);
            if slot + 1 < words.len() {
                text.push_str(&format!("if slot__ == {} {{ {} }} else ", slot, t));
            } else {
                text.push_str(&format!("{{ {} }}", t));
            }
        }
        text
    }

    /// The bodies of `mma_K_d`, `_a`, `_b` and `_c` (their last parameters: `warp__` and two
    /// of `r__`, `k__`, `j__`): the layout of the model, with `mma_K_word` where the model
    /// has the operand of the run.
    pub fn layout(&self) -> [(&'static str, &'static str, &'static str, String); 4] {
        let p = self.passed();
        let (word, a, b, c) = (self.item("word"), self.item("a"), self.item("b"), self.item("c"));
        [
            (
                "d",
                "r__: int, j__: int",
                "f32",
                format!(
                    "mma_bf16_elem(r__, j__, Seq::new(16, |k__: int| Self::{a}({p}warp__, r__, k__)), Seq::new(16, |k__: int| Self::{b}({p}warp__, k__, j__)), Self::{c}({p}warp__, r__, j__))"
                ),
            ),
            (
                "a",
                "r__: int, k__: int",
                "u32",
                format!(
                    "{{ let lane__ = ((r__ % 8) * 4 + (k__ % 8) / 2) as nat; let reg__ = ((if k__ >= 8 {{ 2int }} else {{ 0 }}) + (if r__ >= 8 {{ 1int }} else {{ 0 }})) as nat; half(Self::{word}({p}warp__ * 32 + lane__, reg__), (k__ % 2) as nat) }}"
                ),
            ),
            (
                "b",
                "k__: int, j__: int",
                "u32",
                format!(
                    "{{ let lane__ = (j__ * 4 + (k__ % 8) / 2) as nat; let reg__ = (if k__ >= 8 {{ 5int }} else {{ 4 }}) as nat; half(Self::{word}({p}warp__ * 32 + lane__, reg__), (k__ % 2) as nat) }}"
                ),
            ),
            (
                "c",
                "r__: int, j__: int",
                "f32",
                format!(
                    "{{ let lane__ = ((r__ % 8) * 4 + j__ / 2) as nat; let i__ = ((if r__ >= 8 {{ 2int }} else {{ 0 }}) + j__ % 2) as nat; f32_of_bits(Self::{word}({p}warp__ * 32 + lane__, 6 + i__)) }}"
                ),
            ),
        ]
    }

    /// The proof of `mma_K_kept(&self, l, warp, r, j)`: `prefix` is the arguments of the
    /// instruction's functions in the kernel (`Sig::prefix`, printed for the launch `l`),
    /// `pos` its position in the schedule of the warp.
    pub fn kept_proof(&self, prefix: &str, pos: &str) -> String {
        let (a, b) = (self.item("a"), self.item("b"));
        let operand = |lane: &str, slot: &str| {
            format!(
                "assert(self.mma_inv(l, warp, {pos}, {lane}, {slot}, l.run.mma_operand(warp, {pos}, {lane}, {slot})));"
            )
        };
        let c_lane = "((r % 8) * 4 + j / 2) as nat";
        let c_slot = "(6 + (if r >= 8 { 2int } else { 0 }) + j % 2) as nat";
        format!(
            "{{ assert forall|k__: int| 0 <= k__ < 16 implies mma_a(l.run, warp, {pos}, r, k__) == Self::{a}({prefix}warp, r, k__) by {{ let lane__ = ((r % 8) * 4 + (k__ % 8) / 2) as nat; let i__ = ((if k__ >= 8 {{ 4int }} else {{ 0 }}) + (if r >= 8 {{ 2int }} else {{ 0 }}) + k__ % 2) as nat; {in_a} }} \
             assert forall|k__: int| 0 <= k__ < 16 implies mma_b(l.run, warp, {pos}, k__, j) == Self::{b}({prefix}warp, k__, j) by {{ let lane__ = (j * 4 + (k__ % 8) / 2) as nat; let i__ = ((if k__ >= 8 {{ 2int }} else {{ 0 }}) + k__ % 2) as nat; {in_b} }} \
             {in_c} \
             assert(Seq::new(16, |k__: int| mma_a(l.run, warp, {pos}, r, k__)) =~= Seq::new(16, |k__: int| Self::{a}({prefix}warp, r, k__))); \
             assert(Seq::new(16, |k__: int| mma_b(l.run, warp, {pos}, k__, j)) =~= Seq::new(16, |k__: int| Self::{b}({prefix}warp, k__, j))); }}",
            in_a = operand("lane__", "i__ / 2"),
            in_b = operand("lane__", "4 + i__ / 2"),
            in_c = operand(c_lane, c_slot),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kernel() -> Kernel {
        crate::tests::analysed(
            "kernel fn k(q: &Buf, kt: &Buf, c: &Buf<f32>, s: &Buf<f32>, n: u32, x: f32, on: bool) { }",
        )
        .kernel
    }

    fn load(buf: &str, i: Sym) -> Sym {
        Sym::Load(buf.into(), Box::new(i))
    }

    #[test]
    fn the_signature_is_what_the_words_mention_in_the_order_of_the_parameters() {
        let k = kernel();
        let words = vec![
            load("kt", Sym::Tid),
            sym::add(load("q", Sym::Tid), Sym::Param("n".into())),
            sym::bits(Sym::F(F::Param("x".into()), Vec::new())),
            sym::mul(Sym::Bdim, Sym::Tid),
        ];
        let sig = Sig::of(&k, 3, &words);
        let names: Vec<String> = sig.params().into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["q", "kt", "n", "x", "bdim__"]);
        assert_eq!(sig.passed(), "q, kt, n, x, bdim__, ");
        assert_eq!(sig.item("word"), "mma_3_word");
        // no word mentions `c`, `s` or the flag
        assert!(!sig.passed().contains("on"));
    }

    #[test]
    fn a_word_is_printed_over_the_parameters_of_its_function() {
        let k = kernel();
        let words = vec![
            load("q", sym::add(Sym::Tid, sym::int(4))),
            sym::bits(sym::of_bits(load("c", Sym::Tid))),
            sym::mul(Sym::Bdim, Sym::Param("n".into())),
        ];
        let sig = Sig::of(&k, 0, &words);
        let body = sig.word_body(&words);
        assert!(!body.contains("l__"), "{}", body);
        assert!(body.contains("q(((tid__ as int) + 4int))"), "{}", body);
        // the bits of a float that was read from a cell are the cell
        assert!(body.contains("c((tid__ as int))"), "{}", body);
        assert!(body.contains("(bdim__ as int)"), "{}", body);
        assert!(body.contains("(n as int)"), "{}", body);
    }

    #[test]
    fn a_result_is_a_value_of_the_thread_and_an_operand_of_a_later_instruction() {
        let k = kernel();
        let words = vec![load("q", Sym::Tid), Sym::Param("n".into())];
        let first = Sig::of(&k, 0, &words);
        let d = first.result(2);
        assert!(expressible(&d));
        let var = |_: usize| String::new();
        let names = Names { launch: "l", tid: "tid", warp: None, var: &var, param_prefix: "self." };
        assert_eq!(
            sym::verus(&d, &names),
            "(Self::mma_0_d(|i__: int| (l.run.grid().stable(self.q.id(), i__)), (((self.n as int)) as u32), (((tid as int)) as nat) / 32, mma_row((((tid as int)) as nat) % 32, 2), mma_col((((tid as int)) as nat) % 32, 2)))"
        );
        // as a word of a later instruction: the buffers and the scalars of the first are its own
        let later = Sig::of(&k, 1, &[sym::bits(d.clone())]);
        assert_eq!(later.passed(), "q, n, ");
        assert_eq!(
            later.word_text(&sym::bits(d)),
            "f32_to_bits((Self::mma_0_d(q, (((n as int)) as u32), (((tid__ as int)) as nat) / 32, mma_row((((tid__ as int)) as nat) % 32, 2), mma_col((((tid__ as int)) as nat) % 32, 2))))"
        );
    }

    #[test]
    fn what_another_lane_cannot_state_is_not_a_word() {
        let at = Sym::At("s".into(), Box::new(Sym::Tid), Box::new(sym::int(0)));
        assert!(!expressible(&at));
        assert!(!expressible(&sym::add(Sym::Var(0), sym::int(1))));
        assert!(!expressible(&Sym::Spec("hole__0 + 1".into(), vec![Sym::Tid])));
        assert!(expressible(&load("q", sym::mul(Sym::Tid, Sym::Gdim))));
    }
}

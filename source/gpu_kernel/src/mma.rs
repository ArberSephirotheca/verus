//! The multiply-accumulate of the tensor cores in a kernel body (`mma_bf16`, RFC 0012).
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
//! An instruction in a loop that accumulates into the register it takes as C
//! (`r = mma_bf16(r, a, b)`, `Acc`) has these for every iteration: they take the value of the
//! loop variable, and what the register holds at the head of an iteration is a function
//! defined by recursion on it (`mma_K_acc`): before the first iteration what the register
//! held before the loop (`mma_K_init`), then the result of the iteration before.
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

/// A load in a loop with barriers from a cell that a copy of 16 bytes of the same iteration
/// staged, where which of the four cells of the copy it is depends on the thread (a lane's
/// fragment of a tile; RFC 0015). What the thread loads is then one value, what that copy
/// carried in that cell, and the kernel has a lemma for it as for a word of a
/// multiply-accumulate: the lemma about any cell of the tile where the copies stage one
/// (`Origin::tile`), and otherwise one of this load (`staged_J`). The cases over the four
/// cells are cases of the lemma and not of the body.
#[derive(Clone, Debug)]
pub struct Staged {
    pub span: Span,
    pub origin: Origin,
    /// The variable of the loop with barriers, a `for v in lo..hi`.
    pub binder: usize,
    pub lo: Sym,
    pub hi: Sym,
}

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
    /// lane: each word is a function of the launch and the thread, and the instruction is
    /// outside every loop or an accumulator in one (`acc`). `None`: the instruction is
    /// checked for safety only, and what it returns is a value the inference does not know.
    pub words: Option<Vec<Sym>>,
    /// The instruction is `r = mma_bf16(r, a, b)` in a loop. Its words are then stated for
    /// every iteration: the six of A and B may mention the loop variable, and the four of C
    /// are the bits of what the register holds at the head of the iteration.
    pub acc: Option<Acc>,
    /// For the inference alone: the six words of A and B, if it knows them, whether or not
    /// the words of the instruction are stated.
    pub ab: Option<Vec<Sym>>,
    /// The cells that a word was loaded from and that a thread of the block stored in the
    /// block phase before: the word is stated as what that thread stored, and the body
    /// shows of each cell that it holds that.
    pub origins: Vec<Origin>,
}

/// A cell that the thread of a multiply-accumulate loads a word from, in a block phase that
/// is not the first, and the store of the block phase before that the cell has its value
/// from: the one store or asynchronous copy to the buffer in that phase whose index names a
/// thread for the cell (a copy is the thread's store in the block phase of the wait that
/// ends it).
#[derive(Clone, Debug, PartialEq)]
pub struct Origin {
    pub buf: String,
    /// The cell, for the thread of the instruction.
    pub index: Sym,
    /// The block phase of the store: a constant, or for a store in a loop with barriers
    /// around the instruction its phase in the iteration of the instruction.
    pub bp: Sym,
    /// The write sites of the store: one, or those of the cells of a copy of 16 bytes in
    /// the order of the cells.
    pub sites: Vec<usize>,
    /// Which of them stores to the cell, for the thread of the instruction: a constant, or
    /// a value that depends on the lane (the four lanes of a group load the four cells of
    /// one copy).
    pub which: Sym,
    /// The thread that stores to the cell there.
    pub thread: Sym,
    /// The iteration of each loop around the store in which it does, outermost first: a
    /// constant, or for the loop with barriers the iteration of the instruction.
    pub vars: Vec<Sym>,
    /// Of a copy: what the cell then holds, as one value for every lane (a cell of the
    /// source that depends on `which`, or zero).
    pub value: Option<Sym>,
    /// Of a copy whose cells lie side by side for the threads of the block: the tile that
    /// they make. The kernel then has one lemma about any cell of the tile (`tile_name`),
    /// and the load uses that one and has none of its own.
    pub tile: Option<Tile>,
    /// The variable of the loop with barriers around the load, where the store is in an
    /// iteration of that loop: its lemma is then about one iteration.
    pub round: Option<usize>,
    /// Where the cell is staged one iteration ahead (`sites` and `vars` are then of the
    /// copy that the iteration before the load's issued): the copy before the loop, which
    /// is the store of the block phase before the load's in the first iteration.
    pub first: Option<First>,
}

/// The copy before a loop with barriers that stages what the first iteration loads, where
/// every other iteration loads what the iteration before it staged: the write sites of its
/// cells, and the iteration of each loop around it (constants).
#[derive(Clone, Debug, PartialEq)]
pub struct First {
    pub sites: Vec<usize>,
    pub vars: Vec<Sym>,
}

/// The cells that the threads of a block stage with one copy each, where the copies lie
/// side by side and so do their sources (RFC 0015): thread `t` copies to the `cells` cells
/// from `first + cells * t` on what the `cells` cells of `src` from `src_first + cells * t`
/// on hold. Cell `i` of the destination is then a copy of cell `src_first + (i - first)`
/// of the source, whichever thread's copy it is in (thread `(i - first) / cells`). The
/// copy is under no condition, in no loop without barriers, and takes all of its source.
#[derive(Clone, Debug, PartialEq)]
pub struct Tile {
    /// The first cell of the tile: the same for every thread of the block.
    pub first: Sym,
    /// The cells of one copy: 4 of a copy of 16 bytes.
    pub cells: i128,
    /// The buffer the copies take, and the cell of it that the first cell of the tile is
    /// a copy of.
    pub src: String,
    pub src_first: Sym,
}

/// The name of the kernel's lemma about any cell of the tile that the cell of an origin is
/// in: one for a copy of the body, named by the write site of its first cell as the
/// footprint `wr_K` and the lemma `held_K` of that cell are.
pub fn tile_name(o: &Origin) -> String {
    format!("tile_{}", o.sites[0])
}

/// A register that a loop accumulates into: `r = mma_bf16(r, a, b)` is a statement of the
/// loop's body, and nothing else in the body changes `r`.
#[derive(Clone, Debug, PartialEq)]
pub struct Acc {
    /// The register.
    pub reg: String,
    /// The variable of the loop (`Sym::Var`): a `for v in lo..hi` outside every other loop.
    pub binder: usize,
    /// The first value of the variable, and its value after the last iteration (`lo` again
    /// if the loop does not run). The same for every thread of the block.
    pub lo: Sym,
    pub end: Sym,
    /// What the register holds before the loop: four floats.
    pub init: Vec<Sym>,
}

/// Can a word be stated of any lane? It is then a function of the launch and of the thread:
/// loads from buffers nobody stores to, parameters, literals, the thread and the launch, the
/// result of an earlier instruction that has such words itself, and a cell as it is when
/// the block starts (`Sym::At` in block phase 0: of a buffer argument that the kernel
/// stores to, what the device held before the launch).
pub fn expressible(s: &Sym) -> bool {
    expressible_in(s, None)
}

/// The same of a word of an instruction in the loop of variable `var`, stated for every
/// iteration: it may mention that variable.
pub fn expressible_in(s: &Sym, var: Option<usize>) -> bool {
    !s.mentions(&|x| match x {
        Sym::BlockLoad(..) | Sym::WarpLoad(..) | Sym::Mem(..) => true,
        Sym::At(_, _, bp) => bp.as_int() != Some(0),
        Sym::Var(v) => Some(*v) != var,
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
/// that a word mentions, each as a function of the cell (a buffer nobody stores to as every
/// thread of the launch loads it, a buffer the kernel stores to as it is when the block
/// starts), then the scalar parameters and the dimensions of the launch that a word
/// mentions.
#[derive(Clone, Debug)]
pub struct Sig {
    pub id: usize,
    /// The name of the kernel: the type that has the functions.
    kernel: String,
    bufs: Vec<String>,
    /// Those of `bufs` that the kernel stores to.
    entry: BTreeSet<String>,
    scalars: Vec<(String, Scalar)>,
    dims: Vec<Dim>,
    /// An accumulator in a loop: the functions that are about one iteration take the value
    /// of the loop variable (`v__`) after these.
    pub looped: bool,
}

/// The variable of the closures that stand for a buffer.
const CELL: &str = "i__";

/// Cell `i__` of a buffer inside a template: as every thread of the launch loads it, or
/// (`entry`: a buffer the kernel stores to) as it is when the block starts.
fn cells(buf: &str, entry: bool) -> String {
    if entry {
        format!("{}{}({CELL}, 0, 0)", sym::AT, buf)
    } else {
        format!("{}{}({CELL})", sym::STABLE, buf)
    }
}

/// The closure that stands for the buffer argument `buf`, which the kernel stores to, in
/// the template of a result (`Sig::prefix`), and the one that the host has for it: the
/// cells when the block starts are the cells of the device before the launch.
pub fn entry_closures(buf: &str) -> (String, String) {
    (
        format!("|{CELL}: int| ({})", cells(buf, true)),
        format!("|{CELL}: int| ({}{}({CELL}))", sym::BEFORE, buf),
    )
}

/// Inside the functions of an instruction a buffer is a function of the cell, whichever of
/// the two it is: a cell when the block starts is printed like a cell every thread loads.
fn at_entry(s: &Sym) -> Sym {
    s.replace(&|x| match x {
        Sym::At(b, i, bp) if bp.as_int() == Some(0) => Some(Sym::Load(b.clone(), i.clone())),
        _ => None,
    })
}

/// One of the specification functions of an instruction.
pub struct Item {
    /// `mma_K_WHAT`
    pub what: &'static str,
    /// Its parameters after the signature's.
    pub last: String,
    pub ty: &'static str,
    /// What decreases, of a function that is defined by recursion.
    pub decreases: Option<String>,
    pub body: String,
    pub doc: String,
}

impl Sig {
    pub fn of(kernel: &Kernel, id: usize, words: &[Sym]) -> Sig {
        let (mut bufs, mut scalars, mut dims) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        let mut entry = BTreeSet::new();
        for w in words {
            w.walk(&mut |x| match x {
                Sym::Load(b, _) => {
                    bufs.insert(b.clone());
                }
                Sym::At(b, _, _) => {
                    bufs.insert(b.clone());
                    entry.insert(b.clone());
                }
                // (the result of an earlier instruction: the buffers its words mention)
                Sym::Spec(template, _) => {
                    bufs.extend(sym::template_cells(template, sym::STABLE));
                    for b in sym::template_cells(template, sym::AT) {
                        bufs.insert(b.clone());
                        entry.insert(b);
                    }
                }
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
        let mut sig = Sig {
            id,
            kernel: kernel.name.to_string(),
            bufs: Vec::new(),
            entry,
            scalars: Vec::new(),
            dims: Vec::new(),
            looped: false,
        };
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

    /// Of an accumulator: what its six words of A and B, the register before the loop and
    /// the first value of the loop variable mention.
    pub fn looped(kernel: &Kernel, id: usize, ab: &[Sym], acc: &Acc) -> Sig {
        let mut all: Vec<Sym> = ab.to_vec();
        all.extend(acc.init.iter().cloned());
        all.push(acc.lo.clone());
        Sig { looped: true, ..Sig::of(kernel, id, &all) }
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
    /// cells that every thread of the launch loads (of a buffer the kernel stores to: the
    /// cells when the block starts), a scalar and a dimension are holes. Hole 0 is the
    /// thread, which the prefix does not use.
    pub fn prefix(&self) -> (String, Vec<Sym>) {
        let mut text = String::new();
        let mut args = vec![Sym::Tid];
        for b in &self.bufs {
            text.push_str(&format!("|{CELL}: int| ({}), ", cells(b, self.entry.contains(b))));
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

    /// The prefix, and after it the value `at` of the loop variable if there is one.
    fn prefix_at(&self, at: Option<&Sym>) -> (String, Vec<Sym>) {
        let (mut text, mut args) = self.prefix();
        if let Some(at) = at {
            text.push_str(&format!("{}{}, ", sym::HOLE, args.len()));
            args.push(at.clone());
        }
        (text, args)
    }

    /// Element `e` of the thread's fragment of the result: `mma_K_d` at the row and the
    /// column that PTX gives the lane. It is a value of the thread as the expression of a
    /// loop invariant is one (`Sym::Spec`): stated for another thread by putting that
    /// thread into the hole, and for the host by reading the buffers before the launch.
    pub fn result(&self, e: usize) -> Sym {
        self.result_at(e, None)
    }

    /// The same of an accumulator, in the iteration in which the loop variable is `at`.
    pub fn result_at(&self, e: usize, at: Option<&Sym>) -> Sym {
        let (prefix, args) = self.prefix_at(at);
        let tid = format!("(({}0) as nat)", sym::HOLE);
        let template = format!(
            "Self::{d}({prefix}{tid} / 32, mma_row({tid} % 32, {e}), mma_col({tid} % 32, {e}))",
            d = self.item("d"),
        );
        Sym::F(F::Kept, vec![Sym::Spec(template, args)])
    }

    /// Element `e` of what the thread's register holds at the head of the iteration in
    /// which the loop variable is `at` (after the loop: at its value then): `mma_K_acc`.
    pub fn acc(&self, e: usize, at: &Sym) -> Sym {
        let (prefix, args) = self.prefix_at(Some(at));
        let template =
            format!("Self::{}({prefix}(({}0) as nat), {e})", self.item("acc"), sym::HOLE);
        Sym::F(F::Kept, vec![Sym::Spec(template, args)])
    }

    /// The ten words of an accumulator: the six of A and B, then the bits of what the
    /// register holds at the head of the iteration.
    pub fn acc_words(&self, ab: &[Sym], acc: &Acc) -> Vec<Sym> {
        let mut words = ab.to_vec();
        words.extend((0..4).map(|e| sym::bits(self.acc(e, &Sym::Var(acc.binder)))));
        words
    }

    /// A text of `sym::verus` for the launch `l__`, over the parameters of the functions:
    /// a buffer is its function of the cell, a dimension its parameter.
    fn over_params(&self, mut t: String) -> String {
        for b in &self.bufs {
            let cell = format!("l__.run.grid().stable({}.id(), ", b);
            t = t.replace(&format!("|{CELL}: int| ({cell}{CELL}))"), b);
            t = t.replace(&cell, &format!("{}(", b));
            // (inside the result of an earlier instruction: the cells when the block starts)
            t = t.replace(&format!("|{CELL}: int| (l__.run.at({}.id(), {CELL}, 0, 0))", b), b);
        }
        for d in &self.dims {
            t = t
                .replace(&format!("(l__.{} as int)", d.field()), &format!("({} as int)", d.name()));
        }
        t
    }

    /// A value inside the functions, as an `int` (a float: as an `f32`): for thread `tid__`
    /// and, of an accumulator, the iteration in which the loop variable is `v__`.
    fn text(&self, s: &Sym) -> String {
        let var = |_: usize| "v__".to_string();
        let names = Names { launch: "l__", tid: "tid__", warp: None, var: &var, param_prefix: "" };
        self.over_params(sym::verus(&at_entry(s), &names))
    }

    /// A word inside `mma_K_word`: over the parameters of that function, for thread `tid__`
    /// (and, of an accumulator, the iteration in which the loop variable is `v__`).
    pub fn word_text(&self, w: &Sym) -> String {
        let var = |_: usize| "v__".to_string();
        let names = Names { launch: "l__", tid: "tid__", warp: None, var: &var, param_prefix: "" };
        self.over_params(sym::verus_u32(&at_entry(w), &names))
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
    /// has the operand of the run. Of an accumulator they are about one iteration (`v__`
    /// before `warp__`); its A and B are read from `mma_K_ab` and its C from `mma_K_acc`,
    /// so that the recursion goes through `_acc`, `_d` and `_c` alone.
    pub fn layout(&self) -> [(&'static str, &'static str, &'static str, String); 4] {
        let p = self.passed();
        let v = if self.looped { "v__, " } else { "" };
        let (a, b, c) = (self.item("a"), self.item("b"), self.item("c"));
        let word = self.item(if self.looped { "ab" } else { "word" });
        let in_c = if self.looped {
            format!("Self::{}({p}{v}warp__ * 32 + lane__, i__)", self.item("acc"))
        } else {
            format!("f32_of_bits(Self::{word}({p}warp__ * 32 + lane__, 6 + i__))")
        };
        [
            (
                "d",
                "r__: int, j__: int",
                "f32",
                format!(
                    "mma_bf16_elem(r__, j__, Seq::new(16, |k__: int| Self::{a}({p}{v}warp__, r__, k__)), Seq::new(16, |k__: int| Self::{b}({p}{v}warp__, k__, j__)), Self::{c}({p}{v}warp__, r__, j__))"
                ),
            ),
            (
                "a",
                "r__: int, k__: int",
                "u32",
                format!(
                    "{{ let lane__ = ((r__ % 8) * 4 + (k__ % 8) / 2) as nat; let reg__ = ((if k__ >= 8 {{ 2int }} else {{ 0 }}) + (if r__ >= 8 {{ 1int }} else {{ 0 }})) as nat; half(Self::{word}({p}{v}warp__ * 32 + lane__, reg__), (k__ % 2) as nat) }}"
                ),
            ),
            (
                "b",
                "k__: int, j__: int",
                "u32",
                format!(
                    "{{ let lane__ = (j__ * 4 + (k__ % 8) / 2) as nat; let reg__ = (if k__ >= 8 {{ 5int }} else {{ 4 }}) as nat; half(Self::{word}({p}{v}warp__ * 32 + lane__, reg__), (k__ % 2) as nat) }}"
                ),
            ),
            (
                "c",
                "r__: int, j__: int",
                "f32",
                format!(
                    "{{ let lane__ = ((r__ % 8) * 4 + j__ / 2) as nat; let i__ = ((if r__ >= 8 {{ 2int }} else {{ 0 }}) + j__ % 2) as nat; {in_c} }}"
                ),
            ),
        ]
    }

    /// The specification functions of the instruction at line `line` of the kernel, in the
    /// order in which they are written: `words` are its ten words, `acc` says whether it is
    /// an accumulator.
    pub fn items(&self, words: &[Sym], acc: Option<&Acc>, line: usize) -> Vec<Item> {
        let p = self.passed();
        let mut out = Vec::new();
        let lo = acc.map(|a| self.text(&a.lo)).unwrap_or_default();
        match acc {
            None => out.push(Item {
                what: "word",
                last: "tid__: nat, slot__: nat".into(),
                ty: "u32",
                decreases: None,
                body: self.word_body(words),
                doc: format!(
                    " Word `slot__` of what thread `tid__` supplies to the multiply-accumulate at line {line} of the kernel: registers 0 to 3 of A, 4 and 5 of B, and in 6 to 9 the bits of its four elements of C. A buffer is a function of the cell."
                ),
            }),
            Some(acc) => {
                let var = &acc.reg;
                out.push(Item {
                    what: "ab",
                    last: "v__: int, tid__: nat, slot__: nat".into(),
                    ty: "u32",
                    decreases: None,
                    body: self.word_body(&words[..6]),
                    doc: format!(
                        " Word `slot__` of what thread `tid__` supplies as A and B to the multiply-accumulate at line {line} of the kernel, in the iteration in which the loop variable is `v__`: registers 0 to 3 of A, 4 and 5 of B. A buffer is a function of the cell."
                    ),
                });
                let mut init = String::new();
                for (e, f) in acc.init.iter().enumerate() {
                    let t = self.text(f);
                    if e + 1 < acc.init.len() {
                        init.push_str(&format!("if e__ == {} {{ {} }} else ", e, t));
                    } else {
                        init.push_str(&format!("{{ {} }}", t));
                    }
                }
                out.push(Item {
                    what: "init",
                    last: "tid__: nat, e__: nat".into(),
                    ty: "f32",
                    decreases: None,
                    body: init,
                    doc: format!(
                        " Element `e__` of what the register `{var}` of thread `tid__` holds before the loop."
                    ),
                });
                out.push(Item {
                    what: "acc",
                    last: "v__: int, tid__: nat, e__: nat".into(),
                    ty: "f32",
                    decreases: Some(format!("v__ - {lo}, 0int")),
                    body: format!(
                        "if v__ <= {lo} {{ Self::{init}({p}tid__, e__) }} else {{ Self::{d}({p}v__ - 1, tid__ / 32, mma_row(tid__ % 32, e__), mma_col(tid__ % 32, e__)) }}",
                        init = self.item("init"),
                        d = self.item("d"),
                    ),
                    doc: format!(
                        " Element `e__` of what the register `{var}` of thread `tid__` holds at the head of the iteration in which the loop variable is `v__` (and after the loop, with the value the variable has then): what it held before the loop, then the thread's fragment of what the multiply-accumulate at line {line} computed in the iteration before."
                    ),
                });
                out.push(Item {
                    what: "word",
                    last: "v__: int, tid__: nat, slot__: nat".into(),
                    ty: "u32",
                    decreases: None,
                    body: format!(
                        "if slot__ < 6 {{ Self::{ab}({p}v__, tid__, slot__) }} else {{ f32_to_bits(Self::{acc}({p}v__, tid__, (slot__ - 6) as nat)) }}",
                        ab = self.item("ab"),
                        acc = self.item("acc"),
                    ),
                    doc: " Word `slot__` of what thread `tid__` supplies to it in that iteration: in 6 to 9 the bits of the register.".into(),
                });
            }
        }
        let v = if self.looped { "v__: int, " } else { "" };
        for (what, last, ty, body) in self.layout() {
            let doc = match what {
                "d" => {
                    " Element (r__, j__) of what that multiply-accumulate computes in warp `warp__`: the device's function of row r__ of A, column j__ of B and C[r__][j__], each taken from the lane and the register that hold it (PTX's layout of the fragments). The definition is folded: a proof that needs it opens it with `reveal`."
                }
                "a" => " Element (r__, k__) of its A: one half of a register of a lane.",
                "b" => " Element (k__, j__) of its B: one half of a register of a lane.",
                _ if self.looped => {
                    " Element (r__, j__) of its C: an element of the register of a lane."
                }
                _ => " Element (r__, j__) of its C: the float whose bits a lane supplies.",
            };
            let rank = match what {
                "d" => Some(2),
                "c" => Some(1),
                _ => None,
            };
            out.push(Item {
                what,
                last: format!("{v}warp__: nat, {last}"),
                ty,
                decreases: rank.filter(|_| self.looped).map(|k| format!("v__ - {lo}, {k}int")),
                body,
                doc: doc.into(),
            });
        }
        out
    }

    /// The proof of `mma_K_kept(&self, l, warp, r, j)`: `prefix` is the arguments of the
    /// instruction's functions in the kernel (`Sig::prefix`, printed for the launch `l`; of
    /// an accumulator with the loop variable after them), `pos` its position in the
    /// schedule of the warp.
    pub fn kept_proof(&self, prefix: &str, pos: &str) -> String {
        let (a, b) = (self.item("a"), self.item("b"));
        // (an accumulator: the lane supplied the bits of its register, and C is the register)
        let of_bits = if self.looped {
            format!(
                "lemma_f32_of_its_bits(Self::{}({prefix}warp * 32 + ((r % 8) * 4 + j / 2) as nat, ((if r >= 8 {{ 2int }} else {{ 0 }}) + j % 2) as nat));",
                self.item("acc")
            )
        } else {
            String::new()
        };
        let operand = |lane: &str, slot: &str| {
            format!(
                "assert(self.mma_inv(l, warp, {pos}, {lane}, {slot}, l.run.mma_operand(warp, {pos}, {lane}, {slot})));"
            )
        };
        let c_lane = "((r % 8) * 4 + j / 2) as nat";
        let c_slot = "(6 + (if r >= 8 { 2int } else { 0 }) + j % 2) as nat";
        format!(
            "{{ reveal({ty}::{d}); assert forall|k__: int| 0 <= k__ < 16 implies mma_a(l.run, warp, {pos}, r, k__) == Self::{a}({prefix}warp, r, k__) by {{ let lane__ = ((r % 8) * 4 + (k__ % 8) / 2) as nat; let i__ = ((if k__ >= 8 {{ 4int }} else {{ 0 }}) + (if r >= 8 {{ 2int }} else {{ 0 }}) + k__ % 2) as nat; {in_a} }} \
             assert forall|k__: int| 0 <= k__ < 16 implies mma_b(l.run, warp, {pos}, k__, j) == Self::{b}({prefix}warp, k__, j) by {{ let lane__ = (j * 4 + (k__ % 8) / 2) as nat; let i__ = ((if k__ >= 8 {{ 2int }} else {{ 0 }}) + k__ % 2) as nat; {in_b} }} \
             {in_c} {of_bits} \
             assert(Seq::new(16, |k__: int| mma_a(l.run, warp, {pos}, r, k__)) =~= Seq::new(16, |k__: int| Self::{a}({prefix}warp, r, k__))); \
             assert(Seq::new(16, |k__: int| mma_b(l.run, warp, {pos}, k__, j)) =~= Seq::new(16, |k__: int| Self::{b}({prefix}warp, k__, j))); }}",
            ty = self.kernel,
            d = self.item("d"),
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
        let at = |bp: i128| Sym::At("s".into(), Box::new(Sym::Tid), Box::new(sym::int(bp)));
        // a cell in a block phase after the first: what it holds then depends on the stores
        assert!(!expressible(&at(1)));
        // a cell when the block starts is a function of the launch
        assert!(expressible(&at(0)));
        assert!(!expressible(&Sym::Spec("hole__0 + 1".into(), vec![Sym::Tid])));
        assert!(expressible(&load("q", sym::mul(Sym::Tid, Sym::Gdim))));
        // a loop variable: only in a word that is stated for every iteration of that loop
        let in_loop = load("q", sym::add(Sym::Var(0), Sym::Tid));
        assert!(!expressible(&in_loop));
        assert!(expressible_in(&in_loop, Some(0)));
        assert!(!expressible_in(&in_loop, Some(1)));
    }

    #[test]
    fn a_buffer_the_kernel_stores_to_is_a_function_of_the_cell_as_the_others() {
        let k = kernel();
        let at = Sym::At("s".into(), Box::new(Sym::Tid), Box::new(sym::int(0)));
        let words = vec![load("q", Sym::Tid), sym::bits(sym::of_bits(at))];
        let sig = Sig::of(&k, 0, &words);
        assert_eq!(sig.passed(), "q, s, ");
        // inside the functions it is read like any other
        assert!(sig.word_body(&words).contains("s((tid__ as int))"), "{}", sig.word_body(&words));
        // in the kernel it is the cell when the block starts, and the host has the device's
        let (prefix, _) = sig.prefix();
        assert_eq!(prefix, "|i__: int| (stable__q(i__)), |i__: int| (at__s(i__, 0, 0)), ");
        let (in_kernel, on_host) = entry_closures("s");
        assert!(prefix.contains(&in_kernel));
        assert_eq!(on_host, "|i__: int| (mem__s(i__))");
        // as a word of a later instruction, the result brings the buffer with it
        let later = Sig::of(&k, 1, &[sym::bits(sig.result(0))]);
        assert_eq!(later.passed(), "q, s, ");
        let text = later.word_text(&sym::bits(sig.result(0)));
        assert!(text.starts_with("f32_to_bits((Self::mma_0_d(q, s, "), "{}", text);
    }

    #[test]
    fn the_functions_of_an_accumulator_take_the_iteration() {
        let k = kernel();
        let ab: Vec<Sym> = (0..6)
            .map(|r| load("q", sym::add(sym::mul(Sym::Var(2), sym::int(8)), sym::int(r))))
            .collect();
        let acc = Acc {
            reg: "d".into(),
            binder: 2,
            lo: Sym::Param("n".into()),
            end: sym::add(Sym::Param("n".into()), sym::int(4)),
            init: (0..4).map(|e| sym::of_bits(load("c", sym::int(e)))).collect(),
        };
        let sig = Sig::looped(&k, 5, &ab, &acc);
        // what A and B, the register before the loop and the first value of the variable mention
        assert_eq!(sig.passed(), "q, c, n, ");
        let words = sig.acc_words(&ab, &acc);
        assert_eq!(words.len(), 10);
        let var = |v: usize| format!("v{}", v);
        let names = Names { launch: "l", tid: "tid", warp: None, var: &var, param_prefix: "self." };
        // the C of an iteration is the register at its head, the result is of that iteration
        assert_eq!(
            sym::verus(&words[6], &names),
            "(f32_to_bits((Self::mma_5_acc(|i__: int| (l.run.grid().stable(self.q.id(), i__)), |i__: int| (l.run.grid().stable(self.c.id(), i__)), (((self.n as int)) as u32), (v2 as int), (((tid as int)) as nat), 0))) as int)"
        );
        assert!(
            sym::verus(&sig.result_at(1, Some(&Sym::Var(2))), &names)
                .contains("(v2 as int), (((tid as int)) as nat) / 32, mma_row("),
        );
        let items = sig.items(&words, Some(&acc), 7);
        let names: Vec<&str> = items.iter().map(|i| i.what).collect();
        assert_eq!(names, ["ab", "init", "acc", "word", "d", "a", "b", "c"]);
        let item = |what: &str| items.iter().find(|i| i.what == what).unwrap();
        // the recursion: the register is what it was, or the result of the iteration before
        assert_eq!(
            item("acc").body,
            "if v__ <= (n as int) { Self::mma_5_init(q, c, n, tid__, e__) } else { Self::mma_5_d(q, c, n, v__ - 1, tid__ / 32, mma_row(tid__ % 32, e__), mma_col(tid__ % 32, e__)) }"
        );
        assert_eq!(item("acc").decreases.as_deref(), Some("v__ - (n as int), 0int"));
        assert_eq!(item("c").decreases.as_deref(), Some("v__ - (n as int), 1int"));
        assert_eq!(item("d").decreases.as_deref(), Some("v__ - (n as int), 2int"));
        // A and B are read from the six words, which are not in the recursion
        assert!(item("a").decreases.is_none() && item("ab").decreases.is_none());
        assert!(
            item("a").body.contains("Self::mma_5_ab(q, c, n, v__, warp__ * 32 + lane__, reg__)")
        );
        assert!(
            item("c").body.contains("Self::mma_5_acc(q, c, n, v__, warp__ * 32 + lane__, i__)")
        );
        assert!(
            item("ab").body.contains("q(((8int * (v__ as int)) + 1int))"),
            "{}",
            item("ab").body
        );
        assert!(item("init").body.contains("f32_of_bits(c(1int))"), "{}", item("init").body);
        // an instruction outside every loop has the five it had
        let plain = Sig::of(&k, 0, &ab[..1]);
        let names: Vec<&str> = plain.items(&words, None, 7).iter().map(|i| i.what).collect();
        assert_eq!(names, ["word", "d", "a", "b", "c"]);
    }
}

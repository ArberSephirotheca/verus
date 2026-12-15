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
//! Where the loop carries other locals besides (`Carried`), the recursion goes through what
//! the instruction takes as well: the six words of A and B may be made of what a local holds
//! or a shuffle gives in the iteration (`Acc::linked`), and the register may be changed
//! before the instruction takes it (`Acc::taken`, the function `mma_K_held`).
//!
//! An instruction of such a loop that accumulates into no register (`InLoop`) has them for
//! every iteration as well, and without the recursion: its ten words are values of the
//! iteration it is in, which may be made of what an earlier instruction of the same
//! iteration computed.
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
    /// outside every loop, an accumulator in one (`acc`) or stated for every iteration of
    /// one (`in_loop`). `None`: the instruction is checked for safety only, and what it
    /// returns is a value the inference does not know.
    pub words: Option<Vec<Sym>>,
    /// The instruction is `r = mma_bf16(c, a, b)` in a loop, where `c` is `r` or is made of
    /// it. Its words are then stated for every iteration: the six of A and B may mention the
    /// loop variable, and the four of C are the bits of what the register holds at the head
    /// of the iteration, or of what the iteration has made of that (`Acc::taken`).
    pub acc: Option<Acc>,
    /// The instruction is in a loop and accumulates into no register of it, and its ten
    /// words are values of the iteration: they are stated for every iteration, as those of
    /// an accumulator are.
    pub in_loop: Option<InLoop>,
    /// For the inference alone: the six words of A and B, if it knows them, whether or not
    /// the words of the instruction are stated.
    pub ab: Option<Vec<Sym>>,
    /// The same of the four floats of C.
    pub c: Option<Vec<Sym>>,
    /// The cells that a word was loaded from and that a thread of the block stored in the
    /// block phase before: the word is stated as what that thread stored, and the body
    /// shows of each cell that it holds that.
    pub origins: Vec<Origin>,
}

impl Mma {
    /// The loop for every iteration of which the words are stated, of an instruction that
    /// is in one: its variable, the first value of the variable and its value after the
    /// last iteration.
    pub fn looped(&self) -> Option<(usize, &Sym, &Sym)> {
        match (&self.acc, &self.in_loop) {
            (Some(a), _) => Some((a.binder, &a.lo, &a.end)),
            (None, Some(l)) => Some((l.binder, &l.lo, &l.end)),
            (None, None) => None,
        }
    }
}

/// A multiply-accumulate in a loop that accumulates into no register of the loop
/// (`let s = mma_bf16(c, a, b);`): what the lanes supply are values of the iteration it is
/// in, made of the loop variable, of cells that the iteration staged and of what an earlier
/// instruction of the iteration computed, and of nothing that a register of the loop holds
/// at the head of the iteration. The loop is a `for v in lo..hi` outside every other loop,
/// as the loop of an accumulator.
#[derive(Clone, Debug, PartialEq)]
pub struct InLoop {
    /// The variable of the loop.
    pub binder: usize,
    /// The first value of the variable, and its value after the last iteration.
    pub lo: Sym,
    pub end: Sym,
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
    /// A register that the iteration assigns again after the instruction (RFC 0015, stage
    /// 3; one of the locals of `Carried`): what its four elements hold at the head of the
    /// next iteration, as values of this one. `None`: the lane's fragment of the result,
    /// and nothing else in the loop is carried.
    pub next: Option<Vec<Sym>>,
    /// What the functions of the instruction take besides what its own words mention: the
    /// values of the locals that the loop carries with the register (`Carried::mentions`).
    pub also: Vec<Sym>,
    /// What the instruction takes as C in an iteration that changes the register before it
    /// (the rescaling of what was accumulated so far), as values of the iteration. `None`:
    /// what the register holds at the head of the iteration.
    pub taken: Option<Vec<Sym>>,
    /// The six words of A and B are made of what a local that the loop carries holds, or of
    /// what a shuffle gives, in the iteration: their functions are part of the recursion.
    pub linked: bool,
    /// The places of `mma_K_acc` and of the functions of the instruction in what decreases:
    /// the second is that of the first of them (`Place`).
    pub rank: (usize, usize),
}

/// The order of the functions of one instruction in what decreases, where its register is
/// carried with other locals: each is made of those before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    Ab,
    Held,
    Line,
    C,
    D,
    Frag,
}

/// The places that the functions of one instruction of `Carried` take.
pub const PLACES: usize = Place::Frag as usize + 1;

impl Acc {
    /// The register of an accumulator of RFC 0012, which only the instruction assigns.
    pub fn plain(reg: String, binder: usize, lo: Sym, end: Sym, init: Vec<Sym>) -> Acc {
        Acc {
            reg,
            binder,
            lo,
            end,
            init,
            next: None,
            also: Vec::new(),
            taken: None,
            linked: false,
            rank: (0, 1),
        }
    }

    /// The place of one of the functions of the instruction in what decreases. (Of an
    /// accumulator of RFC 0012 only `mma_K_c` and `_d` are in the recursion.)
    fn place(&self, of: Place) -> usize {
        match (&self.next, of) {
            (None, Place::C) => self.rank.1,
            (None, _) => self.rank.1 + 1,
            (Some(_), of) => self.rank.1 + of as usize,
        }
    }

    /// The function that has what the instruction takes as C: `mma_K_held` where the
    /// iteration changes the register before the instruction, and otherwise `mma_K_acc`.
    fn source(&self) -> &'static str {
        if self.taken.is_some() { "held" } else { "acc" }
    }
}

/// The locals of a loop that an iteration assigns and the next one reads, where the
/// expansion derives what each holds (RFC 0015, stage 3): floats, and registers of four
/// floats that a multiply-accumulate of the loop takes as its C (`Acc::next`). What a local
/// holds at the head of an iteration is then a function of the iteration and the thread,
/// defined by recursion as `mma_K_acc` is: the value before the loop, then the last value of
/// the iteration before. A shuffle in such a loop gives a lane what the lane that it names
/// supplied, which is a function of the iteration and that lane as well (`Shuffle`). The
/// loop is a `for v in lo..hi` outside every other loop, as the loop of an accumulator.
#[derive(Clone, Debug)]
pub struct Carried {
    /// The variable of the loop.
    pub binder: usize,
    pub lo: Sym,
    pub end: Sym,
    /// The floats, in the order of their functions: the last value of one may name the
    /// function of an earlier one at the next iteration.
    pub locals: Vec<Local>,
    /// The shuffles whose operand is stated of every lane, in the order of the walk.
    pub shuffles: Vec<Shuffle>,
    /// The multiply-accumulates whose registers the loop carries, by number.
    pub accs: Vec<usize>,
    /// Every value that the functions are made of: what they mention is what they take.
    pub mentions: Vec<Sym>,
    /// The last values of the floats in an iteration, each with the function of the local at
    /// the next iteration, in the order in which they are put in. The functions are defined
    /// without these names (the recursion goes down); the lemmas that open them have them.
    pub names: Vec<(Sym, Sym)>,
}

impl Carried {
    /// A value of an iteration, with the last values of the floats under their names.
    pub fn named(&self, x: &Sym) -> Sym {
        self.names
            .iter()
            .fold(x.clone(), |x, (from, to)| x.replace(&|part| (part == from).then(|| to.clone())))
    }
}

/// A float local that a loop carries.
#[derive(Clone, Debug)]
pub struct Local {
    pub name: String,
    /// What it holds before the loop.
    pub init: Sym,
    /// What it holds at the head of the next iteration, as a value of this one.
    pub next: Sym,
}

/// A shuffle by a constant mask in a loop that carries locals.
#[derive(Clone, Debug)]
pub struct Shuffle {
    /// Its number among the shuffles of the kernel, in the order of the walk.
    pub id: usize,
    pub span: Span,
    /// Its position in the warp schedule.
    pub pos: Sym,
    pub mask: i128,
    /// What the thread supplies, a float.
    pub operand: Sym,
    /// The place of its function in what decreases.
    pub rank: usize,
}

/// The name of the function of a float local that a loop carries.
pub fn at_name(local: &str) -> String {
    format!("{}_at", local)
}

/// The name of the function of what a thread supplies to shuffle `id`.
pub fn shfl_name(id: usize) -> String {
    format!("shfl_{}", id)
}

/// Is the template that of a function that the expansion derives (of a multiply-accumulate,
/// of a carried local, of a shuffle)? What such a function says of a thread it says of any.
pub fn derived(template: &str) -> bool {
    let Some(rest) = template.strip_prefix("Self::") else { return false };
    let name: String =
        rest.chars().take_while(|c| *c == '_' || c.is_ascii_alphanumeric()).collect();
    rest[name.len()..].starts_with('(')
        && (name.starts_with("mma_") || name.starts_with("shfl_") || name.ends_with("_at"))
}

/// The instruction of which a template names an element of the result (`Self::mma_J_d(..)`).
pub fn result_of(template: &str) -> Option<usize> {
    let rest = template.strip_prefix("Self::mma_")?;
    let (id, rest) = rest.split_once('_')?;
    if rest.starts_with("d(") { id.parse().ok() } else { None }
}

/// Can a local of this name have a function `NAME_at`? Not where the name is one of those
/// the expansion writes itself (`wr_3_at` is the footprint of a store in a loop).
pub fn can_carry(local: &str) -> bool {
    let generated = ["wr_", "rd_", "mma_", "shfl_", "held_", "val_", "alone_", "tile_"];
    !generated.iter().any(|p| local.starts_with(p)) && !local.ends_with("__")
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
        Sym::Spec(template, _) => !derived(template),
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
    /// An instruction of a loop that accumulates into no register (`InLoop`): its functions
    /// take the value of the loop variable as those of an accumulator do, and read its C
    /// from its words as those of an instruction outside every loop do.
    in_loop: bool,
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
    /// The definition is folded (`#[verifier::opaque]`): a proof that needs it opens it.
    pub folded: bool,
}

/// A lemma of the kernel type that opens folded functions by one step. It takes what the
/// functions take, a buffer as a function of the cell, so that a lemma of the author calls it
/// with the cells that the host has.
pub struct Lemma {
    pub name: String,
    /// Its parameters after the signature's.
    pub last: String,
    pub requires: Vec<String>,
    pub ensures: Vec<String>,
    pub proof: String,
    pub doc: String,
}

/// The four elements of a register, as the body of a function of `e__`.
fn by_element(texts: &[String]) -> String {
    let mut out = String::new();
    for (e, t) in texts.iter().enumerate() {
        if e + 1 < texts.len() {
            out.push_str(&format!("if e__ == {} {{ {} }} else ", e, t));
        } else {
            out.push_str(&format!("{{ {} }}", t));
        }
    }
    out
}

/// A function of a carried local or of a shuffle: its name, and what it is.
pub struct Named {
    pub name: String,
    pub item: Item,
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
            in_loop: false,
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
        all.extend(acc.also.iter().cloned());
        Sig { looped: true, ..Sig::of(kernel, id, &all) }
    }

    /// The same arguments for the functions of instruction `id` (of the registers of
    /// `Sig::carried`: their functions take what those of the locals take).
    pub fn numbered(&self, id: usize) -> Sig {
        Sig { id, ..self.clone() }
    }

    /// Of an instruction of a loop that accumulates into no register: what its ten words
    /// mention.
    pub fn in_loop(kernel: &Kernel, id: usize, words: &[Sym]) -> Sig {
        Sig { looped: true, in_loop: true, ..Sig::of(kernel, id, words) }
    }

    /// Of the instruction `m`, whose words are `words`.
    pub fn stated(kernel: &Kernel, m: &Mma, words: &[Sym]) -> Sig {
        match (&m.acc, &m.in_loop) {
            (Some(acc), _) => Sig::looped(kernel, m.id, &words[..6], acc),
            (None, Some(_)) => Sig::in_loop(kernel, m.id, words),
            (None, None) => Sig::of(kernel, m.id, words),
        }
    }

    /// Of the locals that a loop carries and of its shuffles: what any of the values of the
    /// loop mentions. The functions of its multiply-accumulates take the same (`Acc::also`).
    pub fn carried(kernel: &Kernel, c: &Carried) -> Sig {
        let mut all = c.mentions.clone();
        all.push(c.lo.clone());
        Sig { looped: true, ..Sig::of(kernel, 0, &all) }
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

    /// Element `e` of the thread's fragment of the result of an accumulator in the
    /// iteration in which the loop variable is `at`: `mma_K_d` at the lane's row and column
    /// (`result_at`), and of a register that the loop carries the folded `mma_K_frag`.
    pub fn fragment(&self, e: usize, at: &Sym, acc: &Acc) -> Sym {
        if acc.next.is_none() { self.result_at(e, Some(at)) } else { self.frag(e, at) }
    }

    /// The same of a register that the loop carries: `mma_K_frag`.
    pub fn frag(&self, e: usize, at: &Sym) -> Sym {
        let (prefix, args) = self.prefix_at(Some(at));
        let template =
            format!("Self::{}({prefix}(({}0) as nat), {e})", self.item("frag"), sym::HOLE);
        Sym::F(F::Kept, vec![Sym::Spec(template, args)])
    }

    /// What the float local `name` of the thread holds at the head of the iteration in
    /// which the loop variable is `at` (after the loop: at its value then): `NAME_at`.
    pub fn local_at(&self, name: &str, at: &Sym) -> Sym {
        let (prefix, args) = self.prefix_at(Some(at));
        let template = format!("Self::{}({prefix}(({}0) as nat))", at_name(name), sym::HOLE);
        Sym::F(F::Kept, vec![Sym::Spec(template, args)])
    }

    /// What the thread supplies to shuffle `id` in the iteration in which the loop variable
    /// is `at`: `shfl_N`.
    pub fn supplied(&self, id: usize, at: &Sym) -> Sym {
        let (prefix, args) = self.prefix_at(Some(at));
        let template = format!("Self::{}({prefix}(({}0) as nat))", shfl_name(id), sym::HOLE);
        Sym::F(F::Kept, vec![Sym::Spec(template, args)])
    }

    /// What that shuffle gives the thread: what the lane that the mask names supplies, the
    /// same function at that lane of the thread's warp.
    pub fn shuffled(&self, id: usize, mask: i128, at: &Sym) -> Sym {
        let (prefix, args) = self.prefix_at(Some(at));
        let tid = format!("(({}0) as nat)", sym::HOLE);
        let template = format!(
            "Self::{}({prefix}({tid} / 32) * 32 + xor_lane({tid} % 32, {mask}u32))",
            shfl_name(id)
        );
        Sym::F(F::Kept, vec![Sym::Spec(template, args)])
    }

    /// The ten words of an accumulator: the six of A and B, then the bits of what the
    /// register holds where the instruction takes it (`Acc::taken`).
    pub fn acc_words(&self, ab: &[Sym], acc: &Acc) -> Vec<Sym> {
        let mut words = ab.to_vec();
        words.extend((0..4).map(|e| {
            sym::bits(match &acc.taken {
                Some(taken) => taken[e].clone(),
                None => self.acc(e, &Sym::Var(acc.binder)),
            })
        }));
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
    /// before `warp__`); its A and B are read from `mma_K_ab` and its C from `mma_K_acc`
    /// (`_held`), so that the recursion goes through `_acc`, `_d` and `_c` alone. Of an
    /// instruction of a loop that accumulates into no register they are about one iteration
    /// too, and read `mma_K_word` of that iteration. Where the recursion goes through A and B
    /// as well (`Acc::linked`), a row of A and a column of B have folded functions of their
    /// own (`lines`), and `mma_K_a` and `_b` stay outside it.
    pub fn layout(
        &self,
        acc: Option<&Acc>,
    ) -> [(&'static str, &'static str, &'static str, String); 4] {
        let p = self.passed();
        let v = if self.looped { "v__, " } else { "" };
        let (a, b, c) = (self.item("a"), self.item("b"), self.item("c"));
        let word = self.item(if acc.is_some() { "ab" } else { "word" });
        let in_c = match acc {
            Some(acc) => {
                format!("Self::{}({p}{v}warp__ * 32 + lane__, i__)", self.item(acc.source()))
            }
            None => format!("f32_of_bits(Self::{word}({p}{v}warp__ * 32 + lane__, 6 + i__))"),
        };
        let (row, col) = if acc.is_some_and(|a| a.linked) {
            (
                format!("Self::{}({p}{v}warp__, r__)", self.item("row")),
                format!("Self::{}({p}{v}warp__, j__)", self.item("col")),
            )
        } else {
            (
                format!("Seq::new(16, |k__: int| Self::{a}({p}{v}warp__, r__, k__))"),
                format!("Seq::new(16, |k__: int| Self::{b}({p}{v}warp__, k__, j__))"),
            )
        };
        [
            (
                "d",
                "r__: int, j__: int",
                "f32",
                format!("mma_bf16_elem(r__, j__, {row}, {col}, Self::{c}({p}{v}warp__, r__, j__))"),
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
        let by = |place: usize| format!("v__ - {lo}, {place}int");
        // (in a loop and no accumulator: the words of one iteration)
        let (of_v, when) = if self.in_loop {
            ("v__: int, ", ", in the iteration in which the loop variable is `v__`")
        } else {
            ("", "")
        };
        match acc {
            None => out.push(Item {
                what: "word",
                last: format!("{of_v}tid__: nat, slot__: nat"),
                ty: "u32",
                decreases: None,
                body: self.word_body(words),
                doc: format!(
                    " Word `slot__` of what thread `tid__` supplies to the multiply-accumulate at line {line} of the kernel{when}: registers 0 to 3 of A, 4 and 5 of B, and in 6 to 9 the bits of its four elements of C. A buffer is a function of the cell."
                ),
                folded: false,
            }),
            Some(acc) => {
                let var = &acc.reg;
                out.push(Item {
                    what: "ab",
                    last: "v__: int, tid__: nat, slot__: nat".into(),
                    ty: "u32",
                    decreases: acc.linked.then(|| by(acc.place(Place::Ab))),
                    body: self.word_body(&words[..6]),
                    doc: format!(
                        " Word `slot__` of what thread `tid__` supplies as A and B to the multiply-accumulate at line {line} of the kernel, in the iteration in which the loop variable is `v__`: registers 0 to 3 of A, 4 and 5 of B. A buffer is a function of the cell.{}",
                        if acc.linked {
                            format!(
                                " The definition is folded: `{}` states the six words.",
                                self.item("ab_is")
                            )
                        } else {
                            String::new()
                        }
                    ),
                    folded: acc.linked,
                });
                let init: Vec<String> = acc.init.iter().map(|f| self.text(f)).collect();
                out.push(Item {
                    what: "init",
                    last: "tid__: nat, e__: nat".into(),
                    ty: "f32",
                    decreases: None,
                    body: by_element(&init),
                    doc: format!(
                        " Element `e__` of what the register `{var}` of thread `tid__` holds before the loop."
                    ),
                    folded: false,
                });
                let (body, then) = match &acc.next {
                    None => (
                        format!(
                            "if v__ <= {lo} {{ Self::{init}({p}tid__, e__) }} else {{ Self::{d}({p}v__ - 1, tid__ / 32, mma_row(tid__ % 32, e__), mma_col(tid__ % 32, e__)) }}",
                            init = self.item("init"),
                            d = self.item("d"),
                        ),
                        format!(
                            "the thread's fragment of what the multiply-accumulate at line {line} computed in the iteration before"
                        ),
                    ),
                    // (a register that the iteration assigns again: element by element)
                    Some(next) => {
                        (
                            format!(
                                "if v__ <= {lo} {{ Self::{}({p}tid__, e__) }} else {}",
                                self.item("init"),
                                by_element(&self.before(next, acc.binder)),
                            ),
                            format!(
                                "what the iteration before assigned to it last, from the thread's fragment of what the multiply-accumulate at line {line} computed there. The definition is folded: `{}` opens it by one step",
                                self.item("acc_is")
                            ),
                        )
                    }
                };
                out.push(Item {
                    what: "acc",
                    last: "v__: int, tid__: nat, e__: nat".into(),
                    ty: "f32",
                    decreases: Some(by(acc.rank.0)),
                    body,
                    doc: format!(
                        " Element `e__` of what the register `{var}` of thread `tid__` holds at the head of the iteration in which the loop variable is `v__` (and after the loop, with the value the variable has then): what it held before the loop, then {then}."
                    ),
                    folded: acc.next.is_some(),
                });
                if let Some(taken) = &acc.taken {
                    let taken: Vec<String> = taken.iter().map(|x| self.text(x)).collect();
                    out.push(Item {
                        what: "held",
                        last: "v__: int, tid__: nat, e__: nat".into(),
                        ty: "f32",
                        decreases: Some(by(acc.place(Place::Held))),
                        body: by_element(&taken),
                        doc: format!(
                            " Element `e__` of what the register `{var}` of thread `tid__` holds where the multiply-accumulate at line {line} takes it, in the iteration in which the loop variable is `v__`: what the iteration has made of `{}` before. The definition is folded: `{}` opens it.",
                            self.item("acc"),
                            self.item("held_is")
                        ),
                        folded: true,
                    });
                }
                out.push(Item {
                    what: "word",
                    last: "v__: int, tid__: nat, slot__: nat".into(),
                    ty: "u32",
                    decreases: None,
                    body: format!(
                        "if slot__ < 6 {{ Self::{ab}({p}v__, tid__, slot__) }} else {{ f32_to_bits(Self::{acc}({p}v__, tid__, (slot__ - 6) as nat)) }}",
                        ab = self.item("ab"),
                        acc = self.item(acc.source()),
                    ),
                    doc: " Word `slot__` of what thread `tid__` supplies to it in that iteration: in 6 to 9 the bits of the register.".into(),
                    folded: false,
                });
            }
        }
        let v = if self.looped { "v__: int, " } else { "" };
        for (what, last, ty, body) in self.layout(acc) {
            let doc = match what {
                "d" => {
                    " Element (r__, j__) of what that multiply-accumulate computes in warp `warp__`: the device's function of row r__ of A, column j__ of B and C[r__][j__], each taken from the lane and the register that hold it (PTX's layout of the fragments). The definition is folded: a proof that needs it opens it with `reveal`."
                }
                "a" => " Element (r__, k__) of its A: one half of a register of a lane.",
                "b" => " Element (k__, j__) of its B: one half of a register of a lane.",
                _ if self.looped && !self.in_loop => {
                    " Element (r__, j__) of its C: an element of the register of a lane."
                }
                _ => " Element (r__, j__) of its C: the float whose bits a lane supplies.",
            };
            let place = match what {
                "d" => Some(Place::D),
                "c" => Some(Place::C),
                _ => None,
            };
            out.push(Item {
                what,
                last: format!("{v}warp__: nat, {last}"),
                ty,
                decreases: acc.zip(place).map(|(a, place)| by(a.place(place))),
                body,
                doc: doc.into(),
                folded: what == "d",
            });
        }
        if let Some(acc) = acc.filter(|a| a.linked) {
            let [_, (_, _, _, in_a), (_, _, _, in_b), _] = self.layout(Some(acc));
            for (what, of, last, name, text) in [
                ("row", "a", "r__: int", "Row r__ of its A", in_a),
                ("col", "b", "j__: int", "Column j__ of its B", in_b),
            ] {
                out.push(Item {
                    what,
                    last: format!("v__: int, warp__: nat, {last}"),
                    ty: "Seq<u32>",
                    decreases: Some(by(acc.place(Place::Line))),
                    body: format!("Seq::new(16, |k__: int| {text})"),
                    doc: format!(
                        " {name}: the sixteen elements of `{}`. (The recursion goes through this function and not through that one: in the definition of a recursive function a call of another has the fuel of the solver with it, and a closure over such calls is not the closure that a proof writes. Folded: `{}` says that the two are the same.)",
                        self.item(of),
                        self.item(&format!("{what}_is"))
                    ),
                    folded: true,
                });
            }
        }
        // The fragment of a lane, under a name of its own: what the locals of a loop that
        // carries the register are made of.
        if let Some(acc) = acc.filter(|a| a.next.is_some()) {
            out.push(Item {
                what: "frag",
                last: "v__: int, tid__: nat, e__: nat".into(),
                ty: "f32",
                decreases: Some(by(acc.place(Place::Frag))),
                body: format!(
                    "Self::{}({p}v__, tid__ / 32, mma_row(tid__ % 32, e__), mma_col(tid__ % 32, e__))",
                    self.item("d")
                ),
                doc: format!(
                    " Element `e__` of the fragment of thread `tid__` of what the multiply-accumulate at line {line} computes in the iteration in which the loop variable is `v__`. Folded: `{}` says which element of the result it is, `{}` what the device computed it from.",
                    self.item("frag_d"),
                    self.item("frag_is")
                ),
                folded: true,
            });
        }
        out
    }

    /// Values of the iteration in which the loop variable `binder` is `v__ - 1`, as texts
    /// inside the functions: what a carried local holds at the head of iteration `v__`.
    fn before(&self, next: &[Sym], binder: usize) -> Vec<String> {
        let earlier = sym::sub(Sym::Var(binder), sym::int(1));
        next.iter().map(|x| self.text(&x.subst(binder, &earlier))).collect()
    }

    /// The functions of the float locals that a loop carries and of its shuffles
    /// (`Carried`), in the order in which they are written. All are folded.
    pub fn carried_items(&self, c: &Carried) -> Vec<Named> {
        let lo = self.text(&c.lo);
        let mut out = Vec::new();
        for (k, l) in c.locals.iter().enumerate() {
            let next = &self.before(std::slice::from_ref(&l.next), c.binder)[0];
            out.push(Named {
                name: at_name(&l.name),
                item: Item {
                    what: "at",
                    last: "v__: int, tid__: nat".into(),
                    ty: "f32",
                    decreases: Some(format!("v__ - {lo}, {k}int")),
                    body: format!(
                        "if v__ <= {lo} {{ {} }} else {{ {} }}",
                        self.text(&l.init),
                        next
                    ),
                    doc: format!(
                        " What the local `{}` of thread `tid__` holds at the head of the iteration in which the loop variable is `v__` (and after the loop, with the value the variable has then): what it held before the loop, then what the iteration before assigned to it last. A buffer is a function of the cell. The definition is folded: `m_at_is` opens it by one step.",
                        l.name
                    ),
                    folded: true,
                },
            });
        }
        for sh in &c.shuffles {
            let line = sh.span.start().line;
            out.push(Named {
                name: shfl_name(sh.id),
                item: Item {
                    what: "shfl",
                    last: "v__: int, tid__: nat".into(),
                    ty: "f32",
                    decreases: Some(format!("v__ - {lo}, {}int", sh.rank)),
                    body: self.text(&sh.operand),
                    doc: format!(
                        " What thread `tid__` supplies to the shuffle at line {line} of the kernel in the iteration in which the loop variable is `v__`. The shuffle gives a lane what the lane that its mask names supplies: this function at that lane. Folded: `shfl_is` opens it."
                    ),
                    folded: true,
                },
            });
        }
        out
    }

    /// The folded functions that a text names, as the statements that open them.
    fn reveals(&self, c: &Carried, texts: &[&str]) -> String {
        let mut names: Vec<String> = Vec::new();
        for id in &c.accs {
            for what in ["acc", "ab", "held", "frag", "d"] {
                names.push(format!("mma_{}_{}", id, what));
            }
        }
        names.extend(c.locals.iter().map(|l| at_name(&l.name)));
        names.extend(c.shuffles.iter().map(|s| shfl_name(s.id)));
        let mut out = String::new();
        for n in names {
            let call = format!("Self::{}(", n);
            if texts.iter().any(|t| t.contains(&call)) {
                out.push_str(&format!("reveal({}::{}); ", self.kernel, n));
            }
        }
        out
    }

    /// That the function call `call` is the value `x` of the iteration in which the loop
    /// variable is `v__`, for a lemma: with the last values of the locals under the names
    /// that they have at the next iteration (`Carried::named`), which they have from the
    /// first iteration on.
    fn stated_of(&self, call: &str, x: &Sym, c: &Carried, float: bool) -> String {
        let named = c.named(x);
        let text = if float { self.text(&named) } else { self.word_text(&named) };
        if named == *x {
            format!("{call} == {text}")
        } else {
            format!("v__ >= {} ==> {call} == {text}", self.text(&c.lo))
        }
    }

    /// A lemma about a thread in an iteration that opens the folded functions which its
    /// conclusions name.
    fn opening(&self, name: String, c: &Carried, ensures: Vec<String>, doc: String) -> Lemma {
        let named: Vec<&str> = ensures.iter().map(|t| t.as_str()).collect();
        Lemma {
            name,
            last: "v__: int, tid__: nat".into(),
            requires: Vec::new(),
            proof: format!("{{ {} }}", self.reveals(c, &named)),
            ensures,
            doc,
        }
    }

    /// The lemmas that open the functions of a register that a loop carries: `mma_K_acc_is`
    /// (what the register holds: before the loop, and from what the iteration before
    /// computed), `mma_K_ab_is` and `mma_K_held_is` (what the instruction takes, where that
    /// is made of what the loop carries), `mma_K_frag_d` (the fragment of a lane as an
    /// element of the result) and `mma_K_frag_is` (as the device's function of a row of A, a
    /// column of B and the element of the lane's own register). `words` are the words of the
    /// instruction.
    pub fn acc_lemmas(&self, words: &[Sym], acc: &Acc, c: &Carried) -> Vec<Lemma> {
        let Some(next) = &acc.next else { return Vec::new() };
        let p = self.passed();
        let lo = self.text(&acc.lo);
        let (f_acc, f_frag, f_d) = (self.item("acc"), self.item("frag"), self.item("d"));
        let texts = self.before(next, acc.binder);
        let first: Vec<String> = (0..next.len())
            .map(|e| {
                format!(
                    "Self::{f_acc}({p}v__, tid__, {e}) == Self::{}({p}tid__, {e})",
                    self.item("init")
                )
            })
            .collect();
        let later: Vec<String> = texts
            .iter()
            .enumerate()
            .map(|(e, t)| format!("Self::{f_acc}({p}v__, tid__, {e}) == {t}"))
            .collect();
        let ensures = vec![
            format!("v__ <= {lo} ==> {}", first.join(" && ")),
            format!("v__ > {lo} ==> {}", later.join(" && ")),
        ];
        let is = self.opening(
            self.item("acc_is"),
            c,
            ensures,
            format!(
                " What the register `{}` holds: before the loop, and at the head of an iteration from what the iteration before computed. (The functions of the locals are folded; this lemma and the ones beside it open them, each by one step.)",
                acc.reg
            ),
        );
        let mut out = vec![is];
        if acc.linked {
            let ensures = words[..6]
                .iter()
                .enumerate()
                .map(|(slot, w)| {
                    let call = format!("Self::{}({p}v__, tid__, {slot})", self.item("ab"));
                    self.stated_of(&call, w, c, false)
                })
                .collect();
            out.push(self.opening(
                self.item("ab_is"),
                c,
                ensures,
                " The six words that a thread supplies as A and B, from what the locals hold and the shuffles give in the iteration (a local that the iteration has assigned before the instruction: its function at the next iteration).".into(),
            ));
        }
        if let Some(taken) = &acc.taken {
            let f_held = format!("Self::{}(", self.item("held"));
            let ensures = taken
                .iter()
                .enumerate()
                .map(|(e, x)| self.stated_of(&format!("{f_held}{p}v__, tid__, {e})"), x, c, true))
                .collect();
            out.push(self.opening(
                self.item("held_is"),
                c,
                ensures,
                format!(
                    " What the register `{}` holds where the instruction takes it, from what it holds at the head of the iteration.",
                    acc.reg
                ),
            ));
        }
        let at = "mma_row(tid__ % 32, e__), mma_col(tid__ % 32, e__)";
        let frag_d = Lemma {
            name: self.item("frag_d"),
            last: "v__: int, tid__: nat, e__: nat".into(),
            requires: Vec::new(),
            ensures: vec![format!(
                "Self::{f_frag}({p}v__, tid__, e__) == Self::{f_d}({p}v__, tid__ / 32, {at})"
            )],
            proof: format!("{{ reveal({k}::{f_d}); reveal({k}::{f_frag}); }}", k = self.kernel),
            doc: " The fragment of a lane, as an element of what the instruction computes.".into(),
        };
        let f_c = self.item(acc.source());
        let (seq_a, seq_b) = (
            format!(
                "Seq::new(16, |k__: int| Self::{}({p}v__, tid__ / 32, mma_row(tid__ % 32, e__), k__))",
                self.item("a")
            ),
            format!(
                "Seq::new(16, |k__: int| Self::{}({p}v__, tid__ / 32, k__, mma_col(tid__ % 32, e__)))",
                self.item("b")
            ),
        );
        let lines = if acc.linked {
            let (row, col) = (self.item("row_is"), self.item("col_is"));
            out.extend(self.line_lemmas());
            format!(
                "{open} Self::{row}({p}v__, tid__ / 32, mma_row(tid__ % 32, e__)); Self::{col}({p}v__, tid__ / 32, mma_col(tid__ % 32, e__));",
                open = self.open_lines()
            )
        } else {
            String::new()
        };
        let frag_is = Lemma {
            name: self.item("frag_is"),
            last: "v__: int, tid__: nat, e__: nat".into(),
            requires: vec!["e__ < 4".into()],
            ensures: vec![format!(
                "Self::{f_frag}({p}v__, tid__, e__) == mma_bf16_elem({at}, {seq_a}, {seq_b}, Self::{f_c}({p}v__, tid__, e__))",
            )],
            proof: format!(
                "{{ reveal({k}::{f_d}); reveal({k}::{f_frag}); reveal({k}::{f_c}); assert(tid__ == (tid__ / 32) * 32 + tid__ % 32); {lines} }}",
                k = self.kernel
            ),
            doc: " The fragment of a lane: the device's function of a row of A, a column of B and the element of the lane's own register.".into(),
        };
        out.extend([frag_d, frag_is]);
        out
    }

    /// The statements that open those functions. A proof that has the definition of the result
    /// open needs them where the recursion goes from A or B back to the result (the register
    /// is fed to its own product): the definition then names them with the solver's fuel.
    fn open_lines(&self) -> String {
        ["row", "col"]
            .map(|what| format!("reveal({}::{});", self.kernel, self.item(what)))
            .join(" ")
    }

    /// The lemmas that a row of A and a column of B, which have functions of their own in the
    /// recursion (`Acc::linked`), are made of the elements that `mma_K_a` and `_b` name.
    fn line_lemmas(&self) -> [Lemma; 2] {
        let (p, ab) = (self.passed(), self.item("ab"));
        [("row", "a", "r__", "r__, k__"), ("col", "b", "j__", "k__, j__")].map(
            |(what, of, line, at)| {
                let call = format!("Self::{}({p}v__, warp__, {line})", self.item(what));
                let seq = format!(
                    "Seq::new(16, |k__: int| Self::{}({p}v__, warp__, {at}))",
                    self.item(of)
                );
                Lemma {
                    name: self.item(&format!("{what}_is")),
                    last: format!("v__: int, warp__: nat, {line}: int"),
                    requires: Vec::new(),
                    ensures: vec![format!("{call} == {seq}")],
                    proof: format!(
                        "{{ reveal({k}::{f}); reveal({k}::{ab}); assert({call} =~= {seq}); }}",
                        k = self.kernel,
                        f = self.item(what)
                    ),
                    doc: format!(" What `{}` is made of.", self.item(what)),
                }
            },
        )
    }

    /// The lemmas that open the functions of the float locals of a loop (`m_at_is`) and of
    /// what a thread supplies to its shuffles (`shfl_is`).
    pub fn carried_lemmas(&self, c: &Carried) -> Vec<Lemma> {
        let p = self.passed();
        let lo = self.text(&c.lo);
        let mut out = Vec::new();
        if !c.locals.is_empty() {
            let (mut first, mut later) = (Vec::new(), Vec::new());
            for l in &c.locals {
                let f = at_name(&l.name);
                let next = &self.before(std::slice::from_ref(&l.next), c.binder)[0];
                first.push(format!("Self::{f}({p}v__, tid__) == {}", self.text(&l.init)));
                later.push(format!("Self::{f}({p}v__, tid__) == {next}"));
            }
            let ensures = vec![
                format!("v__ <= {lo} ==> {}", first.join(" && ")),
                format!("v__ > {lo} ==> {}", later.join(" && ")),
            ];
            let names: Vec<String> = c.locals.iter().map(|l| format!("`{}`", l.name)).collect();
            let doc = format!(
                " What {} {}: before the loop, and at the head of an iteration from what the iteration before computed.",
                names.join(", "),
                if names.len() == 1 { "holds" } else { "hold" }
            );
            out.push(self.opening("m_at_is".into(), c, ensures, doc));
        }
        if !c.shuffles.is_empty() {
            let ensures: Vec<String> = c
                .shuffles
                .iter()
                .map(|sh| {
                    let call = format!("Self::{}({p}v__, tid__)", shfl_name(sh.id));
                    self.stated_of(&call, &sh.operand, c, true)
                })
                .collect();
            let doc = " What a thread supplies to the shuffles of an iteration.".into();
            out.push(self.opening("shfl_is".into(), c, ensures, doc));
        }
        out
    }

    /// The proof of `mma_K_kept(&self, l, warp, r, j)`: `prefix` is the arguments of the
    /// instruction's functions in the kernel (`Sig::prefix`, printed for the launch `l`; of
    /// an accumulator with the loop variable after them), `pos` its position in the
    /// schedule of the warp, `acc` the accumulator that it is.
    pub fn kept_proof(&self, prefix: &str, pos: &str, acc: Option<&Acc>) -> String {
        let (a, b) = (self.item("a"), self.item("b"));
        // (an accumulator: the lane supplied the bits of its register, and C is the register)
        let of_bits = match acc {
            Some(acc) => format!(
                "lemma_f32_of_its_bits(Self::{}({prefix}warp * 32 + ((r % 8) * 4 + j / 2) as nat, ((if r >= 8 {{ 2int }} else {{ 0 }}) + j % 2) as nat));",
                self.item(acc.source())
            ),
            None => String::new(),
        };
        // (a register that the loop carries: its function is folded, and C is read from it
        // inside the definition of the element; where A and B are in the recursion, a row and
        // a column have functions of their own there)
        let mut open = String::new();
        if let Some(acc) = acc.filter(|a| a.next.is_some()) {
            open.push_str(&format!("reveal({}::{}); ", self.kernel, self.item(acc.source())));
            if acc.linked {
                let (row, col) = (self.item("row_is"), self.item("col_is"));
                open.push_str(&self.open_lines());
                open.push_str(&format!(
                    " Self::{row}({prefix}warp, r); Self::{col}({prefix}warp, j); "
                ));
            }
        }
        let operand = |lane: &str, slot: &str| {
            format!(
                "assert(self.mma_inv(l, warp, {pos}, {lane}, {slot}, l.run.mma_operand(warp, {pos}, {lane}, {slot})));"
            )
        };
        let c_lane = "((r % 8) * 4 + j / 2) as nat";
        let c_slot = "(6 + (if r >= 8 { 2int } else { 0 }) + j % 2) as nat";
        format!(
            "{{ reveal({ty}::{d}); {open} assert forall|k__: int| 0 <= k__ < 16 implies mma_a(l.run, warp, {pos}, r, k__) == Self::{a}({prefix}warp, r, k__) by {{ let lane__ = ((r % 8) * 4 + (k__ % 8) / 2) as nat; let i__ = ((if k__ >= 8 {{ 4int }} else {{ 0 }}) + (if r >= 8 {{ 2int }} else {{ 0 }}) + k__ % 2) as nat; {in_a} }} \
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
        let acc = Acc::plain(
            "d".into(),
            2,
            Sym::Param("n".into()),
            sym::add(Sym::Param("n".into()), sym::int(4)),
            (0..4).map(|e| sym::of_bits(load("c", sym::int(e)))).collect(),
        );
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

    #[test]
    fn the_functions_of_an_instruction_of_a_loop_take_the_iteration_without_recursion() {
        let k = kernel();
        // (a word of the iteration, a word made of what instruction 3 computed in it, zeros)
        let earlier = Sig::in_loop(&k, 3, &[load("kt", Sym::Var(2))]);
        let made = sym::bits(earlier.result_at(1, Some(&Sym::Var(2))));
        let mut words: Vec<Sym> =
            vec![load("q", sym::add(sym::mul(Sym::Var(2), sym::int(8)), sym::int(1))), made];
        words.extend((2..10).map(|_| sym::int(0)));
        let sig = Sig::in_loop(&k, 5, &words);
        // what its words mention, the buffers of the earlier instruction among them
        assert_eq!(sig.passed(), "q, kt, ");
        let items = sig.items(&words, None, 7);
        let names: Vec<&str> = items.iter().map(|i| i.what).collect();
        assert_eq!(names, ["word", "d", "a", "b", "c"]);
        let item = |what: &str| items.iter().find(|i| i.what == what).unwrap();
        // every function is about one iteration, and none is defined by recursion
        assert_eq!(item("word").last, "v__: int, tid__: nat, slot__: nat");
        assert_eq!(item("d").last, "v__: int, warp__: nat, r__: int, j__: int");
        assert!(items.iter().all(|i| i.decreases.is_none()));
        assert!(
            item("word").body.contains("q(((8int * (v__ as int)) + 1int))"),
            "{}",
            item("word").body
        );
        // the result of the earlier instruction in the same iteration
        assert!(
            item("word").body.contains("Self::mma_3_d(kt, (v__ as int), "),
            "{}",
            item("word").body
        );
        // A, B and C are read from the ten words of the iteration
        assert!(
            item("a").body.contains("Self::mma_5_word(q, kt, v__, warp__ * 32 + lane__, reg__)")
        );
        assert!(
            item("c").body.contains(
                "f32_of_bits(Self::mma_5_word(q, kt, v__, warp__ * 32 + lane__, 6 + i__))"
            ),
            "{}",
            item("c").body
        );
        // (the lane supplied the bits of its C: there is no register to read it from)
        assert!(!sig.kept_proof("q, kt, v, ", "pos", None).contains("lemma_f32_of_its_bits"));
        // a template names the instruction whose result it is
        let Sym::F(_, inner) = earlier.result_at(1, Some(&Sym::Var(2))) else { panic!() };
        let Sym::Spec(template, _) = &inner[0] else { panic!() };
        assert_eq!(result_of(template), Some(3));
        assert_eq!(result_of("Self::mma_3_acc(q, v, tid, 0)"), None);
        assert_eq!(result_of("Self::m_at(q, v, tid)"), None);
    }
}

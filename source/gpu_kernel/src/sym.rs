//! Symbolic values: what the inference knows about an integer, a condition or a float of the
//! kernel.
//!
//! A value is an expression over the kernel's parameters, the launch (`blockDim.x` ...), the
//! thread (`threadIdx.x`) and the variables of the enclosing counted loops. Everything else
//! (a value read from memory, a variable assigned in a loop) is *unknown* and is represented
//! by the absence of a `Sym` (`Option<Sym>`), never by a node here.
//!
//! Integers are mathematical: Verus proves that executable arithmetic does not overflow, so
//! the executable expression and the same expression read over `int` have the same value.
//! The operations that do wrap (`wrapping_add` ...) are explicit nodes.
//!
//! Floats (RFC 0011) are not computed with: a float value is a literal, a parameter, the
//! bits of a cell read as a float, or an operation of the device applied to float values, by
//! its name in the model (`Sym::F`). Two float values are the same when they are the same
//! operations on the same values. A comparison of two floats is a condition with the name it
//! has in the model (`Sym::Flt`), and no law: it is not decided, and `flt(a, b)` says nothing
//! about `flt(b, a)`.

use std::collections::BTreeMap;
use std::fmt::Write;

/// The types the inference tracks. `Lit` is an integer literal without a suffix.
#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub enum Ty {
    U8,
    U16,
    U32,
    U64,
    Usize,
    Bool,
    Lit,
    F32,
}

impl Ty {
    pub fn from_name(name: &str) -> Option<Ty> {
        Some(match name {
            "u8" => Ty::U8,
            "u16" => Ty::U16,
            "u32" => Ty::U32,
            "u64" => Ty::U64,
            "usize" => Ty::Usize,
            "bool" => Ty::Bool,
            "f32" => Ty::F32,
            _ => return None,
        })
    }

    /// An integer type (or a literal of one).
    pub fn is_int(self) -> bool {
        !matches!(self, Ty::Bool | Ty::F32)
    }

    pub fn name(self) -> &'static str {
        match self {
            Ty::U8 => "u8",
            Ty::U16 => "u16",
            Ty::U32 => "u32",
            Ty::U64 => "u64",
            Ty::Usize => "usize",
            Ty::Bool => "bool",
            Ty::Lit => "u32",
            Ty::F32 => "f32",
        }
    }

    pub fn bits(self) -> u32 {
        match self {
            Ty::U8 => 8,
            Ty::U16 => 16,
            Ty::U32 | Ty::Lit | Ty::F32 => 32,
            Ty::U64 | Ty::Usize => 64,
            Ty::Bool => 1,
        }
    }

    /// The type of `a op b` in Rust: both sides have the same type, a literal adapts.
    pub fn unify(a: Ty, b: Ty) -> Option<Ty> {
        match (a, b) {
            (Ty::Lit, t) | (t, Ty::Lit) => Some(t),
            (a, b) if a == b => Some(a),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    pub fn text(self) -> &'static str {
        match self {
            CmpOp::Eq => "==",
            CmpOp::Ne => "!=",
            CmpOp::Lt => "<",
            CmpOp::Le => "<=",
            CmpOp::Gt => ">",
            CmpOp::Ge => ">=",
        }
    }

    pub fn json(self) -> &'static str {
        match self {
            CmpOp::Eq => "eq",
            CmpOp::Ne => "ne",
            CmpOp::Lt => "lt",
            CmpOp::Le => "le",
            CmpOp::Gt => "gt",
            CmpOp::Ge => "ge",
        }
    }

    pub fn eval(self, a: i128, b: i128) -> bool {
        match self {
            CmpOp::Eq => a == b,
            CmpOp::Ne => a != b,
            CmpOp::Lt => a < b,
            CmpOp::Le => a <= b,
            CmpOp::Gt => a > b,
            CmpOp::Ge => a >= b,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub enum WrapOp {
    Add,
    Sub,
    Mul,
}

impl WrapOp {
    pub fn method(self) -> &'static str {
        match self {
            WrapOp::Add => "wrapping_add",
            WrapOp::Sub => "wrapping_sub",
            WrapOp::Mul => "wrapping_mul",
        }
    }
}

/// The operations of the device on floats that the model names (RFC 0011).
#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub enum FOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Exp2,
    Log2,
    Sqrt,
}

impl FOp {
    pub const ALL: [FOp; 8] =
        [FOp::Add, FOp::Sub, FOp::Mul, FOp::Div, FOp::Max, FOp::Exp2, FOp::Log2, FOp::Sqrt];

    /// The model's specification function: the name of the result.
    pub fn spec(self) -> &'static str {
        match self {
            FOp::Add => "fadd",
            FOp::Sub => "fsub",
            FOp::Mul => "fmul",
            FOp::Div => "fdiv",
            FOp::Max => "fmax",
            FOp::Exp2 => "fexp2",
            FOp::Log2 => "flog2",
            FOp::Sqrt => "fsqrt",
        }
    }

    /// The model's executable function: the operation in a kernel body.
    pub fn exec(self) -> &'static str {
        match self {
            FOp::Add => "f_add",
            FOp::Sub => "f_sub",
            FOp::Mul => "f_mul",
            FOp::Div => "f_div",
            FOp::Max => "f_max",
            FOp::Exp2 => "f_exp2",
            FOp::Log2 => "f_log2",
            FOp::Sqrt => "f_sqrt",
        }
    }

    pub fn arity(self) -> usize {
        match self {
            FOp::Exp2 | FOp::Log2 | FOp::Sqrt => 1,
            _ => 2,
        }
    }

    pub fn from_exec(name: &str) -> Option<FOp> {
        FOp::ALL.into_iter().find(|op| op.exec() == name)
    }
}

/// The forms of a float value (`Sym::F`).
#[derive(Clone, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub enum F {
    /// A literal, as Verus reads it in a specification (`2.0f32`, `-1.0f32`). No argument.
    Lit(String),
    /// An `f32` parameter of the kernel. No argument.
    Param(String),
    /// The float with the bits of the one argument, an integer (the model's `f32_of_bits`):
    /// a cell of a float buffer as it is loaded, `uint_as_float(u)`.
    OfBits,
    /// The float that the BF16 pattern in the one argument, an integer below 2^16, stands for
    /// (the model's `f32_of_bf16`, `cvt.f32.bf16`): `bf16_to_f(h)`.
    OfBf16,
    /// An operation of the device on its arguments, which are floats.
    Op(FOp),
    /// VALUES ONLY. What a loop invariant says a float local holds: the one argument is a
    /// `Sym::Spec` whose template is a float.
    Kept,
}

#[derive(Clone, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub enum Sym {
    Int(i128),
    Bool(bool),
    /// An integer parameter of the kernel.
    Param(String),
    /// A `bool` parameter of the kernel.
    Flag(String),
    /// `threadIdx.x`
    Tid,
    /// `threadIdx.x / 32`: the warp of the thread in its block. Uniform in a warp.
    Warp,
    /// `blockDim.x`
    Bdim,
    /// `blockIdx.x`
    Bidx,
    /// `gridDim.x`
    Gdim,
    /// The variable of an enclosing counted loop (index into `Protocol::binders`).
    Var(usize),
    /// The value a thread loads from cell `index` of the global buffer `name`, a buffer the
    /// kernel never stores to. Every thread of the launch that loads the cell gets the same
    /// value (the model's `run.grid().stable(..)`), so two loads with equal indices are equal.
    Load(String, Box<Sym>),
    /// The value a thread loads from cell `index` of buffer `name` while its block is in
    /// block phase `bp` (the third field), a cell that no thread may store to during that
    /// phase. Every thread of the block that loads the cell in that phase gets the same value
    /// (the model's `run.block_stable(..)`). Two blocks have each their own.
    BlockLoad(String, Box<Sym>, Box<Sym>),
    /// The same for the warp of the thread, in block phase `bp` and warp phase `wp` (the
    /// third and fourth field): a cell that no thread may store to concurrently with that
    /// interval. Every lane of the warp that loads the cell there gets the same value (the
    /// model's `run.stable(..)`); the value depends on the warp, so it counts as a mention
    /// of `Warp`.
    WarpLoad(String, Box<Sym>, Box<Sym>, Box<Sym>),
    /// VALUES ONLY: it never occurs in a protocol (`crate::values`). The value of cell
    /// `index` of buffer `name` in the block's own view of memory at the entry of block
    /// phase `bp` (the third field): the model's `run.at(..)`. It is what a thread loads in
    /// that phase from a cell that it has not stored to since the phase began and that no
    /// other lane of its warp may store to in another warp phase.
    At(String, Box<Sym>, Box<Sym>),
    /// VALUES ONLY, on the host's side. The value of cell `index` of the global buffer
    /// `name` on the device before the launch (printed as `MEM0.mem(..)`).
    Mem(String, Box<Sym>),
    /// VALUES ONLY. What a loop invariant `local == e` says the local holds (RFC 0007,
    /// a value kept in a local): the author's expression `e` as a template, with the values
    /// of the kernel that it mentions as arguments. In the template the word `hole__K`
    /// stands for argument `K`; `stable__BUF(i)` for cell `i` of the buffer argument `BUF`,
    /// which the kernel never stores to, as every thread of the launch loads it;
    /// `mem__BUF(i)` for the same cell on the device before the launch (the host's side);
    /// `at__BUF(i, cp, bp)` for a cell in the block's view of memory at the entry of a
    /// phase. The value is the template's, as an integer.
    Spec(String, Vec<Sym>),
    /// A float value (RFC 0011), of the form and with the arguments that `F` says. It
    /// is printed as an `f32`, not as an `int`. A protocol has one only under a comparison
    /// (`Flt`) or as bits (`Bits`).
    F(F, Vec<Sym>),
    /// The bits of a float value, an integer (the model's `f32_to_bits`): what a store to a
    /// float buffer stores, `float_as_uint(x)`.
    Bits(Box<Sym>),
    /// The BF16 pattern of a float value, an integer below 2^16 (the model's `bf16_of_f32`,
    /// `cvt.rn.bf16.f32`): `f_to_bf16(x)`.
    Bf16(Box<Sym>),
    /// Two 16-bit elements in one word, the first in the lower half (the model's `pack16`):
    /// `lo | (hi << 16)` for a `lo` below 2^16.
    Pack16(Box<Sym>, Box<Sym>),
    /// The device's comparison `a < b` of two float values, a condition (the model's `flt`,
    /// `setp.lt.f32`).
    Flt(Box<Sym>, Box<Sym>),
    Add(Box<Sym>, Box<Sym>),
    Sub(Box<Sym>, Box<Sym>),
    Mul(Box<Sym>, Box<Sym>),
    /// Division of non-negative integers.
    Div(Box<Sym>, Box<Sym>),
    /// Remainder of non-negative integers.
    Mod(Box<Sym>, Box<Sym>),
    Wrap(WrapOp, Ty, Box<Sym>, Box<Sym>),
    Ite(Box<Sym>, Box<Sym>, Box<Sym>),
    Cmp(CmpOp, Box<Sym>, Box<Sym>),
    And(Box<Sym>, Box<Sym>),
    Or(Box<Sym>, Box<Sym>),
    Not(Box<Sym>),
}

pub fn int(k: i128) -> Sym {
    Sym::Int(k)
}

pub fn add(a: Sym, b: Sym) -> Sym {
    simp(Sym::Add(Box::new(a), Box::new(b)))
}

pub fn sub(a: Sym, b: Sym) -> Sym {
    simp(Sym::Sub(Box::new(a), Box::new(b)))
}

pub fn mul(a: Sym, b: Sym) -> Sym {
    simp(Sym::Mul(Box::new(a), Box::new(b)))
}

pub fn ite(c: Sym, a: Sym, b: Sym) -> Sym {
    simp(Sym::Ite(Box::new(c), Box::new(a), Box::new(b)))
}

pub fn cmp(op: CmpOp, a: Sym, b: Sym) -> Sym {
    simp(Sym::Cmp(op, Box::new(a), Box::new(b)))
}

pub fn not(a: Sym) -> Sym {
    simp(Sym::Not(Box::new(a)))
}

/// The float with the bits `u`.
pub fn of_bits(u: Sym) -> Sym {
    simp(Sym::F(F::OfBits, vec![u]))
}

/// The bits of the float `f`.
pub fn bits(f: Sym) -> Sym {
    simp(Sym::Bits(Box::new(f)))
}

/// The BF16 pattern of the float `f`.
pub fn bf16(f: Sym) -> Sym {
    simp(Sym::Bf16(Box::new(f)))
}

/// The float that the BF16 pattern `h` stands for.
pub fn of_bf16(h: Sym) -> Sym {
    simp(Sym::F(F::OfBf16, vec![h]))
}

/// The word with the 16-bit elements `lo` and `hi`.
pub fn pack16(lo: Sym, hi: Sym) -> Sym {
    simp(Sym::Pack16(Box::new(lo), Box::new(hi)))
}

/// Is the integer known to be a `u32` by its form (a cell, the bits of a float, a word that
/// the model names, and what a remainder or a quotient leaves of one)?
pub fn fits_u32(s: &Sym) -> bool {
    match s {
        Sym::Int(k) => (0..=u32::MAX as i128).contains(k),
        Sym::Load(..) | Sym::BlockLoad(..) | Sym::WarpLoad(..) | Sym::At(..) | Sym::Mem(..) => true,
        Sym::Bits(_) | Sym::Bf16(_) | Sym::Pack16(..) => true,
        Sym::Mod(a, m) => m.as_int().is_some_and(|m| 0 < m && m <= 1 << 32) && fits_u32_or_more(a),
        Sym::Div(a, d) => d.as_int().is_some_and(|d| d > 0) && fits_u32(a),
        Sym::Ite(_, a, b) => fits_u32(a) && fits_u32(b),
        _ => false,
    }
}

/// (the operand of a remainder: any integer that is not negative by its form)
fn fits_u32_or_more(s: &Sym) -> bool {
    nonneg(s, &|_| None)
}

/// Is the integer known to be below 2^16 by its form: one 16-bit element?
pub fn is16(s: &Sym) -> bool {
    match s {
        Sym::Int(k) => (0..=0xffff).contains(k),
        Sym::Bf16(_) => true,
        Sym::Mod(a, m) => m.as_int().is_some_and(|m| 0 < m && m <= 1 << 16) && fits_u32_or_more(a),
        Sym::Div(a, d) => d.as_int().is_some_and(|d| d >= 1 << 16) && fits_u32(a),
        Sym::Ite(_, a, b) => is16(a) && is16(b),
        _ => false,
    }
}

/// If `h` is one half of a word that is known to be a `u32`, the word and which half (0 the
/// lower): the model's `half(w, e)`, which the inference has as a remainder or a quotient.
pub fn half_of(h: &Sym) -> Option<(&Sym, u8)> {
    match h {
        Sym::Mod(w, m) if m.as_int() == Some(1 << 16) && fits_u32(w) => Some((w, 0)),
        Sym::Div(w, d) if d.as_int() == Some(1 << 16) && fits_u32(w) => Some((w, 1)),
        _ => None,
    }
}

/// The device's `a < b` on two floats.
pub fn flt(a: Sym, b: Sym) -> Sym {
    simp(Sym::Flt(Box::new(a), Box::new(b)))
}

impl Sym {
    pub fn is_bool(&self) -> bool {
        match self {
            Sym::Bool(_)
            | Sym::Flag(_)
            | Sym::Cmp(..)
            | Sym::Flt(..)
            | Sym::And(..)
            | Sym::Or(..)
            | Sym::Not(..) => true,
            Sym::Ite(_, a, _) => a.is_bool(),
            _ => false,
        }
    }

    pub fn as_int(&self) -> Option<i128> {
        match self {
            Sym::Int(k) => Some(*k),
            _ => None,
        }
    }

    /// Is the value a float (printed as an `f32`)?
    pub fn is_float(&self) -> bool {
        match self {
            Sym::F(..) => true,
            Sym::Ite(_, a, _) => a.is_float(),
            _ => false,
        }
    }

    /// Visit every node.
    pub fn walk(&self, f: &mut dyn FnMut(&Sym)) {
        f(self);
        match self {
            Sym::Add(a, b)
            | Sym::Sub(a, b)
            | Sym::Mul(a, b)
            | Sym::Div(a, b)
            | Sym::Mod(a, b)
            | Sym::Wrap(_, _, a, b)
            | Sym::Cmp(_, a, b)
            | Sym::Flt(a, b)
            | Sym::Pack16(a, b)
            | Sym::And(a, b)
            | Sym::Or(a, b) => {
                a.walk(f);
                b.walk(f);
            }
            Sym::Ite(c, a, b) => {
                c.walk(f);
                a.walk(f);
                b.walk(f);
            }
            Sym::Not(a) | Sym::Load(_, a) | Sym::Mem(_, a) | Sym::Bits(a) | Sym::Bf16(a) => {
                a.walk(f)
            }
            Sym::BlockLoad(_, a, bp) | Sym::At(_, a, bp) => {
                a.walk(f);
                bp.walk(f);
            }
            Sym::WarpLoad(_, a, bp, wp) => {
                // the value is the one of the thread's warp
                f(&Sym::Warp);
                a.walk(f);
                bp.walk(f);
                wp.walk(f);
            }
            Sym::Spec(_, args) | Sym::F(_, args) => {
                for a in args {
                    a.walk(f);
                }
            }
            _ => {}
        }
    }

    /// Is this a value loaded from memory, of whatever scope?
    pub fn is_load(&self) -> bool {
        matches!(self, Sym::Load(..) | Sym::BlockLoad(..) | Sym::WarpLoad(..))
    }

    pub fn mentions(&self, pred: &dyn Fn(&Sym) -> bool) -> bool {
        let mut found = false;
        self.walk(&mut |s| {
            if pred(s) {
                found = true;
            }
        });
        found
    }

    /// The loop variables the value mentions.
    pub fn vars(&self) -> Vec<usize> {
        let mut out = Vec::new();
        self.walk(&mut |s| {
            if let Sym::Var(v) = s {
                if !out.contains(v) {
                    out.push(*v);
                }
            }
        });
        out
    }

    /// Replace loop variable `v` by `by`.
    pub fn subst(&self, v: usize, by: &Sym) -> Sym {
        let r = |s: &Sym| Box::new(s.subst(v, by));
        let out = match self {
            Sym::Var(w) if *w == v => by.clone(),
            Sym::Add(a, b) => Sym::Add(r(a), r(b)),
            Sym::Sub(a, b) => Sym::Sub(r(a), r(b)),
            Sym::Mul(a, b) => Sym::Mul(r(a), r(b)),
            Sym::Div(a, b) => Sym::Div(r(a), r(b)),
            Sym::Mod(a, b) => Sym::Mod(r(a), r(b)),
            Sym::Wrap(op, ty, a, b) => Sym::Wrap(*op, *ty, r(a), r(b)),
            Sym::Cmp(op, a, b) => Sym::Cmp(*op, r(a), r(b)),
            Sym::Flt(a, b) => Sym::Flt(r(a), r(b)),
            Sym::And(a, b) => Sym::And(r(a), r(b)),
            Sym::Or(a, b) => Sym::Or(r(a), r(b)),
            Sym::Not(a) => Sym::Not(r(a)),
            Sym::Load(buf, a) => Sym::Load(buf.clone(), r(a)),
            Sym::BlockLoad(buf, a, bp) => Sym::BlockLoad(buf.clone(), r(a), r(bp)),
            Sym::WarpLoad(buf, a, bp, wp) => Sym::WarpLoad(buf.clone(), r(a), r(bp), r(wp)),
            Sym::At(buf, a, bp) => Sym::At(buf.clone(), r(a), r(bp)),
            Sym::Mem(buf, a) => Sym::Mem(buf.clone(), r(a)),
            Sym::Spec(t, args) => {
                Sym::Spec(t.clone(), args.iter().map(|a| a.subst(v, by)).collect())
            }
            Sym::F(k, args) => Sym::F(k.clone(), args.iter().map(|a| a.subst(v, by)).collect()),
            Sym::Bits(a) => Sym::Bits(r(a)),
            Sym::Bf16(a) => Sym::Bf16(r(a)),
            Sym::Pack16(a, b) => Sym::Pack16(r(a), r(b)),
            Sym::Ite(c, a, b) => Sym::Ite(r(c), r(a), r(b)),
            other => other.clone(),
        };
        simp(out)
    }

    /// The value with nodes replaced: `f` gives the replacement of a node, or `None` to go
    /// on into its children.
    pub fn replace(&self, f: &dyn Fn(&Sym) -> Option<Sym>) -> Sym {
        if let Some(s) = f(self) {
            return s;
        }
        let r = |s: &Sym| Box::new(s.replace(f));
        let out = match self {
            Sym::Add(a, b) => Sym::Add(r(a), r(b)),
            Sym::Sub(a, b) => Sym::Sub(r(a), r(b)),
            Sym::Mul(a, b) => Sym::Mul(r(a), r(b)),
            Sym::Div(a, b) => Sym::Div(r(a), r(b)),
            Sym::Mod(a, b) => Sym::Mod(r(a), r(b)),
            Sym::Wrap(op, ty, a, b) => Sym::Wrap(*op, *ty, r(a), r(b)),
            Sym::Cmp(op, a, b) => Sym::Cmp(*op, r(a), r(b)),
            Sym::Flt(a, b) => Sym::Flt(r(a), r(b)),
            Sym::And(a, b) => Sym::And(r(a), r(b)),
            Sym::Or(a, b) => Sym::Or(r(a), r(b)),
            Sym::Not(a) => Sym::Not(r(a)),
            Sym::Load(buf, a) => Sym::Load(buf.clone(), r(a)),
            Sym::BlockLoad(buf, a, bp) => Sym::BlockLoad(buf.clone(), r(a), r(bp)),
            Sym::WarpLoad(buf, a, bp, wp) => Sym::WarpLoad(buf.clone(), r(a), r(bp), r(wp)),
            Sym::At(buf, a, bp) => Sym::At(buf.clone(), r(a), r(bp)),
            Sym::Mem(buf, a) => Sym::Mem(buf.clone(), r(a)),
            Sym::Spec(t, args) => Sym::Spec(t.clone(), args.iter().map(|a| a.replace(f)).collect()),
            Sym::F(k, args) => Sym::F(k.clone(), args.iter().map(|a| a.replace(f)).collect()),
            Sym::Bits(a) => Sym::Bits(r(a)),
            Sym::Bf16(a) => Sym::Bf16(r(a)),
            Sym::Pack16(a, b) => Sym::Pack16(r(a), r(b)),
            Sym::Ite(c, a, b) => Sym::Ite(r(c), r(a), r(b)),
            other => other.clone(),
        };
        simp(out)
    }
}

// ---------------------------------------------------------------------------------------
// Simplification
// ---------------------------------------------------------------------------------------

/// A linear form: a constant plus integer multiples of atoms. An atom is any integer
/// expression that is not a sum, a difference or a product with a constant.
struct Lin {
    konst: i128,
    terms: BTreeMap<Sym, i128>,
}

impl Lin {
    fn konst(k: i128) -> Lin {
        Lin { konst: k, terms: BTreeMap::new() }
    }

    fn atom(s: Sym) -> Lin {
        let mut terms = BTreeMap::new();
        terms.insert(s, 1);
        Lin { konst: 0, terms }
    }

    fn scale(mut self, k: i128) -> Lin {
        self.konst *= k;
        for c in self.terms.values_mut() {
            *c *= k;
        }
        self.terms.retain(|_, c| *c != 0);
        self
    }

    fn plus(mut self, other: Lin) -> Lin {
        self.konst += other.konst;
        for (s, c) in other.terms {
            *self.terms.entry(s).or_insert(0) += c;
        }
        self.terms.retain(|_, c| *c != 0);
        self
    }

    fn as_konst(&self) -> Option<i128> {
        if self.terms.is_empty() { Some(self.konst) } else { None }
    }

    fn into_sym(self) -> Sym {
        // positive terms first, so that the printed form reads `a - b` and not `-b + a`
        let mut pos: Vec<(Sym, i128)> = Vec::new();
        let mut neg: Vec<(Sym, i128)> = Vec::new();
        for (s, c) in self.terms {
            if c > 0 {
                pos.push((s, c));
            } else {
                neg.push((s, -c));
            }
        }
        let term = |s: Sym, c: i128| {
            if c == 1 { s } else { Sym::Mul(Box::new(Sym::Int(c)), Box::new(s)) }
        };
        let mut acc: Option<Sym> = None;
        for (s, c) in pos {
            let t = term(s, c);
            acc = Some(match acc {
                None => t,
                Some(a) => Sym::Add(Box::new(a), Box::new(t)),
            });
        }
        if self.konst > 0 || (self.konst == 0 && acc.is_none() && neg.is_empty()) {
            let k = Sym::Int(self.konst);
            acc = Some(match acc {
                None => k,
                Some(a) => Sym::Add(Box::new(a), Box::new(k)),
            });
        }
        for (s, c) in neg {
            let t = term(s, c);
            acc = Some(match acc {
                None => Sym::Sub(Box::new(Sym::Int(0)), Box::new(t)),
                Some(a) => Sym::Sub(Box::new(a), Box::new(t)),
            });
        }
        if self.konst < 0 {
            let k = Sym::Int(-self.konst);
            acc = Some(match acc {
                None => Sym::Int(self.konst),
                Some(a) => Sym::Sub(Box::new(a), Box::new(k)),
            });
        }
        acc.unwrap_or(Sym::Int(0))
    }
}

fn lin(s: &Sym) -> Lin {
    match s {
        Sym::Int(k) => Lin::konst(*k),
        Sym::Add(a, b) => lin(a).plus(lin(b)),
        Sym::Sub(a, b) => lin(a).plus(lin(b).scale(-1)),
        Sym::Mul(a, b) => {
            let (la, lb) = (lin(a), lin(b));
            if let Some(k) = la.as_konst() {
                lb.scale(k)
            } else if let Some(k) = lb.as_konst() {
                la.scale(k)
            } else {
                // a product of two non-constants is an atom; keep its factors in a fixed order
                let (x, y) = (la.into_sym(), lb.into_sym());
                let (x, y) = if x <= y { (x, y) } else { (y, x) };
                Lin::atom(Sym::Mul(Box::new(x), Box::new(y)))
            }
        }
        other => Lin::atom(other.clone()),
    }
}

/// Is the value certainly not negative? (All tracked integer types are unsigned, so a
/// parameter or a wrapped value is; a difference in general is not.)
pub fn nonneg(s: &Sym, lower_of: &dyn Fn(usize) -> Option<Sym>) -> bool {
    match s {
        Sym::Int(k) => *k >= 0,
        Sym::Param(_) | Sym::Tid | Sym::Warp | Sym::Bdim | Sym::Bidx | Sym::Gdim => true,
        // a cell holds a `u32`
        Sym::Load(..) | Sym::BlockLoad(..) | Sym::WarpLoad(..) | Sym::At(..) | Sym::Mem(..) => true,
        Sym::Var(v) => match lower_of(*v) {
            Some(lo) => nonneg(&lo, lower_of),
            None => false,
        },
        Sym::Add(a, b) | Sym::Mul(a, b) | Sym::Div(a, b) => {
            nonneg(a, lower_of) && nonneg(b, lower_of)
        }
        Sym::Mod(a, _) => nonneg(a, lower_of),
        Sym::Wrap(..) => true,
        // the bits of a float are a `u32`, and so are a BF16 pattern and a packed word
        Sym::Bits(_) | Sym::Bf16(_) | Sym::Pack16(..) => true,
        Sym::Ite(_, a, b) => nonneg(a, lower_of) && nonneg(b, lower_of),
        _ => false,
    }
}

/// Normal form: linear arithmetic collected, constants folded, trivial conditions decided.
pub fn simp(s: Sym) -> Sym {
    match s {
        Sym::Add(..) | Sym::Sub(..) | Sym::Mul(..) => {
            let s = map_children(s);
            lin(&s).into_sym()
        }
        Sym::Div(a, b) => {
            let (a, b) = (simp(*a), simp(*b));
            match (a.as_int(), b.as_int()) {
                (Some(x), Some(y)) if y > 0 && x >= 0 => Sym::Int(x / y),
                (_, Some(1)) => a,
                _ => Sym::Div(Box::new(a), Box::new(b)),
            }
        }
        Sym::Mod(a, b) => {
            let (a, b) = (simp(*a), simp(*b));
            match (a.as_int(), b.as_int()) {
                (Some(x), Some(y)) if y > 0 && x >= 0 => Sym::Int(x % y),
                (_, Some(1)) => Sym::Int(0),
                _ => Sym::Mod(Box::new(a), Box::new(b)),
            }
        }
        Sym::Wrap(op, ty, a, b) => {
            let (a, b) = (simp(*a), simp(*b));
            Sym::Wrap(op, ty, Box::new(a), Box::new(b))
        }
        Sym::Load(buf, a) => Sym::Load(buf, Box::new(simp(*a))),
        Sym::Mem(buf, a) => Sym::Mem(buf, Box::new(simp(*a))),
        Sym::Spec(t, args) => Sym::Spec(t, args.into_iter().map(simp).collect()),
        // The two conversions are inverse to each other (the model's two lemmas; in a body,
        // the contracts of `uint_as_float` and `float_as_uint`).
        Sym::F(kind, args) => {
            let mut args: Vec<Sym> = args.into_iter().map(simp).collect();
            if kind == F::OfBits && matches!(args.as_slice(), [Sym::Bits(_)]) {
                if let Some(Sym::Bits(f)) = args.pop() {
                    return *f;
                }
            }
            Sym::F(kind, args)
        }
        Sym::Bits(a) => match simp(*a) {
            Sym::F(F::OfBits, mut args) if args.len() == 1 => args.remove(0),
            a => Sym::Bits(Box::new(a)),
        },
        // (the model has no law between the two conversions to and from BF16, and the
        // halves of a packed word are the host's to take: nothing is simplified here)
        Sym::Bf16(a) => Sym::Bf16(Box::new(simp(*a))),
        Sym::Pack16(a, b) => Sym::Pack16(Box::new(simp(*a)), Box::new(simp(*b))),
        // (a comparison of floats is not decided, not even of two literals: the model does
        // not say what it is)
        Sym::Flt(a, b) => Sym::Flt(Box::new(simp(*a)), Box::new(simp(*b))),
        Sym::At(buf, a, bp) => Sym::At(buf, Box::new(simp(*a)), Box::new(simp(*bp))),
        Sym::BlockLoad(buf, a, bp) => Sym::BlockLoad(buf, Box::new(simp(*a)), Box::new(simp(*bp))),
        Sym::WarpLoad(buf, a, bp, wp) => {
            Sym::WarpLoad(buf, Box::new(simp(*a)), Box::new(simp(*bp)), Box::new(simp(*wp)))
        }
        Sym::Cmp(op, a, b) => {
            let (a, b) = (simp(*a), simp(*b));
            // decide `a op b` when `a - b` is a constant
            let d = lin(&Sym::Sub(Box::new(a.clone()), Box::new(b.clone())));
            if let Some(k) = d.as_konst() {
                return Sym::Bool(op.eval(k, 0));
            }
            Sym::Cmp(op, Box::new(a), Box::new(b))
        }
        Sym::And(a, b) => match (simp(*a), simp(*b)) {
            (Sym::Bool(true), x) | (x, Sym::Bool(true)) => x,
            (Sym::Bool(false), _) | (_, Sym::Bool(false)) => Sym::Bool(false),
            (x, y) => Sym::And(Box::new(x), Box::new(y)),
        },
        Sym::Or(a, b) => match (simp(*a), simp(*b)) {
            (Sym::Bool(false), x) | (x, Sym::Bool(false)) => x,
            (Sym::Bool(true), _) | (_, Sym::Bool(true)) => Sym::Bool(true),
            (x, y) => Sym::Or(Box::new(x), Box::new(y)),
        },
        Sym::Not(a) => match simp(*a) {
            Sym::Bool(b) => Sym::Bool(!b),
            Sym::Not(x) => *x,
            Sym::Cmp(op, x, y) => {
                let flipped = match op {
                    CmpOp::Eq => CmpOp::Ne,
                    CmpOp::Ne => CmpOp::Eq,
                    CmpOp::Lt => CmpOp::Ge,
                    CmpOp::Le => CmpOp::Gt,
                    CmpOp::Gt => CmpOp::Le,
                    CmpOp::Ge => CmpOp::Lt,
                };
                Sym::Cmp(flipped, x, y)
            }
            x => Sym::Not(Box::new(x)),
        },
        Sym::Ite(c, a, b) => {
            let (c, a, b) = (simp(*c), simp(*a), simp(*b));
            match c {
                Sym::Bool(true) => a,
                Sym::Bool(false) => b,
                _ if a == b => a,
                _ => Sym::Ite(Box::new(c), Box::new(a), Box::new(b)),
            }
        }
        other => other,
    }
}

fn map_children(s: Sym) -> Sym {
    match s {
        Sym::Add(a, b) => Sym::Add(Box::new(simp(*a)), Box::new(simp(*b))),
        Sym::Sub(a, b) => Sym::Sub(Box::new(simp(*a)), Box::new(simp(*b))),
        Sym::Mul(a, b) => Sym::Mul(Box::new(simp(*a)), Box::new(simp(*b))),
        other => other,
    }
}

/// Does the value multiply two unknowns, or divide by one? Verus's default solver mode does
/// not reason about such terms; the race proofs then ask for non-linear arithmetic.
pub fn nonlinear(s: &Sym) -> bool {
    s.mentions(&|x| match x {
        Sym::Mul(a, b) => a.as_int().is_none() && b.as_int().is_none(),
        Sym::Div(_, b) | Sym::Mod(_, b) => b.as_int().is_none(),
        _ => false,
    })
}

/// The value as a polynomial: a constant plus integer multiples of products of *factors*.
/// A factor is any value that is not itself a sum or a product (a sum inside a product stays
/// one factor). `None` if the value is not an integer.
pub fn polynomial(s: &Sym) -> Option<(i128, Vec<(i128, Vec<Sym>)>)> {
    if s.is_bool() {
        return None;
    }
    fn factors(s: &Sym, coeff: &mut i128, out: &mut Vec<Sym>) {
        match s {
            Sym::Int(k) => *coeff *= *k,
            Sym::Mul(a, b) => {
                factors(a, coeff, out);
                factors(b, coeff, out);
            }
            other => out.push(other.clone()),
        }
    }
    let l = lin(s);
    let mut terms = Vec::new();
    for (atom, c) in l.terms {
        let mut coeff = c;
        let mut fs = Vec::new();
        factors(&atom, &mut coeff, &mut fs);
        fs.sort();
        terms.push((coeff, fs));
    }
    Some((l.konst, terms))
}

/// `a - b` if it is a constant.
pub fn const_diff(a: &Sym, b: &Sym) -> Option<i128> {
    lin(&Sym::Sub(Box::new(a.clone()), Box::new(b.clone()))).as_konst()
}

/// A comparison as linear forms that are not negative: `a < b` is `b - a - 1`.
fn not_negative(c: &Sym) -> Vec<Lin> {
    let Sym::Cmp(op, a, b) = c else { return Vec::new() };
    let diff = |x: &Sym, y: &Sym, k: i128| lin(x).plus(lin(y).scale(-1)).plus(Lin::konst(-k));
    match op {
        CmpOp::Lt => vec![diff(b, a, 1)],
        CmpOp::Le => vec![diff(b, a, 0)],
        CmpOp::Gt => vec![diff(a, b, 1)],
        CmpOp::Ge => vec![diff(a, b, 0)],
        CmpOp::Eq => vec![diff(b, a, 0), diff(a, b, 0)],
        CmpOp::Ne => Vec::new(),
    }
}

/// Does one of the comparisons `facts` decide the comparison `goal`? Only where the two
/// differ by a constant: `1 <= n` decides `0 < n`. `None`: none does.
pub fn decided_by(goal: &Sym, facts: &[Sym]) -> Option<bool> {
    let known: Vec<Lin> = facts.iter().flat_map(not_negative).collect();
    let holds = |c: &Sym| {
        let wanted = not_negative(c);
        !wanted.is_empty()
            && wanted.into_iter().all(|w| {
                known.iter().any(|k| {
                    let k = Lin { konst: k.konst, terms: k.terms.clone() };
                    matches!(w_minus(&w, k).as_konst(), Some(d) if d >= 0)
                })
            })
    };
    fn w_minus(w: &Lin, k: Lin) -> Lin {
        Lin { konst: w.konst, terms: w.terms.clone() }.plus(k.scale(-1))
    }
    if !matches!(goal, Sym::Cmp(..)) {
        return None;
    }
    if holds(goal) {
        return Some(true);
    }
    if holds(&simp(Sym::Not(Box::new(goal.clone())))) {
        return Some(false);
    }
    None
}

/// `s / c`, if every part of `s` is written as a multiple of `c`.
pub fn exact_div(s: &Sym, c: i128) -> Option<Sym> {
    let mut l = lin(s);
    if c == 0 || l.konst % c != 0 || l.terms.values().any(|k| k % c != 0) {
        return None;
    }
    l.konst /= c;
    for k in l.terms.values_mut() {
        *k /= c;
    }
    Some(l.into_sym())
}

/// The thread whose `index` is `target`, if `index` is `threadIdx.x + rest` with a `rest`
/// that is the same for every thread of the block: `target - rest`. Also if `index` is
/// `m * threadIdx.x + rest` for a constant `m` and every part of `target - rest` is written
/// as a multiple of `m`: the quotient. (Where the quotient is not exact as written, no
/// thread is named, also if one exists.)
pub fn thread_of(index: &Sym, target: &Sym) -> Option<Sym> {
    let mut l = lin(index);
    let m = l.terms.remove(&Sym::Tid).filter(|m| *m != 0)?;
    let rest = l.into_sym();
    if rest.mentions(&|x| matches!(x, Sym::Tid | Sym::Warp | Sym::WarpLoad(..))) {
        return None;
    }
    if m == 1 {
        return Some(sub(target.clone(), rest));
    }
    let mut d = lin(&sub(target.clone(), rest));
    if d.konst % m != 0 || d.terms.values().any(|c| c % m != 0) {
        return None;
    }
    d.konst /= m;
    for c in d.terms.values_mut() {
        *c /= m;
    }
    Some(d.into_sym())
}

/// The thread and the iterations whose `index` is `target`, if `index` is
/// `m * threadIdx.x + a1 * v1 + .. + rest` for the loop variables `vars`, constants
/// `m > a1 > .. > 0` (in some order of the variables) and a `rest` that is the same for every
/// thread and iteration. Of `target - rest`, every part that is not a constant has to be
/// written as a multiple of `m`: it is the thread's. The constant is split by its
/// remainders, from `m` down, so every iteration is a constant. (Where a part is not such a
/// multiple, nothing is named, also if a thread and iterations exist. Whether an iteration
/// is one of its loop's is for the caller to ask.)
pub fn thread_and_iterations_of(
    index: &Sym,
    vars: &[usize],
    target: &Sym,
) -> Option<(Sym, Vec<i128>)> {
    let (thread, iterations, cell) = thread_iterations_and_cell_of(index, vars, 1, target)?;
    (cell == Sym::Int(0)).then_some((thread, iterations))
}

/// The same for a store to `cells` cells in a row of which `index` is the first (the four
/// cells of a copy of 16 bytes): the thread, the iterations, and which of the cells is
/// `target`. The smallest of the constants is then at least `cells`. Of `target - rest`, one
/// part that is not a multiple of `m` may be written as `e % n` for a constant `n`: with what
/// is left of the constant it is the cell, if that stays below `cells` whatever `e` is. (So
/// the cell may depend on the thread that asks, as the word of a lane of a warp does on the
/// lane. That the thread and the iterations named store to the cell is for the caller to
/// show.)
pub fn thread_iterations_and_cell_of(
    index: &Sym,
    vars: &[usize],
    cells: i128,
    target: &Sym,
) -> Option<(Sym, Vec<i128>, Sym)> {
    let mut l = lin(index);
    let m = l.terms.remove(&Sym::Tid)?;
    let mut steps: Vec<(usize, i128)> = Vec::new();
    for (k, v) in vars.iter().enumerate() {
        steps.push((k, l.terms.remove(&Sym::Var(*v))?));
    }
    let rest = l.into_sym();
    if rest.mentions(&|x| {
        matches!(x, Sym::Tid | Sym::Warp | Sym::WarpLoad(..))
            || matches!(x, Sym::Var(v) if vars.contains(v))
    }) {
        return None;
    }
    steps.sort_by(|a, b| b.1.cmp(&a.1));
    let mut above = m;
    for (_, a) in &steps {
        if !(0 < *a && *a < above) {
            return None;
        }
        above = *a;
    }
    if !(0 < cells && cells <= above) {
        return None;
    }
    let d = lin(&sub(target.clone(), rest));
    let mut thread = Lin::konst(d.konst.div_euclid(m));
    let mut left = d.konst.rem_euclid(m);
    let mut iterations: Vec<i128> = vars.iter().map(|_| 0).collect();
    for (k, a) in &steps {
        iterations[*k] = left.div_euclid(*a);
        left = left.rem_euclid(*a);
    }
    // the cell: what is left of the constant, and at most one part `e % n`
    let mut cell = Lin::konst(left);
    let mut most = left;
    let mut part = false;
    for (atom, c) in d.terms {
        if c % m == 0 {
            thread.terms.insert(atom, c / m);
            continue;
        }
        let below = match &atom {
            Sym::Mod(_, n) if c == 1 && !part => n.as_int().filter(|n| *n > 0)?,
            _ => return None,
        };
        part = true;
        most += below - 1;
        cell.terms.insert(atom, 1);
    }
    if most >= cells {
        return None;
    }
    Some((thread.into_sym(), iterations, cell.into_sym()))
}

/// `first` if `index` is `m * thread_idx() + first` for the constant `m` given and a `first`
/// that is the same for every thread of the block: the `m` cells from `index` on of thread
/// after thread then lie side by side from `first` on, and cell `i` of them is cell
/// `(i - first) % m` of thread `(i - first) / m`.
pub fn rows_from(index: &Sym, m: i128) -> Option<Sym> {
    let mut l = lin(index);
    if m <= 0 || l.terms.remove(&Sym::Tid)? != m {
        return None;
    }
    let first = l.into_sym();
    (!first.mentions(&|x| matches!(x, Sym::Tid | Sym::Warp | Sym::WarpLoad(..)))).then_some(first)
}

/// The integer `c` if `index` is `c * v + rest` for the loop variable `v`, with a `rest` that
/// does not mention `v`, and `c` is not zero: then two iterations have different indices.
pub fn var_coeff(index: &Sym, v: usize) -> Option<i128> {
    let mut l = lin(index);
    let c = l.terms.remove(&Sym::Var(v))?;
    if c == 0 || l.into_sym().mentions(&|x| matches!(x, Sym::Var(w) if *w == v)) {
        return None;
    }
    Some(c)
}

/// The name under which the device before the launch is printed (`Sym::Mem`).
pub const MEM0: &str = "mem0__";

// ---------------------------------------------------------------------------------------
// Templates (`Sym::Spec`)
// ---------------------------------------------------------------------------------------

/// The words of a template that are not the author's.
pub const HOLE: &str = "hole__";
pub const STABLE: &str = "stable__";
pub const BEFORE: &str = "mem__";
pub const AT: &str = "at__";

/// A template cut into words (names, keywords) and what is between them. A string literal
/// is not looked into.
fn pieces(template: &str) -> Vec<(bool, &str)> {
    let b = template.as_bytes();
    let word = |c: u8| c == b'_' || c.is_ascii_alphanumeric();
    let mut out = Vec::new();
    let (mut i, mut from) = (0, 0);
    while i < b.len() {
        let c = b[i];
        if c == b'"' {
            i += 1;
            while i < b.len() && b[i] != b'"' {
                if b[i] == b'\\' {
                    i += 1;
                }
                i += 1;
            }
            i = (i + 1).min(b.len());
        } else if (c == b'_' || c.is_ascii_alphabetic()) && (i == 0 || !word(b[i - 1])) {
            if from < i {
                out.push((false, &template[from..i]));
            }
            let start = i;
            while i < b.len() && word(b[i]) {
                i += 1;
            }
            out.push((true, &template[start..i]));
            from = i;
        } else {
            i += 1;
        }
    }
    if from < b.len() {
        out.push((false, &template[from..]));
    }
    out
}

/// Is the word one of a template's own (so that an expression of the author with such a
/// name is not made a template)?
pub fn template_word(w: &str) -> bool {
    [HOLE, STABLE, BEFORE, AT].iter().any(|p| w.starts_with(p))
}

/// Does the template name a cell by the marker `prefix`?
pub fn template_has(template: &str, prefix: &str) -> bool {
    pieces(template).iter().any(|(word, w)| *word && w.starts_with(prefix))
}

/// The buffers whose cells the template names by the marker `prefix`.
pub fn template_cells(template: &str, prefix: &str) -> Vec<String> {
    pieces(template)
        .iter()
        .filter(|(word, _)| *word)
        .filter_map(|(_, w)| w.strip_prefix(prefix))
        .map(|buf| buf.to_string())
        .collect()
}

/// The template with every marker `from` turned into the marker `to`.
pub fn template_rename(template: &str, from: &str, to: &str) -> String {
    let mut out = String::new();
    for (word, w) in pieces(template) {
        match w.strip_prefix(from) {
            Some(rest) if word => {
                out.push_str(to);
                out.push_str(rest);
            }
            _ => out.push_str(w),
        }
    }
    out
}

/// A template as a Verus specification expression: its arguments printed in place of the
/// holes, its cells as terms of the model.
pub fn expand(template: &str, args: &[Sym], n: &Names) -> String {
    let ps = pieces(template);
    let mut out = String::new();
    let mut k = 0;
    while k < ps.len() {
        let (word, w) = ps[k];
        k += 1;
        if !word {
            out.push_str(w);
            continue;
        }
        if let Some(a) = w.strip_prefix(HOLE).and_then(|x| x.parse::<usize>().ok()) {
            match args.get(a) {
                Some(arg) => put(arg, n, &mut out),
                None => out.push_str(w),
            }
            continue;
        }
        let cell = [(STABLE, 0), (BEFORE, 1), (AT, 2)]
            .iter()
            .find_map(|(p, which)| w.strip_prefix(p).map(|buf| (*which, buf)));
        // the marker is followed by its arguments in parentheses
        let open = ps.get(k).and_then(|(_, next)| next.trim_start().strip_prefix('('));
        match (cell, open) {
            (Some((which, buf)), Some(rest)) => {
                while out.ends_with(' ') {
                    out.pop();
                }
                let _ = match which {
                    0 => write!(
                        out,
                        "{}.run.grid().stable({}{}.id(), ",
                        n.launch, n.param_prefix, buf
                    ),
                    1 => write!(out, "{}.mem({}{}.id(), ", MEM0, n.param_prefix, buf),
                    _ => write!(out, "{}.run.at({}{}.id(), ", n.launch, n.param_prefix, buf),
                };
                out.push_str(rest);
                k += 1;
            }
            _ => out.push_str(w),
        }
    }
    out
}

// ---------------------------------------------------------------------------------------
// Printing
// ---------------------------------------------------------------------------------------

/// Where a value is printed. The same value is spelled differently in a specification
/// function of the kernel type and inside the kernel body.
pub struct Names<'a> {
    /// The launch: `l` in a specification function, `th@.launch` in the body.
    pub launch: &'a str,
    /// The thread index: `tid` or `th@.tid`.
    pub tid: &'a str,
    /// The warp index if it has a name of its own (`warp` in the warp schedule).
    pub warp: Option<&'a str>,
    /// Name of each loop variable.
    pub var: &'a dyn Fn(usize) -> String,
    /// How a parameter is reached: `self.` in specification functions and in the body.
    pub param_prefix: &'a str,
}

/// The value as a Verus specification expression of type `int` (or `bool`; a float value:
/// `f32`).
pub fn verus(s: &Sym, n: &Names) -> String {
    let mut out = String::new();
    put(s, n, &mut out);
    out
}

/// The value as a Verus specification expression of type `u32`: what a cell holds. The bits
/// of a float are printed as they are (`f32_to_bits(f)`), not by way of `int`: Verus has no
/// bound for them from which it could undo the two casts.
pub fn verus_u32(s: &Sym, n: &Names) -> String {
    let mut out = String::new();
    put_u32(s, n, &mut out);
    out
}

/// The same into `out`. A cell and a word that the model names (the bits of a float, a BF16
/// pattern, two packed elements) are printed as the `u32` they are.
fn put_u32(s: &Sym, n: &Names, out: &mut String) {
    match s {
        Sym::Bits(f) => {
            out.push_str("f32_to_bits(");
            put(f, n, out);
            out.push(')');
        }
        Sym::Bf16(f) => {
            out.push_str("bf16_of_f32(");
            put(f, n, out);
            out.push(')');
        }
        Sym::Pack16(lo, hi) => {
            out.push_str("pack16(");
            put_u32(lo, n, out);
            out.push_str(", ");
            put_u32(hi, n, out);
            out.push(')');
        }
        _ => {
            if !put_cell(s, n, out) {
                out.push('(');
                put(s, n, out);
                out.push_str(") as u32");
            }
        }
    }
}

/// An element of 16 bits as a `u32`. One half of a word is printed as the model's `half`,
/// which is what a host has for an element of 16 bits; also where a condition chooses
/// between the halves.
fn put_elem16(h: &Sym, n: &Names, out: &mut String) {
    match (half_of(h), h) {
        (Some((w, e)), _) => {
            out.push_str("half(");
            put_u32(w, n, out);
            let _ = write!(out, ", {})", e);
        }
        (None, Sym::Ite(c, a, b)) => {
            out.push_str("(if ");
            put(c, n, out);
            out.push_str(" { ");
            put_elem16(a, n, out);
            out.push_str(" } else { ");
            put_elem16(b, n, out);
            out.push_str(" })");
        }
        _ => put_u32(h, n, out),
    }
}

/// A cell of memory as the `u32` that the model has for it. `false`: `s` is not a cell.
fn put_cell(s: &Sym, n: &Names, out: &mut String) -> bool {
    match s {
        Sym::Load(buf, a) => {
            let _ = write!(out, "{}.run.grid().stable({}{}.id(), ", n.launch, n.param_prefix, buf);
            put(a, n, out);
            out.push(')');
        }
        // (the kernel syntax has no cluster barrier: the cluster phase is 0)
        Sym::BlockLoad(buf, a, bp) => {
            let _ = write!(out, "{}.run.block_stable({}{}.id(), ", n.launch, n.param_prefix, buf);
            put(a, n, out);
            out.push_str(", 0nat, (");
            put(bp, n, out);
            out.push_str(") as nat)");
        }
        Sym::WarpLoad(buf, a, bp, wp) => {
            let _ = write!(out, "{}.run.stable({}{}.id(), ", n.launch, n.param_prefix, buf);
            put(a, n, out);
            out.push_str(", 0nat, (");
            put(bp, n, out);
            out.push_str(") as nat, (");
            put(&Sym::Warp, n, out);
            out.push_str(") as nat, (");
            put(wp, n, out);
            out.push_str(") as nat)");
        }
        Sym::At(buf, a, bp) => {
            let _ = write!(out, "{}.run.at({}{}.id(), ", n.launch, n.param_prefix, buf);
            put(a, n, out);
            out.push_str(", 0nat, (");
            put(bp, n, out);
            out.push_str(") as nat)");
        }
        Sym::Mem(buf, a) => {
            let _ = write!(out, "{}.mem({}{}.id(), ", MEM0, n.param_prefix, buf);
            put(a, n, out);
            out.push(')');
        }
        _ => return false,
    }
    true
}

fn put(s: &Sym, n: &Names, out: &mut String) {
    let bin = |op: &str, a: &Sym, b: &Sym, out: &mut String| {
        out.push('(');
        put(a, n, out);
        let _ = write!(out, " {} ", op);
        put(b, n, out);
        out.push(')');
    };
    match s {
        Sym::Int(k) if *k < 0 => {
            let _ = write!(out, "(-{}int)", -k);
        }
        Sym::Int(k) => {
            let _ = write!(out, "{}int", k);
        }
        Sym::Bool(b) => {
            let _ = write!(out, "{}", b);
        }
        Sym::Param(p) => {
            let _ = write!(out, "({}{} as int)", n.param_prefix, p);
        }
        Sym::Flag(p) => {
            let _ = write!(out, "{}{}", n.param_prefix, p);
        }
        Sym::Tid => {
            let _ = write!(out, "({} as int)", n.tid);
        }
        Sym::Warp => match n.warp {
            Some(w) => {
                let _ = write!(out, "({} as int)", w);
            }
            None => {
                let _ = write!(out, "(({} as int) / 32int)", n.tid);
            }
        },
        Sym::Bdim => {
            let _ = write!(out, "({}.bdim as int)", n.launch);
        }
        Sym::Bidx => {
            let _ = write!(out, "({}.bidx as int)", n.launch);
        }
        Sym::Gdim => {
            let _ = write!(out, "({}.gdim as int)", n.launch);
        }
        Sym::Var(v) => {
            let _ = write!(out, "({} as int)", (n.var)(*v));
        }
        Sym::Load(..) | Sym::BlockLoad(..) | Sym::WarpLoad(..) | Sym::At(..) | Sym::Mem(..) => {
            out.push('(');
            put_cell(s, n, out);
            out.push_str(" as int)");
        }
        Sym::Spec(template, args) => {
            out.push_str("((");
            out.push_str(&expand(template, args, n));
            out.push_str(") as int)");
        }
        Sym::F(kind, args) => match (kind, args.as_slice()) {
            (F::Lit(text), _) if text.starts_with('-') => {
                let _ = write!(out, "({})", text);
            }
            (F::Lit(text), _) => out.push_str(text),
            (F::Param(p), _) => {
                let _ = write!(out, "{}{}", n.param_prefix, p);
            }
            (F::OfBits, [Sym::Int(k)]) if (0..=u32::MAX as i128).contains(k) => {
                let _ = write!(out, "f32_of_bits({}u32)", k);
            }
            (F::OfBits, [u]) => {
                out.push_str("f32_of_bits(");
                put_u32(u, n, out);
                out.push(')');
            }
            (F::OfBf16, [h]) => {
                out.push_str("f32_of_bf16(");
                put_elem16(h, n, out);
                out.push(')');
            }
            (F::Kept, [Sym::Spec(template, inner)]) => {
                out.push('(');
                out.push_str(&expand(template, inner, n));
                out.push(')');
            }
            (F::Op(op), _) => {
                out.push_str(op.spec());
                out.push('(');
                for (k, a) in args.iter().enumerate() {
                    if k > 0 {
                        out.push_str(", ");
                    }
                    put(a, n, out);
                }
                out.push(')');
            }
            // (not built: `OfBits`, `OfBf16` and `Kept` have one argument)
            _ => out.push_str("arbitrary::<f32>()"),
        },
        Sym::Bits(_) | Sym::Bf16(_) | Sym::Pack16(..) => {
            out.push('(');
            put_u32(s, n, out);
            out.push_str(" as int)");
        }
        Sym::Add(a, b) => bin("+", a, b, out),
        Sym::Sub(a, b) => bin("-", a, b, out),
        Sym::Mul(a, b) => bin("*", a, b, out),
        Sym::Div(a, b) => bin("/", a, b, out),
        Sym::Mod(a, b) => bin("%", a, b, out),
        Sym::Wrap(op, ty, a, b) => {
            let t = ty.name();
            let _ = write!(out, "((");
            put(a, n, out);
            let _ = write!(out, " as {}).{}(", t, op.method());
            put(b, n, out);
            let _ = write!(out, " as {}) as int)", t);
        }
        Sym::Ite(c, a, b) => {
            out.push_str("(if ");
            put(c, n, out);
            out.push_str(" { ");
            put(a, n, out);
            out.push_str(" } else { ");
            put(b, n, out);
            out.push_str(" })");
        }
        Sym::Cmp(op, a, b) => bin(op.text(), a, b, out),
        Sym::Flt(a, b) => {
            out.push_str("flt(");
            put(a, n, out);
            out.push_str(", ");
            put(b, n, out);
            out.push(')');
        }
        Sym::And(a, b) => bin("&&", a, b, out),
        Sym::Or(a, b) => bin("||", a, b, out),
        Sym::Not(a) => {
            out.push_str("(!");
            put(a, n, out);
            out.push(')');
        }
    }
}

/// The value in the node shapes of faial-subgroup's protocol export, over mathematical
/// integers (no `signed` field, no `convert` node). `var_name` names a loop variable.
/// Floats have nodes of their own, which that export does not have: a float value is
/// `{"kind": "float", "form": ..}`, its bits are `float-bits`, its BF16 pattern is
/// `float-bf16` and a comparison of two is `float-rel`; two 16-bit elements in a word are
/// `pack16`.
pub fn json(s: &Sym, var_name: &dyn Fn(usize) -> String) -> String {
    let mut out = String::new();
    put_json(s, var_name, &mut out);
    out
}

fn put_json(s: &Sym, vn: &dyn Fn(usize) -> String, out: &mut String) {
    let var = |name: &str, kind: &str, out: &mut String| {
        let _ = write!(
            out,
            "{{\"kind\": \"var\", \"var\": {{\"name\": \"{}\", \"var_kind\": \"{}\"}}}}",
            name, kind
        );
    };
    let bin = |kind: &str, op: Option<&str>, a: &Sym, b: &Sym, out: &mut String| {
        let _ = write!(out, "{{\"kind\": \"{}\", ", kind);
        if let Some(op) = op {
            let _ = write!(out, "\"op\": \"{}\", ", op);
        }
        out.push_str("\"lhs\": ");
        put_json(a, vn, out);
        out.push_str(", \"rhs\": ");
        put_json(b, vn, out);
        out.push('}');
    };
    match s {
        Sym::Int(k) => {
            let _ = write!(out, "{{\"kind\": \"num\", \"value\": {}}}", k);
        }
        Sym::Bool(b) => {
            let _ = write!(out, "{{\"kind\": \"bool\", \"value\": {}}}", b);
        }
        Sym::Param(p) => var(p, "kernel-parameter", out),
        // a `bool` parameter is a condition: it is not zero
        Sym::Flag(p) => {
            out.push_str("{\"kind\": \"rel\", \"op\": \"ne\", \"lhs\": ");
            var(p, "kernel-parameter", out);
            out.push_str(", \"rhs\": {\"kind\": \"num\", \"value\": 0}}");
        }
        Sym::Tid => var("threadIdx.x", "gpu-runtime", out),
        Sym::Warp => {
            out.push_str("{\"kind\": \"binary\", \"op\": \"div\", \"lhs\": ");
            var("threadIdx.x", "gpu-runtime", out);
            out.push_str(", \"rhs\": {\"kind\": \"num\", \"value\": 32}}");
        }
        Sym::Bdim => var("blockDim.x", "gpu-runtime", out),
        Sym::Bidx => var("blockIdx.x", "gpu-runtime", out),
        Sym::Gdim => var("gridDim.x", "gpu-runtime", out),
        Sym::Var(v) => var(&vn(*v), "loop-variable", out),
        Sym::Load(buf, a) => {
            let _ = write!(out, "{{\"kind\": \"load\", \"array\": \"{}\", \"index\": ", buf);
            put_json(a, vn, out);
            out.push('}');
        }
        Sym::BlockLoad(buf, a, bp) => {
            let _ = write!(out, "{{\"kind\": \"load\", \"array\": \"{}\", \"index\": ", buf);
            put_json(a, vn, out);
            out.push_str(", \"scope\": \"block\", \"block_phase\": ");
            put_json(bp, vn, out);
            out.push('}');
        }
        Sym::WarpLoad(buf, a, bp, wp) => {
            let _ = write!(out, "{{\"kind\": \"load\", \"array\": \"{}\", \"index\": ", buf);
            put_json(a, vn, out);
            out.push_str(", \"scope\": \"warp\", \"block_phase\": ");
            put_json(bp, vn, out);
            out.push_str(", \"warp_phase\": ");
            put_json(wp, vn, out);
            out.push('}');
        }
        // (a value of `crate::values`; no protocol contains one)
        Sym::At(..) | Sym::Mem(..) | Sym::Spec(..) | Sym::F(F::Kept, _) => {
            out.push_str("{\"kind\": \"values-only\"}")
        }
        Sym::F(kind, args) => {
            out.push_str("{\"kind\": \"float\", ");
            match kind {
                F::Lit(text) => {
                    let _ = write!(out, "\"form\": \"literal\", \"text\": \"{}\"", text);
                }
                F::Param(p) => {
                    let _ = write!(out, "\"form\": \"parameter\", \"name\": \"{}\"", p);
                }
                F::OfBits => out.push_str("\"form\": \"of-bits\""),
                F::OfBf16 => out.push_str("\"form\": \"of-bf16\""),
                F::Op(op) => {
                    let _ = write!(out, "\"form\": \"op\", \"op\": \"{}\"", op.spec());
                }
                F::Kept => {}
            }
            out.push_str(", \"args\": [");
            for (k, a) in args.iter().enumerate() {
                if k > 0 {
                    out.push_str(", ");
                }
                put_json(a, vn, out);
            }
            out.push_str("]}");
        }
        Sym::Bits(f) => {
            out.push_str("{\"kind\": \"float-bits\", \"arg\": ");
            put_json(f, vn, out);
            out.push('}');
        }
        Sym::Bf16(f) => {
            out.push_str("{\"kind\": \"float-bf16\", \"arg\": ");
            put_json(f, vn, out);
            out.push('}');
        }
        Sym::Pack16(lo, hi) => bin("pack16", None, lo, hi, out),
        Sym::Flt(a, b) => bin("float-rel", Some("lt"), a, b, out),
        Sym::Add(a, b) => bin("binary", Some("add"), a, b, out),
        Sym::Sub(a, b) => bin("binary", Some("sub"), a, b, out),
        Sym::Mul(a, b) => bin("binary", Some("mul"), a, b, out),
        Sym::Div(a, b) => bin("binary", Some("div"), a, b, out),
        Sym::Mod(a, b) => bin("binary", Some("mod"), a, b, out),
        Sym::Wrap(op, ty, a, b) => {
            let _ = write!(
                out,
                "{{\"kind\": \"call\", \"name\": \"{}\", \"bits\": {}, \"args\": [",
                op.method(),
                ty.bits()
            );
            put_json(a, vn, out);
            out.push_str(", ");
            put_json(b, vn, out);
            out.push_str("]}");
        }
        Sym::Ite(c, a, b) => {
            out.push_str("{\"kind\": \"if\", \"cond\": ");
            put_json(c, vn, out);
            out.push_str(", \"then\": ");
            put_json(a, vn, out);
            out.push_str(", \"else\": ");
            put_json(b, vn, out);
            out.push('}');
        }
        Sym::Cmp(op, a, b) => bin("rel", Some(op.json()), a, b, out),
        Sym::And(a, b) => bin("and", None, a, b, out),
        Sym::Or(a, b) => bin("or", None, a, b, out),
        Sym::Not(a) => {
            out.push_str("{\"kind\": \"not\", \"arg\": ");
            put_json(a, vn, out);
            out.push('}');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names<'a>(var: &'a dyn Fn(usize) -> String) -> Names<'a> {
        Names { launch: "l", tid: "tid", warp: None, var, param_prefix: "self." }
    }

    #[test]
    fn linear_forms_are_collected() {
        // 0 + (r - 0) * 2 + 1  ==>  2 * r + 1
        let r = Sym::Var(0);
        let e = add(add(int(0), mul(sub(r.clone(), int(0)), int(2))), int(1));
        let var = |_: usize| "r".to_string();
        assert_eq!(verus(&e, &names(&var)), "((2int * (r as int)) + 1int)");
        assert_eq!(const_diff(&add(e.clone(), int(3)), &e), Some(3));
        assert_eq!(const_diff(&e, &r), None);
    }

    #[test]
    fn differences_print_positive_terms_first() {
        let e = sub(Sym::Param("n".into()), Sym::Tid);
        let var = |_: usize| String::new();
        assert_eq!(verus(&e, &names(&var)), "((self.n as int) - (tid as int))");
        let e = sub(int(0), Sym::Tid);
        assert_eq!(verus(&e, &names(&var)), "(0int - (tid as int))");
    }

    #[test]
    fn trivial_conditions_are_decided() {
        let x = Sym::Param("n".into());
        assert_eq!(cmp(CmpOp::Le, x.clone(), add(x.clone(), int(1))), Sym::Bool(true));
        assert_eq!(cmp(CmpOp::Lt, x.clone(), x.clone()), Sym::Bool(false));
        assert_eq!(ite(Sym::Bool(true), int(1), int(2)), int(1));
        assert_eq!(
            not(cmp(CmpOp::Lt, Sym::Tid, x.clone())),
            Sym::Cmp(CmpOp::Ge, Box::new(Sym::Tid), Box::new(x))
        );
    }

    #[test]
    fn a_clause_of_the_contract_decides_a_comparison_that_differs_by_a_constant() {
        let n = Sym::Param("n".into());
        let raw = |op, a: Sym, b: Sym| Sym::Cmp(op, Box::new(a), Box::new(b));
        let facts = [raw(CmpOp::Le, int(1), n.clone())];
        // `1 <= n` decides `0 < n`, and `n <= 0`
        assert_eq!(decided_by(&raw(CmpOp::Lt, int(0), n.clone()), &facts), Some(true));
        assert_eq!(decided_by(&raw(CmpOp::Le, n.clone(), int(0)), &facts), Some(false));
        // it does not decide `1 < n`, nor anything about another parameter
        assert_eq!(decided_by(&raw(CmpOp::Lt, int(1), n.clone()), &facts), None);
        let m = Sym::Param("m".into());
        assert_eq!(decided_by(&raw(CmpOp::Lt, int(0), m.clone()), &facts), None);
        // an equation is two comparisons, and both are needed
        let two = [raw(CmpOp::Eq, m.clone(), add(n.clone(), int(1)))];
        assert_eq!(decided_by(&raw(CmpOp::Lt, n.clone(), m.clone()), &two), Some(true));
        assert_eq!(
            decided_by(&raw(CmpOp::Eq, n.clone(), sub(m.clone(), int(1))), &two),
            Some(true)
        );
        // (what would be decided by a `!=` is not)
        assert_eq!(decided_by(&raw(CmpOp::Eq, m.clone(), n.clone()), &two), None);
        // only a comparison is decided, and nothing by no fact
        assert_eq!(decided_by(&Sym::Bool(true), &facts), None);
        assert_eq!(decided_by(&raw(CmpOp::Lt, int(0), n), &[]), None);
    }

    #[test]
    fn a_quotient_is_taken_only_where_it_is_exact_as_written() {
        let r = Sym::Var(0);
        let e = add(mul(int(4), r.clone()), int(6));
        let half = exact_div(&e, 2).unwrap();
        assert_eq!(const_diff(&half, &add(mul(int(2), r), int(3))), Some(0));
        assert_eq!(exact_div(&e, 4), None);
        assert_eq!(exact_div(&e, 0), None);
    }

    #[test]
    fn substitution_resimplifies() {
        let e = add(mul(int(2), Sym::Var(3)), int(1));
        assert_eq!(e.subst(3, &int(4)), int(9));
        assert_eq!(e.vars(), vec![3]);
    }

    #[test]
    fn a_loaded_value_is_an_atom_with_an_index() {
        let var = |_: usize| String::new();
        let load = |i: Sym| Sym::Load("a".into(), Box::new(i));
        let e = add(load(Sym::Warp), Sym::Tid);
        assert!(
            verus(&e, &names(&var))
                .contains("(l.run.grid().stable(self.a.id(), ((tid as int) / 32int)) as int)")
        );
        // two loads of one cell are one value; the index is part of the value
        assert_eq!(const_diff(&add(load(int(0)), int(2)), &load(int(0))), Some(2));
        assert_eq!(const_diff(&load(int(0)), &load(int(1))), None);
        assert!(e.mentions(&|x| matches!(x, Sym::Warp)));
        assert_eq!(load(Sym::Var(1)).subst(1, &int(7)), load(int(7)));
        assert!(nonneg(&load(Sym::Tid), &|_| None));
        // a template: holes, cells, and what is the author's
        let spec = |t: &str| {
            Sym::Spec(
                t.to_string(),
                vec![Sym::Tid, add(Sym::Var(0), int(1)), Sym::Param("n".into())],
            )
        };
        let names = Names {
            launch: "l",
            tid: "tid",
            warp: None,
            var: &|_| "v".into(),
            param_prefix: "self.",
        };
        assert_eq!(
            verus(
                &spec("f (| i : int | (stable__x ((i) as int)), (hole__0 as nat), hole__1)"),
                &names
            ),
            "((f (| i : int | (l.run.grid().stable(self.x.id(), (i) as int)), ((tid as int) as nat), ((v as int) + 1int))) as int)"
        );
        assert_eq!(
            expand(
                "(mem__x((i) as int)) + (at__s (0, 0nat, (hole__2) as nat)) + \"hole__0\" + hole__9 + my_hole__0",
                &[int(4), int(5), int(6)],
                &names
            ),
            "(mem0__.mem(self.x.id(), (i) as int)) + (l.run.at(self.s.id(), 0, 0nat, (6int) as nat)) + \"hole__0\" + hole__9 + my_hole__0"
        );
        assert_eq!(
            template_rename("(stable__x(i)) unstable__x", STABLE, BEFORE),
            "(mem__x(i)) unstable__x"
        );
        assert!(template_has("(at__s(i))", AT) && !template_has("(flat__s(i))", AT));
        assert_eq!(
            spec("hole__1").subst(0, &int(7)),
            Sym::Spec("hole__1".into(), vec![Sym::Tid, int(8), Sym::Param("n".into())])
        );
        assert_eq!(
            json(&load(int(3)), &|_| String::new()),
            "{\"kind\": \"load\", \"array\": \"a\", \"index\": {\"kind\": \"num\", \"value\": 3}}"
        );
    }

    #[test]
    fn sixteen_bit_elements_and_the_halves_of_a_word() {
        let word = Sym::Load("x".into(), Box::new(Sym::Tid));
        let f = Sym::F(F::Param("a".into()), vec![]);
        let div = |a: &Sym, d: i128| simp(Sym::Div(Box::new(a.clone()), Box::new(int(d))));
        let rem = |a: &Sym, m: i128| simp(Sym::Mod(Box::new(a.clone()), Box::new(int(m))));
        let two_words = add(word.clone(), Sym::Load("y".into(), Box::new(Sym::Tid)));
        // what is below 2^16
        assert!(is16(&int(0xffff)) && !is16(&int(0x10000)));
        assert!(is16(&bf16(f.clone())));
        assert!(is16(&rem(&word, 256)) && is16(&rem(&word, 65536)) && !is16(&rem(&word, 65537)));
        assert!(is16(&div(&word, 65536)) && !is16(&div(&word, 256)));
        assert!(!is16(&word) && !is16(&bits(f.clone())));
        assert!(is16(&ite(cmp(CmpOp::Lt, Sym::Tid, int(4)), rem(&word, 65536), div(&word, 65536))));
        // (a sum of two words need not fit a word: its quotient is not known to be one)
        assert!(is16(&rem(&two_words, 65536)) && !is16(&div(&two_words, 65536)));
        // the halves of a word, and of nothing else
        assert_eq!(half_of(&rem(&word, 65536)), Some((&word, 0)));
        assert_eq!(half_of(&div(&word, 65536)), Some((&word, 1)));
        assert_eq!(half_of(&rem(&word, 256)), None);
        assert_eq!(half_of(&rem(&two_words, 65536)), None);
        // as the model's functions; nothing is computed between a conversion and its
        // inverse, or between a pair and its halves
        let var = |_: usize| String::new();
        let n = names(&var);
        let cell = "l.run.grid().stable(self.x.id(), (tid as int))";
        assert_eq!(
            verus(&of_bf16(div(&word, 65536)), &n),
            format!("f32_of_bf16(half({}, 1))", cell)
        );
        assert_eq!(verus(&of_bf16(word.clone()), &n), format!("f32_of_bf16({})", cell));
        assert_eq!(
            verus(&bf16(of_bf16(rem(&word, 65536))), &n),
            format!("(bf16_of_f32(f32_of_bf16(half({}, 0))) as int)", cell)
        );
        let pair = pack16(bf16(f.clone()), word.clone());
        assert_eq!(verus(&pair, &n), format!("(pack16(bf16_of_f32(self.a), {}) as int)", cell));
        assert_eq!(
            verus(&rem(&pair, 65536), &n),
            format!("((pack16(bf16_of_f32(self.a), {}) as int) % 65536int)", cell)
        );
        // in a protocol: the pattern is an integer that is not computed, the pair is
        let json = |s: &Sym| json(s, &var);
        assert!(json(&bf16(f.clone())).starts_with("{\"kind\": \"float-bf16\", \"arg\": "));
        assert!(json(&pair).contains("\"kind\": \"pack16\""), "{}", json(&pair));
        assert!(
            json(&bits(of_bf16(word.clone()))).contains("\"form\": \"of-bf16\""),
            "{}",
            json(&bits(of_bf16(word.clone())))
        );
    }

    #[test]
    fn a_cell_names_the_thread_and_the_iteration_that_store_to_it() {
        // the four cells of two copies of 16 bytes: s[8 * tid + 4 * r + 1]
        let (r, c) = (Sym::Var(0), Sym::Var(1));
        let index = add(add(mul(Sym::Tid, int(8)), mul(r.clone(), int(4))), int(1));
        let w = Sym::Param("w".into());
        // 8 * w + 5 is the cell of thread w in iteration 1
        let target = add(mul(w.clone(), int(8)), int(5));
        assert_eq!(thread_and_iterations_of(&index, &[0], &target), Some((w.clone(), vec![1])));
        // 8 * (w + 1) + 1: of the next thread, in iteration 0
        let target = add(mul(add(w.clone(), int(1)), int(8)), int(1));
        assert_eq!(
            thread_and_iterations_of(&index, &[0], &target),
            Some((add(w.clone(), int(1)), vec![0]))
        );
        // another cell of the copy (8 * w + 6), and a cell whose iteration is not a constant
        assert_eq!(
            thread_and_iterations_of(&index, &[0], &add(mul(w.clone(), int(8)), int(6))),
            None
        );
        assert_eq!(thread_and_iterations_of(&index, &[0], &add(w.clone(), int(1))), None);
        // two loops: 16 * tid + 8 * r + 4 * c, and 16 * w + 12 is iteration (1, 1)
        let index =
            add(add(mul(Sym::Tid, int(16)), mul(r.clone(), int(8))), mul(c.clone(), int(4)));
        let target = add(mul(w.clone(), int(16)), int(12));
        assert_eq!(
            thread_and_iterations_of(&index, &[0, 1], &target),
            Some((w.clone(), vec![1, 1]))
        );
        // steps that do not nest (the thread's is not the largest): nothing is named
        let index = add(mul(Sym::Tid, int(4)), mul(r.clone(), int(8)));
        assert_eq!(thread_and_iterations_of(&index, &[0], &mul(w, int(4))), None);
    }

    #[test]
    fn a_cell_names_which_cell_of_a_copy_of_sixteen_bytes_it_is() {
        // a lane of a warp loads the word of its group and of its place in the group:
        // 8 * (tid / 4) + tid % 4, and a row is two copies of four cells
        let lane = add(
            mul(Sym::Div(Box::new(Sym::Tid), Box::new(int(4))), int(8)),
            Sym::Mod(Box::new(Sym::Tid), Box::new(int(4))),
        );
        let group = Sym::Div(Box::new(Sym::Tid), Box::new(int(4)));
        let place = Sym::Mod(Box::new(Sym::Tid), Box::new(int(4)));
        // one copy for each thread, s[4 * tid ..]: the row is of threads 2 * g and 2 * g + 1
        let index = mul(Sym::Tid, int(4));
        assert_eq!(
            thread_iterations_and_cell_of(&index, &[], 4, &lane),
            Some((mul(group.clone(), int(2)), vec![], place.clone()))
        );
        assert_eq!(
            thread_iterations_and_cell_of(&index, &[], 4, &add(lane.clone(), int(4))),
            Some((add(mul(group.clone(), int(2)), int(1)), vec![], place.clone()))
        );
        // two copies for each thread in a loop, s[8 * tid + 4 * r ..]: the second half of
        // the row is of iteration 1, and row g + 8 of thread g + 8
        let index = add(mul(Sym::Tid, int(8)), mul(Sym::Var(0), int(4)));
        assert_eq!(
            thread_iterations_and_cell_of(&index, &[0], 4, &add(lane.clone(), int(68))),
            Some((add(group.clone(), int(8)), vec![1], place.clone()))
        );
        // a constant cell of the copy
        assert_eq!(
            thread_iterations_and_cell_of(&index, &[0], 4, &add(mul(Sym::Tid, int(8)), int(6))),
            Some((Sym::Tid, vec![1], int(2)))
        );
        // a place that may be beyond the copy (tid % 8 in a copy of four cells), a store of
        // one cell, and a part that is no remainder: nothing is named
        let wide = add(
            mul(Sym::Div(Box::new(Sym::Tid), Box::new(int(4))), int(8)),
            Sym::Mod(Box::new(Sym::Tid), Box::new(int(8))),
        );
        assert_eq!(thread_iterations_and_cell_of(&index, &[0], 4, &wide), None);
        assert_eq!(thread_iterations_and_cell_of(&index, &[0], 1, &lane), None);
        assert_eq!(thread_and_iterations_of(&index, &[0], &lane), None);
        assert_eq!(
            thread_iterations_and_cell_of(&index, &[0], 4, &add(lane, Sym::Param("n".into()))),
            None
        );
        // the loop's step is smaller than the copy: nothing is named
        let index = add(mul(Sym::Tid, int(8)), mul(Sym::Var(0), int(2)));
        assert_eq!(thread_iterations_and_cell_of(&index, &[0], 4, &mul(Sym::Tid, int(8))), None);
    }

    #[test]
    fn copies_that_lie_side_by_side_start_at_a_cell_that_no_thread_moves() {
        // `4 * thread_idx() + 128`: four cells for each thread, from cell 128 on
        let tid4 = mul(int(4), Sym::Tid);
        assert_eq!(rows_from(&tid4, 4), Some(int(0)));
        assert_eq!(rows_from(&add(tid4.clone(), int(128)), 4), Some(int(128)));
        // the first cell may move with a loop, as the source of a tile does with the round
        let round = mul(int(128), Sym::Var(0));
        assert_eq!(rows_from(&add(round.clone(), tid4.clone()), 4), Some(round));
        // not side by side: cells between the copies of two threads, copies that overlap,
        // a first cell that depends on the thread, and no thread at all
        assert_eq!(rows_from(&mul(int(8), Sym::Tid), 4), None);
        assert_eq!(rows_from(&mul(int(2), Sym::Tid), 4), None);
        let lane = Sym::Mod(Box::new(Sym::Tid), Box::new(int(4)));
        assert_eq!(rows_from(&add(tid4, lane), 4), None);
        assert_eq!(rows_from(&int(128), 4), None);
        // a copy of one cell for each thread
        assert_eq!(rows_from(&add(Sym::Tid, int(3)), 1), Some(int(3)));
    }

    #[test]
    fn products_of_two_values_are_atoms() {
        let e = add(mul(Sym::Bidx, Sym::Bdim), Sym::Tid);
        let f = add(Sym::Tid, mul(Sym::Bdim, Sym::Bidx));
        assert_eq!(e, f);
    }
}

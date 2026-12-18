//! The erasure check: the executable code of an expansion does what the body of the kernel
//! says.
//!
//! What the kernel syntax infers about a kernel is stated to Verus, and Verus checks it
//! against the executable code of the expansion. Nothing in that says that this code is the
//! kernel that was written: a rewriting that changes what the body means changes the
//! inference with it, and the two agree. This module is the other half. It reads the body as
//! written and the executable functions of the expansion with one small interpreter, and
//! compares what the two do: the same operations of the device, in the same order, on the
//! same buffers, indices and values, under the same conditions.
//!
//! The interpreter (`Run`) executes a body on symbols. A value is a term over the kernel's
//! arguments, the queries of the launch and the results of earlier operations; a variable
//! holds a term; an operation of the device (a load, a store, a barrier, a shuffle, a copy,
//! a multiply-accumulate) is an event with its operands as terms. A conditional that has
//! events is a node with its two branches, a loop is a node with its condition, one
//! iteration from an arbitrary state at its head, and what the iteration leaves in the
//! variables it assigns. What a body does is the tree of these nodes (`Node`).
//!
//! Both sides are Rust, so one interpreter reads both and its reading of Rust is the same
//! for both: scopes, the order of evaluation, assignment, conditionals, loops, calls. What
//! differs is how an operation of the device is spelt. In a body it is the kernel syntax
//! (`y[i] = v`, `sync_threads()`); in an expansion it is a call of the model
//! (`y.write(i, v, th__)`, `th__.sync_threads()`). The two spellings are the dictionary of
//! this module, `Run::primitive` and `Run::model`, and nothing else is specific to a side.
//! Specification (proof blocks, assertions, ghost variables, the clauses of a loop) is
//! skipped on both sides: Verus erases it from what runs.
//!
//! An expansion may cut a body into functions and call them. The interpreter executes such a
//! call as Rust does, arguments by value into a scope of its own, so a variable that a
//! function changes and does not give back is a difference like any other.
//!
//! A call of anything else (a function of the author's, a method of a number that is not in
//! the dictionary) is copied by an expansion as it stands. The interpreter does not know
//! what such a function does, so it assumes nothing: the call is an event like an operation
//! of the device, with its operands, in its place among the others, and its result is a
//! value of its own. A method may change what it is called on, so the variable it is called
//! on holds a value of its own afterwards too (`Run::foreign`).
//!
//! What this check trusts: its own reading of Rust and its dictionary. What it does not
//! look at: types (the expansion is typed by rustc; a term has the meaning its types give
//! it), the clauses of the launch contract, and whether a loop terminates.
//!
//! A construct the interpreter has no rule for is an error: a kernel is either checked or
//! rejected.

use crate::kernel::{Error, Kernel, Missing, ParamKind};
use proc_macro2::Span;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;
use verus_syn::spanned::Spanned;
use verus_syn::visit::{self, Visit};
use verus_syn::{
    BinOp, Block, Expr, ExprForLoop, ExprIf, ExprMethodCall, FnArgKind, FnMode, ImplItem,
    ImplItemFn, Item, Lit, Member, Pat, RangeLimits, Stmt, Type, UnOp,
};

/// The parameter of the thread in an expansion.
const TH: &str = "th__";

// ---- terms ----------------------------------------------------------------------------

type Id = usize;

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Term {
    Int(u128),
    /// A float literal, by the bits of its value as an `f64`.
    Float(u64),
    Bool(bool),
    Unit,
    /// Specification: a value that does not exist when the kernel runs.
    Ghost,
    /// A variable declared without a value.
    Undef,
    /// A buffer of the kernel: a buffer argument or a shared array.
    Buf(String),
    /// An argument of the kernel that is passed by value.
    Arg(String),
    /// A query of the launch (`thread_idx`), or a path (`u32::MAX`).
    Name(String),
    /// What the n-th operation of the device gave.
    Ev(usize),
    /// A variable at the head of the k-th loop, in an iteration that is any of them.
    Head(usize, String),
    /// An operator, a named function, a cast, an array, a tuple, a selection.
    Op(String, Vec<Id>),
}

/// Terms, each stored once: two terms are equal when their numbers are.
#[derive(Default)]
struct Terms {
    nodes: Vec<Term>,
    index: HashMap<Term, Id>,
}

impl Terms {
    fn mk(&mut self, t: Term) -> Id {
        if let Some(id) = self.index.get(&t) {
            return *id;
        }
        let id = self.nodes.len();
        self.nodes.push(t.clone());
        self.index.insert(t, id);
        id
    }

    fn get(&self, id: Id) -> &Term {
        &self.nodes[id]
    }

    fn int(&mut self, n: u128) -> Id {
        self.mk(Term::Int(n))
    }

    fn unit(&mut self) -> Id {
        self.mk(Term::Unit)
    }

    /// An operator applied. Selections from a value that is written out are the selected
    /// part, `a > b` is `b < a`, and `a | b` is `b | a` (as are `&` and `^`, on bits and on
    /// conditions; nothing of the kind is assumed of an operator that floats have): the same
    /// value, said once. The order in which the two operands are *computed* is another
    /// matter and is not lost: what computing them does is in the events.
    fn op(&mut self, name: &str, args: Vec<Id>) -> Id {
        match (name, args.as_slice()) {
            (">", [a, b]) => return self.op("<", vec![*b, *a]),
            (">=", [a, b]) => return self.op("<=", vec![*b, *a]),
            ("|" | "&" | "^", [a, b]) if a > b => return self.op(name, vec![*b, *a]),
            ("index", [a, i]) => {
                if let (Term::Op(f, parts), Term::Int(n)) = (self.get(*a), self.get(*i)) {
                    if f == "array" && (*n as usize) < parts.len() {
                        return parts[*n as usize];
                    }
                }
            }
            ("update", [a, i, v]) => {
                let written = match (self.get(*a), self.get(*i)) {
                    (Term::Op(f, parts), Term::Int(n))
                        if f == "array" && (*n as usize) < parts.len() =>
                    {
                        let mut parts = parts.clone();
                        parts[*n as usize] = *v;
                        Some(parts)
                    }
                    _ => None,
                };
                if let Some(parts) = written {
                    return self.op("array", parts);
                }
            }
            ("ite", [_, a, b]) if a == b => return *a,
            _ => {}
        }
        if let Some(n) = name.strip_prefix("field:") {
            if let (Ok(n), Term::Op(f, parts)) = (n.parse::<usize>(), self.get(args[0])) {
                if f == "tuple" && n < parts.len() {
                    return parts[n];
                }
            }
        }
        self.mk(Term::Op(name.to_string(), args))
    }

    /// A term as text, for a message.
    fn show(&self, id: Id) -> String {
        self.show_to(id, 6)
    }

    fn show_to(&self, id: Id, depth: usize) -> String {
        if depth == 0 {
            return "..".to_string();
        }
        match self.get(id) {
            Term::Int(n) => n.to_string(),
            Term::Float(bits) => format!("{:?}", f64::from_bits(*bits)),
            Term::Bool(b) => b.to_string(),
            Term::Unit => "()".to_string(),
            Term::Ghost => "(specification)".to_string(),
            Term::Undef => "(no value)".to_string(),
            Term::Buf(n) | Term::Arg(n) | Term::Name(n) => n.clone(),
            Term::Ev(n) => format!("result#{}", n),
            Term::Head(k, n) => format!("{}@loop#{}", n, k),
            Term::Op(f, args) => {
                let parts: Vec<String> = args.iter().map(|a| self.show_to(*a, depth - 1)).collect();
                let infix = f.chars().all(|c| !c.is_alphanumeric() && c != ':' && c != '_');
                match (infix, parts.as_slice()) {
                    (true, [a, b]) => format!("({} {} {})", a, f, b),
                    (true, [a]) => format!("{}{}", f, a),
                    _ => format!("{}({})", f, parts.join(", ")),
                }
            }
        }
    }
}

// ---- what a body does -----------------------------------------------------------------

/// An operation of the device: its name in the model, and its operands in the model's order.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Event {
    op: &'static str,
    args: Vec<Id>,
}

#[derive(Clone, Debug)]
enum Node {
    Event(Event, Span),
    If {
        cond: Id,
        then: Vec<Node>,
        els: Vec<Node>,
        /// A branch leaves the kernel: each branch is everything the thread still does.
        ends: bool,
        span: Span,
    },
    Loop {
        /// What evaluating the condition does, and its value.
        test: Vec<Node>,
        cond: Id,
        /// The same loop said another way (`Run::for_loop`), where there is one.
        also: Option<Also>,
        body: Vec<Node>,
        /// The variables an iteration assigns: what they hold before the loop, and at the
        /// end of an iteration that started with them at the head.
        entry: BTreeMap<String, Id>,
        carried: BTreeMap<String, Id>,
        span: Span,
    },
}

/// Another way to say a `for` loop: its condition, and what an iteration leaves in its
/// variable.
#[derive(Clone, Debug)]
struct Also {
    cond: Id,
    var: String,
    next: Id,
}

type Scope = HashMap<String, Id>;

/// The statements that follow the one being executed, out to the end of the body: what a
/// thread goes on with if it does not leave.
struct Frame<'a> {
    stmts: &'a [Stmt],
    /// The number of scopes open where these statements stand.
    depth: usize,
    next: Cont<'a>,
}

type Cont<'a> = Option<Rc<Frame<'a>>>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    /// A body as written, in the kernel syntax.
    Body,
    /// The executable code of an expansion, against the model.
    Expansion,
}

struct Run<'a> {
    side: Side,
    kernel: &'a Kernel,
    /// The executable functions of the expansion, by name.
    helpers: HashMap<String, &'a ImplItemFn>,
    terms: &'a mut Terms,
    env: Vec<Scope>,
    /// The operation of every event so far, by its number.
    kinds: Vec<&'static str>,
    loops: usize,
    /// Is the variable at the head of the loop a float?
    float_heads: HashMap<(usize, String), bool>,
    out: Vec<Vec<Node>>,
    depth: usize,
}

type Res<T> = Result<T, Error>;

/// A construct the interpreter has no rule for. The message is what the construct is;
/// `check` says the rest, which depends on the side.
fn no_rule(span: Span, what: &str) -> Error {
    Error::new(span, what)
}

fn ident_of(e: &Expr) -> Option<String> {
    match e {
        Expr::Path(p) if p.qself.is_none() && p.attrs.is_empty() => {
            p.path.get_ident().map(|i| i.to_string())
        }
        Expr::Paren(p) => ident_of(&p.expr),
        Expr::Group(g) => ident_of(&g.expr),
        _ => None,
    }
}

fn is_ghost_stmt(e: &Expr) -> bool {
    match e {
        Expr::Assert(_) | Expr::Assume(_) | Expr::AssertForall(_) | Expr::RevealHide(_) => true,
        Expr::Unary(u) => matches!(u.op, UnOp::Proof(_)),
        _ => false,
    }
}

/// `Ghost(..)` and `Tracked(..)`: specification passed where the model takes it.
fn is_ghost_arg(e: &Expr) -> bool {
    match e {
        Expr::Call(c) => matches!(ident_of(&c.func).as_deref(), Some("Ghost" | "Tracked")),
        Expr::Paren(p) => is_ghost_arg(&p.expr),
        _ => false,
    }
}

fn is_ghost_type(ty: &Type) -> bool {
    match ty {
        Type::Path(p) => {
            p.path.segments.last().is_some_and(|s| s.ident == "Ghost" || s.ident == "Tracked")
        }
        Type::Paren(p) => is_ghost_type(&p.elem),
        _ => false,
    }
}

struct Returns(bool);

impl<'ast> Visit<'ast> for Returns {
    fn visit_expr(&mut self, e: &'ast Expr) {
        match e {
            Expr::Return(_) => self.0 = true,
            // (specification cannot leave the kernel)
            e if is_ghost_stmt(e) => {}
            _ => visit::visit_expr(self, e),
        }
    }
}

fn has_return(e: &Expr) -> bool {
    let mut r = Returns(false);
    r.visit_expr(e);
    r.0
}

fn if_has_return(i: &ExprIf) -> bool {
    let mut r = Returns(false);
    r.visit_expr_if(i);
    r.0
}

fn block_has_return(b: &Block) -> bool {
    let mut r = Returns(false);
    r.visit_block(b);
    r.0
}

/// The variables that the code may change, by name (`x = ..`, `x += ..`, `x[k] = ..`, and
/// `x.f(..)` for a method `f` that is not of the dictionary), at any depth, specification
/// apart.
fn assigned(exprs: &[&Expr], blocks: &[&Block]) -> BTreeSet<String> {
    struct Assigned(BTreeSet<String>);
    impl<'ast> Visit<'ast> for Assigned {
        fn visit_expr(&mut self, e: &'ast Expr) {
            if is_ghost_stmt(e) {
                return;
            }
            let target = match e {
                Expr::Assign(a) => Some(&*a.left),
                Expr::Binary(b) if assign_op(&b.op).is_some() => Some(&*b.left),
                // (a method that is not of the dictionary may change what it is called on)
                Expr::MethodCall(m) if !KNOWN_METHODS.contains(&m.method.to_string().as_str()) => {
                    Some(&*m.receiver)
                }
                _ => None,
            };
            if let Some(name) = target.and_then(root_of) {
                self.0.insert(name);
            }
            visit::visit_expr(self, e);
        }
    }
    let mut a = Assigned(BTreeSet::new());
    for e in exprs {
        a.visit_expr(e);
    }
    for b in blocks {
        a.visit_block(b);
    }
    a.0
}

/// The methods of the dictionary: of numbers, of the model's buffers and of its thread. None
/// changes a variable of the kernel. A method of any other name may change the variable it
/// is called on (`Run::foreign`).
const KNOWN_METHODS: &[&str] = &[
    "wrapping_add",
    "wrapping_sub",
    "wrapping_mul",
    "max",
    "exp2",
    "log2",
    "sqrt",
    "step_by",
    "read",
    "write",
    "cp_async",
    "cp_async_zfill",
    "cp_async16",
    "thread_idx",
    "block_idx",
    "block_dim",
    "grid_dim",
    "uniform_block",
    "uniform_warp",
    "left_phase",
    "sync_threads",
    "sync_warp",
    "cp_async_commit",
    "cp_async_wait",
    "shfl",
    "shfl_xor",
    "reduce_sum",
    "mma_bf16",
];

/// The variable a place is a part of: `x` for `x`, `x[i]`, `x.0`.
fn root_of(mut place: &Expr) -> Option<String> {
    loop {
        match place {
            Expr::Index(ix) => place = &ix.expr,
            Expr::Field(f) => place = &f.base,
            Expr::Paren(p) => place = &p.expr,
            _ => return ident_of(place),
        }
    }
}

fn bin_name(op: &BinOp) -> Option<&'static str> {
    Some(match op {
        BinOp::Add(_) => "+",
        BinOp::Sub(_) => "-",
        BinOp::Mul(_) => "*",
        BinOp::Div(_) => "/",
        BinOp::Rem(_) => "%",
        BinOp::BitXor(_) => "^",
        BinOp::BitAnd(_) => "&",
        BinOp::BitOr(_) => "|",
        BinOp::Shl(_) => "<<",
        BinOp::Shr(_) => ">>",
        BinOp::Eq(_) => "==",
        BinOp::Ne(_) => "!=",
        BinOp::Lt(_) => "<",
        BinOp::Le(_) => "<=",
        BinOp::Gt(_) => ">",
        BinOp::Ge(_) => ">=",
        _ => return None,
    })
}

/// The operator of a compound assignment.
fn assign_op(op: &BinOp) -> Option<&'static str> {
    Some(match op {
        BinOp::AddAssign(_) => "+",
        BinOp::SubAssign(_) => "-",
        BinOp::MulAssign(_) => "*",
        BinOp::DivAssign(_) => "/",
        BinOp::RemAssign(_) => "%",
        BinOp::BitXorAssign(_) => "^",
        BinOp::BitAndAssign(_) => "&",
        BinOp::BitOrAssign(_) => "|",
        BinOp::ShlAssign(_) => "<<",
        BinOp::ShrAssign(_) => ">>",
        _ => return None,
    })
}

impl<'a> Run<'a> {
    fn new(side: Side, kernel: &'a Kernel, terms: &'a mut Terms) -> Run<'a> {
        Run {
            side,
            kernel,
            helpers: HashMap::new(),
            terms,
            env: vec![Scope::new()],
            kinds: Vec::new(),
            loops: 0,
            float_heads: HashMap::new(),
            out: vec![Vec::new()],
            depth: 0,
        }
    }

    // ---- variables ----

    fn lookup(&self, name: &str) -> Option<Id> {
        self.env.iter().rev().find_map(|s| s.get(name).copied())
    }

    fn bind(&mut self, name: String, v: Id) {
        self.env.last_mut().expect("a scope").insert(name, v);
    }

    fn set(&mut self, name: &str, v: Id, span: Span) -> Res<()> {
        for scope in self.env.iter_mut().rev() {
            if let Some(slot) = scope.get_mut(name) {
                *slot = v;
                return Ok(());
            }
        }
        Err(no_rule(span, &format!("an assignment to `{}`, which is not a variable here", name)))
    }

    /// A name that is no variable: a buffer or an argument of the kernel.
    fn of_kernel(&mut self, name: &str) -> Option<Id> {
        if self.kernel.is_buffer(name) {
            return Some(self.terms.mk(Term::Buf(name.to_string())));
        }
        let scalar = self
            .kernel
            .params
            .iter()
            .any(|p| p.name == name && matches!(p.kind, ParamKind::Scalar(_)));
        scalar.then(|| self.terms.mk(Term::Arg(name.to_string())))
    }

    fn name(&mut self, name: &str, span: Span) -> Res<Id> {
        if let Some(v) = self.lookup(name) {
            return Ok(v);
        }
        // In a body an argument of the kernel is in scope by its name. An expansion takes
        // it from `self` first (`Run::field`).
        if self.side == Side::Body {
            if let Some(v) = self.of_kernel(name) {
                return Ok(v);
            }
        }
        Err(no_rule(span, &format!("the name `{}`, which is nothing declared here", name)))
    }

    // ---- events ----

    fn push(&mut self, n: Node) {
        self.out.last_mut().expect("a list of nodes").push(n);
    }

    /// The event, and the term for what it gives.
    fn event(&mut self, op: &'static str, args: Vec<Id>, span: Span) -> Id {
        let n = self.kinds.len();
        self.kinds.push(op);
        self.push(Node::Event(Event { op, args }, span));
        self.terms.mk(Term::Ev(n))
    }

    /// Is the value a float? By its form: what makes a float is a float.
    fn is_float(&self, id: Id) -> bool {
        match self.terms.get(id) {
            Term::Float(_) => true,
            Term::Arg(name) => self.kernel.params.iter().any(|p| {
                p.name == name.as_str() && matches!(&p.ty, Type::Path(t) if t.path.is_ident("f32"))
            }),
            Term::Head(k, name) => {
                self.float_heads.get(&(*k, name.clone())).copied().unwrap_or(false)
            }
            Term::Ev(n) => self.kinds[*n] == "mma_bf16",
            Term::Op(f, args) => match f.as_str() {
                "uint_as_float" | "bf16_to_f" | "max" | "exp2" | "log2" | "sqrt" | "as:f32" => true,
                "+" | "-" | "*" | "/" => args.iter().any(|a| self.is_float(*a)),
                "neg" | "index" | "update" => self.is_float(args[0]),
                "ite" => self.is_float(args[1]) || self.is_float(args[2]),
                "array" => args.iter().any(|a| self.is_float(*a)),
                _ => false,
            },
            _ => false,
        }
    }

    // ---- statements ----

    /// The statements, and after them what `k` says follows. `true`: the thread is at the
    /// end of the kernel (it left, or what followed has been executed with a branch).
    fn seq(&mut self, stmts: &'a [Stmt], k: &Cont<'a>) -> Res<bool> {
        for (j, stmt) in stmts.iter().enumerate() {
            let follows = |depth: usize| -> Cont<'a> {
                Some(Rc::new(Frame { stmts: &stmts[j + 1..], depth, next: k.clone() }))
            };
            match stmt {
                Stmt::Expr(Expr::Return(r), _) => {
                    return match &r.expr {
                        None => Ok(true),
                        Some(e) => Err(no_rule(e.span(), "a `return` with a value")),
                    };
                }
                Stmt::Expr(Expr::If(i), _) if if_has_return(i) => {
                    let k2 = follows(self.env.len());
                    self.leaving_if(i, &k2)?;
                    return Ok(true);
                }
                Stmt::Expr(Expr::Block(b), _)
                    if b.label.is_none() && block_has_return(&b.block) =>
                {
                    let depth = self.env.len();
                    let k2 = follows(depth);
                    self.env.push(Scope::new());
                    if self.seq(&b.block.stmts, &k2)? {
                        return Ok(true);
                    }
                    self.env.truncate(depth);
                }
                other => self.stmt(other)?,
            }
        }
        Ok(false)
    }

    /// What follows, out to the end of the kernel.
    fn resume(&mut self, k: &Cont<'a>) -> Res<()> {
        let mut k = k.clone();
        while let Some(f) = k {
            self.env.truncate(f.depth);
            if self.seq(f.stmts, &f.next)? {
                return Ok(());
            }
            k = f.next.clone();
        }
        Ok(())
    }

    /// An `if` in which a thread may leave the kernel. Each branch is executed with what
    /// follows the `if`, out to the end: nothing is common to a thread that left and one
    /// that did not.
    fn leaving_if(&mut self, i: &'a ExprIf, k: &Cont<'a>) -> Res<()> {
        let cond = self.cond(&i.cond)?;
        let base = self.env.clone();
        self.out.push(Vec::new());
        self.env.push(Scope::new());
        if !self.seq(&i.then_branch.stmts, k)? {
            self.resume(k)?;
        }
        let then = self.out.pop().expect("the nodes of a branch");
        self.env = base;
        self.out.push(Vec::new());
        match i.else_branch.as_ref().map(|(_, e)| &**e) {
            None => self.resume(k)?,
            Some(Expr::Block(b)) if b.label.is_none() => {
                self.env.push(Scope::new());
                if !self.seq(&b.block.stmts, k)? {
                    self.resume(k)?;
                }
            }
            Some(Expr::If(next)) if if_has_return(next) => self.leaving_if(next, k)?,
            Some(other) => {
                self.expr(other)?;
                self.resume(k)?;
            }
        }
        let els = self.out.pop().expect("the nodes of a branch");
        self.push(Node::If { cond, then, els, ends: true, span: i.if_token.span });
        Ok(())
    }

    fn stmt(&mut self, stmt: &'a Stmt) -> Res<()> {
        match stmt {
            Stmt::Local(l) => {
                if l.ghost.is_some() || l.tracked.is_some() {
                    return Ok(());
                }
                let (pat, ty) = match &l.pat {
                    Pat::Type(pt) => (&*pt.pat, Some(&*pt.ty)),
                    other => (other, None),
                };
                let value = match (&l.init, ty) {
                    // A variable of specification. Its value is made by executable code
                    // all the same, so that code has to be `Ghost(..)`, which does nothing.
                    (Some(init), Some(ty)) if is_ghost_type(ty) => {
                        if init.diverge.is_some() || !is_ghost_arg(&init.expr) {
                            return Err(no_rule(
                                l.span(),
                                "a variable of specification whose value is not written `Ghost(..)`",
                            ));
                        }
                        self.terms.mk(Term::Ghost)
                    }
                    (Some(init), _) => {
                        if init.diverge.is_some() {
                            return Err(no_rule(l.span(), "`let ... else`"));
                        }
                        self.expr(&init.expr)?
                    }
                    (None, _) => self.terms.mk(Term::Undef),
                };
                self.bind_pat(pat, value)
            }
            Stmt::Expr(e, _) => {
                self.expr(e)?;
                Ok(())
            }
            Stmt::Item(i) => Err(no_rule(i.span(), "an item in a body")),
            Stmt::Macro(m) => Err(no_rule(m.span(), "a macro")),
        }
    }

    fn bind_pat(&mut self, pat: &Pat, value: Id) -> Res<()> {
        match pat {
            Pat::Ident(p) if p.by_ref.is_none() && p.subpat.is_none() => {
                self.bind(p.ident.to_string(), value);
                Ok(())
            }
            Pat::Wild(_) => Ok(()),
            Pat::Paren(p) => self.bind_pat(&p.pat, value),
            Pat::Type(pt) => self.bind_pat(&pt.pat, value),
            Pat::Tuple(t) => {
                for (n, p) in t.elems.iter().enumerate() {
                    let part = self.terms.op(&format!("field:{}", n), vec![value]);
                    self.bind_pat(p, part)?;
                }
                Ok(())
            }
            other => Err(no_rule(other.span(), "this pattern")),
        }
    }

    /// A block as a value: its statements in a scope of their own, and what its last
    /// expression gives.
    fn block(&mut self, b: &'a Block) -> Res<Id> {
        let depth = self.env.len();
        self.env.push(Scope::new());
        let mut value = self.terms.unit();
        for (n, stmt) in b.stmts.iter().enumerate() {
            match stmt {
                Stmt::Expr(e, None) if n + 1 == b.stmts.len() => value = self.expr(e)?,
                other => self.stmt(other)?,
            }
        }
        self.env.truncate(depth);
        Ok(value)
    }

    // ---- expressions ----

    /// A condition. In an expansion it may be wrapped in the model's statement that the
    /// block, or the warp, agrees on it; the value is the condition's.
    fn cond(&mut self, e: &'a Expr) -> Res<Id> {
        self.expr(e)
    }

    fn expr(&mut self, e: &'a Expr) -> Res<Id> {
        let span = e.span();
        if is_ghost_stmt(e) {
            return Ok(self.terms.unit());
        }
        match e {
            Expr::Paren(p) => self.expr(&p.expr),
            Expr::Group(g) => self.expr(&g.expr),
            Expr::Lit(l) => match &l.lit {
                Lit::Int(i) => match i.base10_parse::<u128>() {
                    Ok(n) => Ok(self.terms.int(n)),
                    Err(_) => Err(no_rule(span, "this number")),
                },
                Lit::Float(f) => match f.base10_parse::<f64>() {
                    Ok(x) => Ok(self.terms.mk(Term::Float(x.to_bits()))),
                    Err(_) => Err(no_rule(span, "this number")),
                },
                Lit::Bool(b) => Ok(self.terms.mk(Term::Bool(b.value))),
                _ => Err(no_rule(span, "this literal")),
            },
            Expr::Path(p) => match ident_of(e) {
                Some(name) => self.name(&name, span),
                None if p.qself.is_none() => {
                    let text: String = quote::ToTokens::to_token_stream(&p.path)
                        .to_string()
                        .chars()
                        .filter(|c| !c.is_whitespace())
                        .collect();
                    Ok(self.terms.mk(Term::Name(text)))
                }
                None => Err(no_rule(span, "this path")),
            },
            // A shared reference to a value and what it refers to: values, by these names. (A
            // `&mut` has no rule: what is done through it would be done to a variable.)
            Expr::Reference(r) if r.mutability.is_none() => {
                let v = self.expr(&r.expr)?;
                Ok(self.terms.op("ref", vec![v]))
            }
            Expr::Reference(_) => Err(no_rule(
                span,
                "a `&mut`: what is done through it is done to a variable, from elsewhere",
            )),
            Expr::Unary(u) => {
                let name = match u.op {
                    UnOp::Not(_) => "!",
                    UnOp::Neg(_) => "neg",
                    UnOp::Deref(_) => "deref",
                    _ => return Err(no_rule(span, "this operator")),
                };
                let v = self.expr(&u.expr)?;
                Ok(self.terms.op(name, vec![v]))
            }
            Expr::Cast(c) => {
                let v = self.expr(&c.expr)?;
                let ty: String = quote::ToTokens::to_token_stream(&c.ty)
                    .to_string()
                    .chars()
                    .filter(|ch| !ch.is_whitespace())
                    .collect();
                Ok(self.terms.op(&format!("as:{}", ty), vec![v]))
            }
            Expr::Binary(b) => self.binary(b, span),
            Expr::Assign(a) => {
                // the right side first, then the place
                let v = self.expr(&a.right)?;
                self.assign(&a.left, v, None, span)?;
                Ok(self.terms.unit())
            }
            Expr::Index(ix) => {
                let base = self.expr(&ix.expr)?;
                let i = self.expr(&ix.index)?;
                if let Term::Buf(name) = self.terms.get(base).clone() {
                    // `b[i]` in a body: a load, of a float where the cells are floats
                    if self.side != Side::Body {
                        return Err(no_rule(span, "an indexed buffer in an expansion"));
                    }
                    let loaded = self.event("read", vec![base, i], span);
                    return Ok(if self.kernel.is_float_buf(&name) {
                        self.terms.op("uint_as_float", vec![loaded])
                    } else {
                        loaded
                    });
                }
                Ok(self.terms.op("index", vec![base, i]))
            }
            Expr::Field(f) => {
                if ident_of(&f.base).as_deref() == Some("self") {
                    return self.field(&f.member, span);
                }
                let base = self.expr(&f.base)?;
                match &f.member {
                    Member::Unnamed(n) => {
                        Ok(self.terms.op(&format!("field:{}", n.index), vec![base]))
                    }
                    Member::Named(_) => Err(no_rule(span, "a field of a value")),
                }
            }
            Expr::Array(a) => {
                let mut parts = Vec::new();
                for x in &a.elems {
                    parts.push(self.expr(x)?);
                }
                Ok(self.terms.op("array", parts))
            }
            Expr::Repeat(r) => {
                let v = self.expr(&r.expr)?;
                let n = match &*r.len {
                    Expr::Lit(l) => match &l.lit {
                        Lit::Int(i) => i.base10_parse::<usize>().ok(),
                        _ => None,
                    },
                    _ => None,
                };
                match n {
                    Some(n) if n <= 64 => Ok(self.terms.op("array", vec![v; n])),
                    _ => Err(no_rule(
                        span,
                        "an array repeated a number of times that is not a small literal",
                    )),
                }
            }
            Expr::Tuple(t) => {
                let mut parts = Vec::new();
                for x in &t.elems {
                    parts.push(self.expr(x)?);
                }
                Ok(if parts.is_empty() { self.terms.unit() } else { self.terms.op("tuple", parts) })
            }
            Expr::Block(b) if b.label.is_none() => {
                if has_return(e) {
                    return Err(no_rule(
                        span,
                        "a `return` in a block that is a value or stands in a loop",
                    ));
                }
                self.block(&b.block)
            }
            Expr::If(i) => {
                if has_return(e) {
                    return Err(no_rule(
                        span,
                        "a `return` in a conditional that is a value or stands in a loop",
                    ));
                }
                self.if_value(i)
            }
            Expr::While(w) => {
                if w.label.is_some() {
                    return Err(no_rule(span, "a labelled loop"));
                }
                self.while_loop(&w.cond, &w.body, span)?;
                Ok(self.terms.unit())
            }
            Expr::ForLoop(f) => {
                self.for_loop(f, span)?;
                Ok(self.terms.unit())
            }
            Expr::Call(c) => self.call(c, span),
            Expr::MethodCall(m) => self.method(m, span),
            Expr::Return(_) => Err(no_rule(span, "a `return` here")),
            Expr::Break(_) | Expr::Continue(_) => Err(no_rule(span, "`break` and `continue`")),
            _ => Err(no_rule(span, "this form of expression")),
        }
    }

    fn binary(&mut self, b: &'a verus_syn::ExprBinary, span: Span) -> Res<Id> {
        if let Some(name) = assign_op(&b.op) {
            // `x op= e` on numbers: `e` first, then `x` is read
            let v = self.expr(&b.right)?;
            self.assign(&b.left, v, Some(name), span)?;
            return Ok(self.terms.unit());
        }
        if matches!(b.op, BinOp::And(_) | BinOp::Or(_)) {
            let is_and = matches!(b.op, BinOp::And(_));
            let l = self.expr(&b.left)?;
            let base = self.env.clone();
            self.out.push(Vec::new());
            let r = self.expr(&b.right)?;
            let nodes = self.out.pop().expect("the nodes of the right side");
            if nodes.is_empty() && self.env == base {
                return Ok(self.terms.op(if is_and { "&&" } else { "||" }, vec![l, r]));
            }
            // the right side runs only when the left one does not decide
            let after = std::mem::replace(&mut self.env, base.clone());
            let short = self.terms.mk(Term::Bool(!is_and));
            let (then, els, value) = if is_and {
                self.env = self.merged(l, &after, &base);
                (nodes, Vec::new(), self.terms.op("ite", vec![l, r, short]))
            } else {
                self.env = self.merged(l, &base, &after);
                (Vec::new(), nodes, self.terms.op("ite", vec![l, short, r]))
            };
            self.push(Node::If { cond: l, then, els, ends: false, span });
            return Ok(value);
        }
        let Some(name) = bin_name(&b.op) else {
            return Err(no_rule(span, "this operator"));
        };
        let l = self.expr(&b.left)?;
        let r = self.expr(&b.right)?;
        Ok(self.terms.op(name, vec![l, r]))
    }

    /// `place = v`, or `place op= v` where `op` is given. The value has been evaluated; the
    /// place is evaluated now.
    fn assign(&mut self, place: &'a Expr, v: Id, op: Option<&'static str>, span: Span) -> Res<()> {
        match place {
            Expr::Paren(p) => self.assign(&p.expr, v, op, span),
            Expr::Path(_) => {
                let Some(name) = ident_of(place) else {
                    return Err(no_rule(span, "an assignment to this"));
                };
                let new = match op {
                    None => v,
                    Some(op) => {
                        let old = self.name(&name, span)?;
                        self.terms.op(op, vec![old, v])
                    }
                };
                self.set(&name, new, span)
            }
            Expr::Index(ix) => {
                let base = self.expr(&ix.expr)?;
                let i = self.expr(&ix.index)?;
                if let Term::Buf(name) = self.terms.get(base).clone() {
                    // `b[i] = v` in a body: a store, of the bits where the cells are floats
                    if self.side != Side::Body || op.is_some() {
                        return Err(no_rule(span, "this assignment to a cell of a buffer"));
                    }
                    let v = if self.kernel.is_float_buf(&name) {
                        self.terms.op("float_as_uint", vec![v])
                    } else {
                        v
                    };
                    self.event("write", vec![base, i, v], span);
                    return Ok(());
                }
                // an element of a local array
                let Some(name) = ident_of(&ix.expr) else {
                    return Err(no_rule(span, "an assignment to an element of this"));
                };
                let new = match op {
                    None => v,
                    Some(op) => {
                        let old = self.terms.op("index", vec![base, i]);
                        self.terms.op(op, vec![old, v])
                    }
                };
                let whole = self.terms.op("update", vec![base, i, new]);
                self.set(&name, whole, span)
            }
            _ => Err(no_rule(span, "an assignment to this")),
        }
    }

    /// The scopes after a conditional: a variable holds what its branch left in it.
    fn merged(&mut self, cond: Id, then: &[Scope], els: &[Scope]) -> Vec<Scope> {
        let mut out = Vec::with_capacity(then.len());
        for (a, b) in then.iter().zip(els) {
            let mut scope = Scope::new();
            for (name, va) in a {
                let v = match b.get(name) {
                    Some(vb) if vb != va => self.terms.op("ite", vec![cond, *va, *vb]),
                    _ => *va,
                };
                scope.insert(name.clone(), v);
            }
            out.push(scope);
        }
        out
    }

    /// A conditional in which no thread leaves the kernel: both branches, then one state.
    fn if_value(&mut self, i: &'a ExprIf) -> Res<Id> {
        if matches!(&*i.cond, Expr::Let(_)) {
            return Err(no_rule(i.cond.span(), "`if let`"));
        }
        let cond = self.cond(&i.cond)?;
        let base = self.env.clone();
        self.out.push(Vec::new());
        let v1 = self.block(&i.then_branch)?;
        let then = self.out.pop().expect("the nodes of a branch");
        let env1 = std::mem::replace(&mut self.env, base);
        self.out.push(Vec::new());
        let v2 = match i.else_branch.as_ref().map(|(_, e)| &**e) {
            None => self.terms.unit(),
            Some(Expr::Block(b)) if b.label.is_none() => self.block(&b.block)?,
            Some(other) => self.expr(other)?,
        };
        let els = self.out.pop().expect("the nodes of a branch");
        let env2 = std::mem::take(&mut self.env);
        self.env = self.merged(cond, &env1, &env2);
        if !(then.is_empty() && els.is_empty()) {
            self.push(Node::If { cond, then, els, ends: false, span: i.if_token.span });
        }
        Ok(self.terms.op("ite", vec![cond, v1, v2]))
    }

    /// The variables an iteration assigns become what they are at the head of any
    /// iteration. Gives what they held before.
    fn at_head(&mut self, k: usize, names: &BTreeSet<String>) -> BTreeMap<String, Id> {
        let mut entry = BTreeMap::new();
        for name in names {
            // (a variable that holds a buffer holds it for good: see `Run::foreign`)
            let changes = |v: &Id| !matches!(self.terms.get(*v), Term::Buf(_));
            if let Some(v) = self.lookup(name).filter(changes) {
                let float = self.is_float(v);
                self.float_heads.insert((k, name.clone()), float);
                let head = self.terms.mk(Term::Head(k, name.clone()));
                for scope in self.env.iter_mut().rev() {
                    if let Some(slot) = scope.get_mut(name) {
                        *slot = head;
                        break;
                    }
                }
                entry.insert(name.clone(), v);
            }
        }
        entry
    }

    fn while_loop(&mut self, cond: &'a Expr, body: &'a Block, span: Span) -> Res<()> {
        if has_return(cond) || block_has_return(body) {
            return Err(no_rule(span, "a `return` in a loop"));
        }
        let k = self.loops;
        self.loops += 1;
        let names = assigned(&[cond], &[body]);
        let entry = self.at_head(k, &names);
        self.out.push(Vec::new());
        let c = self.cond(cond)?;
        let test = self.out.pop().expect("the nodes of a condition");
        let head = self.env.clone();
        self.out.push(Vec::new());
        self.block(body)?;
        let nodes = self.out.pop().expect("the nodes of an iteration");
        let carried =
            entry.keys().map(|n| (n.clone(), self.lookup(n).expect("a variable"))).collect();
        // after the loop: the state at a head where the condition did not hold
        self.env = head;
        self.push(Node::Loop { test, cond: c, also: None, body: nodes, entry, carried, span });
        Ok(())
    }

    /// `for v in lo..hi` and `for v in (lo..hi).step_by(s)`: the bounds and the step once,
    /// in this order; `v` from `lo` while it is below `hi`, by one or by `s`.
    ///
    /// An expansion has to say this without a sum that could overflow: with a step, the
    /// last step stops at the bound (`if bound - v <= s { v = bound } else { v = v + s }`).
    /// And it may take as the bound `hi`, or `hi` made no less than `lo`
    /// (`if hi < lo { lo } else { hi }`), which it does where its proofs need the bound to be
    /// one that `v` does not pass. The two are one loop. If `hi` is not below `lo`, the two
    /// bounds are the same number. If it is, no iteration runs with either: `v` starts at
    /// `lo`, which is below neither. The loop carries both ways of saying it (`Also`), and
    /// an expansion is to have one of them, in its condition and in its step alike.
    fn for_loop(&mut self, f: &'a ExprForLoop, span: Span) -> Res<()> {
        if f.label.is_some() || f.expr_name.is_some() {
            return Err(no_rule(span, "a labelled loop or a named iterator"));
        }
        let var = match &*f.pat {
            Pat::Ident(p) if p.by_ref.is_none() && p.subpat.is_none() => p.ident.to_string(),
            other => return Err(no_rule(other.span(), "this loop variable")),
        };
        let mut range: &'a Expr = &f.expr;
        while let Expr::Paren(p) = range {
            range = &p.expr;
        }
        let mut step: Option<&'a Expr> = None;
        if let Expr::MethodCall(m) = range {
            if m.method == "step_by" && m.args.len() == 1 {
                step = Some(&m.args[0]);
                range = &m.receiver;
                while let Expr::Paren(p) = range {
                    range = &p.expr;
                }
            }
        }
        let Expr::Range(r) = range else {
            return Err(no_rule(f.expr.span(), "a loop over anything but `lo..hi`"));
        };
        let (Some(lo), Some(hi), RangeLimits::HalfOpen(_)) = (&r.start, &r.end, &r.limits) else {
            return Err(no_rule(r.span(), "a loop over anything but `lo..hi`"));
        };
        if block_has_return(&f.body) {
            return Err(no_rule(span, "a `return` in a loop"));
        }
        let lo = self.expr(lo)?;
        let hi = self.expr(hi)?;
        let step = match step {
            Some(s) => Some(self.expr(s)?),
            None => None,
        };
        let below = self.terms.op("<", vec![hi, lo]);
        let no_less = self.terms.op("ite", vec![below, lo, hi]);
        let depth = self.env.len();
        self.env.push(Scope::new());
        self.bind(var.clone(), lo);
        let k = self.loops;
        self.loops += 1;
        let mut names = assigned(&[], &[&f.body]);
        if names.contains(&var) {
            return Err(no_rule(span, "an assignment to the variable of a `for` loop"));
        }
        names.insert(var.clone());
        let entry = self.at_head(k, &names);
        let v = self.lookup(&var).expect("the loop variable");
        // The condition with a bound, and what an iteration leaves in the variable.
        let said = |terms: &mut Terms, bound: Id| -> (Id, Id) {
            let cond = terms.op("<", vec![v, bound]);
            let next = match step {
                None => {
                    let one = terms.int(1);
                    terms.op("+", vec![v, one])
                }
                Some(s) => {
                    let left = terms.op("-", vec![bound, v]);
                    let last = terms.op("<=", vec![left, s]);
                    let on = terms.op("+", vec![v, s]);
                    terms.op("ite", vec![last, bound, on])
                }
            };
            (cond, next)
        };
        let (cond, next) = said(self.terms, hi);
        let (other_cond, other_next) = said(self.terms, no_less);
        let also = Some(Also { cond: other_cond, var: var.clone(), next: other_next });
        let head = self.env.clone();
        self.out.push(Vec::new());
        self.block(&f.body)?;
        self.set(&var, next, span)?;
        let nodes = self.out.pop().expect("the nodes of an iteration");
        let carried =
            entry.keys().map(|n| (n.clone(), self.lookup(n).expect("a variable"))).collect();
        self.env = head;
        self.env.truncate(depth);
        self.push(Node::Loop { test: Vec::new(), cond, also, body: nodes, entry, carried, span });
        Ok(())
    }

    // ---- the dictionary ----

    fn args(&mut self, args: impl Iterator<Item = &'a Expr>) -> Res<Vec<Id>> {
        let mut out = Vec::new();
        for a in args {
            out.push(self.expr(a)?);
        }
        Ok(out)
    }

    /// `&b[i]` as an operand of a copy in a body: the buffer and the index.
    fn cell(&mut self, e: &'a Expr) -> Res<(Id, Id)> {
        let span = e.span();
        let inner = match e {
            Expr::Reference(r) if r.mutability.is_none() => &*r.expr,
            _ => return Err(no_rule(span, "an operand of a copy that is not `&buffer[index]`")),
        };
        let Expr::Index(ix) = inner else {
            return Err(no_rule(span, "an operand of a copy that is not `&buffer[index]`"));
        };
        let base = self.expr(&ix.expr)?;
        if !matches!(self.terms.get(base), Term::Buf(_)) {
            return Err(no_rule(span, "an operand of a copy that is not `&buffer[index]`"));
        }
        let i = self.expr(&ix.index)?;
        Ok((base, i))
    }

    /// A shuffle or a sum across lanes of `v`. The device moves 32 bits: of a float, its
    /// bits go and the bits that come are a float.
    fn across_lanes(&mut self, op: &'static str, mut operands: Vec<Id>, span: Span) -> Id {
        if self.side == Side::Body && self.is_float(operands[0]) {
            operands[0] = self.terms.op("float_as_uint", vec![operands[0]]);
            let r = self.event(op, operands, span);
            return self.terms.op("uint_as_float", vec![r]);
        }
        self.event(op, operands, span)
    }

    /// A call of a function or of a method that is not of the dictionary, which a body and an
    /// expansion have alike. Nothing is known of it, so nothing is assumed: it is an event,
    /// in its place among the operations of the device, with the name it is called by and
    /// its operands, and what it gives is the result of that event and of no other. If it is
    /// a method, it may change what it is called on: the variable holds a value of its own
    /// after the call.
    fn foreign(
        &mut self,
        name: &str,
        receiver: Option<&'a Expr>,
        args: Vec<&'a Expr>,
        span: Span,
    ) -> Res<Id> {
        let mut operands = vec![self.terms.mk(Term::Name(name.to_string()))];
        if let Some(r) = receiver {
            operands.push(self.expr(r)?);
        }
        operands.extend(self.args(args.into_iter())?);
        let result = self.event("call", operands, span);
        if let Some(root) = receiver.and_then(root_of) {
            // (a buffer is a shared reference: nothing is done to the variable that holds it)
            if self.lookup(&root).is_some_and(|v| !matches!(self.terms.get(v), Term::Buf(_))) {
                let after = self.terms.op("after", vec![result]);
                self.set(&root, after, span)?;
            }
        }
        Ok(result)
    }

    /// A function called by its name.
    fn call(&mut self, c: &'a verus_syn::ExprCall, span: Span) -> Res<Id> {
        let Some(f) = ident_of(&c.func) else {
            // (a function called by a path, `a::f(..)`: not of the dictionary)
            return match &*c.func {
                Expr::Path(p) if p.qself.is_none() => {
                    let path: String = quote::ToTokens::to_token_stream(&p.path)
                        .to_string()
                        .chars()
                        .filter(|ch| !ch.is_whitespace())
                        .collect();
                    self.foreign(&path, None, c.args.iter().collect(), span)
                }
                _ => Err(no_rule(span, "a call of this")),
            };
        };
        let n = c.args.len();
        // Functions of the model on values. A body and an expansion call them alike.
        if let ("uint_as_float" | "float_as_uint" | "f_to_bf16" | "bf16_to_f", 1) = (f.as_str(), n)
        {
            let v = self.args(c.args.iter())?;
            return Ok(self.terms.op(&f, v));
        }
        // An operation on floats by its name in the model is the operation.
        let operation = match (f.as_str(), n) {
            ("f_add", 2) => Some("+"),
            ("f_sub", 2) => Some("-"),
            ("f_mul", 2) => Some("*"),
            ("f_div", 2) => Some("/"),
            ("f_lt", 2) => Some("<"),
            ("f_max", 2) => Some("max"),
            ("f_exp2", 1) => Some("exp2"),
            ("f_log2", 1) => Some("log2"),
            ("f_sqrt", 1) => Some("sqrt"),
            // (specification: Verus takes nothing in it that runs)
            ("Ghost" | "Tracked", _) => return Ok(self.terms.mk(Term::Ghost)),
            _ => None,
        };
        if let Some(name) = operation {
            let v = self.args(c.args.iter())?;
            return Ok(self.terms.op(name, v));
        }
        match self.side {
            Side::Body => self.primitive(&f, c, span),
            Side::Expansion => self.foreign(&f, None, c.args.iter().collect(), span),
        }
    }

    /// An operation of the device as a body spells it.
    fn primitive(&mut self, f: &str, c: &'a verus_syn::ExprCall, span: Span) -> Res<Id> {
        let n = c.args.len();
        match (f, n) {
            ("thread_idx" | "block_idx" | "block_dim" | "grid_dim", 0) => {
                Ok(self.terms.mk(Term::Name(f.to_string())))
            }
            ("sync_threads", 0) => Ok(self.event("sync_threads", vec![], span)),
            ("sync_warp", 0) => Ok(self.event("sync_warp", vec![], span)),
            ("cp_async_commit", 0) => Ok(self.event("cp_async_commit", vec![], span)),
            ("cp_async_wait", 1) => {
                let v = self.args(c.args.iter())?;
                Ok(self.event("cp_async_wait", v, span))
            }
            ("shfl", 2) | ("shfl_xor", 2) | ("reduce_sum", 1) => {
                let v = self.args(c.args.iter())?;
                let op = match f {
                    "shfl" => "shfl",
                    "shfl_xor" => "shfl_xor",
                    _ => "reduce_sum",
                };
                Ok(self.across_lanes(op, v, span))
            }
            ("mma_bf16", 3) => {
                let v = self.args(c.args.iter())?;
                Ok(self.event("mma_bf16", v, span))
            }
            // A copy: destination cell, source cell, and for a copy that may fill with
            // zeros whether it takes the source. A copy of 16 bytes always says so.
            ("cp_async", 2)
            | ("cp_async16", 2)
            | ("cp_async_zfill", 3)
            | ("cp_async16_zfill", 3) => {
                let (dst, i) = self.cell(&c.args[0])?;
                let (src, j) = self.cell(&c.args[1])?;
                let mut operands = vec![dst, i, src, j];
                let op = match f {
                    "cp_async" => "cp_async",
                    "cp_async_zfill" => "cp_async_zfill",
                    _ => "cp_async16",
                };
                match f {
                    "cp_async" => {}
                    "cp_async16" => operands.push(self.terms.mk(Term::Bool(true))),
                    _ => operands.push(self.expr(&c.args[2])?),
                }
                Ok(self.event(op, operands, span))
            }
            _ => self.foreign(f, None, c.args.iter().collect(), span),
        }
    }

    /// An argument of the kernel, as an expansion takes it: `self.name`.
    fn field(&mut self, member: &Member, span: Span) -> Res<Id> {
        if self.side != Side::Expansion {
            return Err(no_rule(span, "`self`"));
        }
        match member {
            Member::Named(name) => match self.of_kernel(&name.to_string()) {
                Some(v) => Ok(v),
                None => Err(no_rule(span, "a field that is no argument of the kernel")),
            },
            Member::Unnamed(_) => Err(no_rule(span, "this field")),
        }
    }

    fn method(&mut self, m: &'a ExprMethodCall, span: Span) -> Res<Id> {
        let name = m.method.to_string();
        let n = m.args.len();
        let receiver = ident_of(&m.receiver);
        // Methods of numbers, the same in a body and in an expansion.
        // (`max`, `exp2`, `log2`, `sqrt`: of a float in a body, where an expansion calls the model's
        // function of that name; of an integer, an expansion has the method as the body does)
        match (name.as_str(), n) {
            ("wrapping_add" | "wrapping_sub" | "wrapping_mul" | "max", 1) => {
                let r = self.expr(&m.receiver)?;
                let a = self.expr(&m.args[0])?;
                return Ok(self.terms.op(&name, vec![r, a]));
            }
            ("exp2" | "log2" | "sqrt", 0) => {
                let r = self.expr(&m.receiver)?;
                return Ok(self.terms.op(&name, vec![r]));
            }
            _ => {}
        }
        if self.side == Side::Body {
            // (a name of the model is not a name a body calls by)
            if KNOWN_METHODS.contains(&name.as_str()) {
                return Err(no_rule(span, &format!("a call of the method `{}` in a body", name)));
            }
            return self.foreign(&name, Some(&m.receiver), m.args.iter().collect(), span);
        }
        match receiver.as_deref() {
            Some(TH) => self.model_thread(&name, m, span),
            Some("self") => self.helper(&name, m, span),
            _ if KNOWN_METHODS.contains(&name.as_str()) => self.model_buffer(&name, m, span),
            _ => self.foreign(&name, Some(&m.receiver), m.args.iter().collect(), span),
        }
    }

    /// The last argument of a call of the model is the thread.
    fn but_thread(&self, m: &'a ExprMethodCall, span: Span) -> Res<Vec<&'a Expr>> {
        let mut args: Vec<&'a Expr> = m.args.iter().collect();
        match args.pop() {
            Some(last) if ident_of(last).as_deref() == Some(TH) => Ok(args),
            _ => Err(no_rule(span, "a call of the model that does not end with the thread")),
        }
    }

    /// An operation of the model on a buffer.
    fn model_buffer(&mut self, name: &str, m: &'a ExprMethodCall, span: Span) -> Res<Id> {
        let buf = self.expr(&m.receiver)?;
        if !matches!(self.terms.get(buf), Term::Buf(_)) {
            return Err(no_rule(span, &format!("a call of the method `{}` in an expansion", name)));
        }
        let args = self.but_thread(m, span)?;
        let op = match (name, args.len()) {
            ("read", 1) => "read",
            ("write", 2) => "write",
            // (destination index, source buffer, source index, and whether it takes it)
            ("cp_async", 3) => "cp_async",
            ("cp_async_zfill", 4) => "cp_async_zfill",
            ("cp_async16", 4) => "cp_async16",
            _ => return Err(no_rule(span, &format!("a call of `{}` on a buffer", name))),
        };
        let mut operands = vec![buf];
        operands.extend(self.args(args.into_iter())?);
        Ok(self.event(op, operands, span))
    }

    /// An operation of the model on the thread.
    fn model_thread(&mut self, name: &str, m: &'a ExprMethodCall, span: Span) -> Res<Id> {
        let n = m.args.len();
        match (name, n) {
            ("thread_idx" | "block_idx" | "block_dim" | "grid_dim", 0) => {
                Ok(self.terms.mk(Term::Name(name.to_string())))
            }
            // The statement that the block, or the warp, agrees on a condition: its value.
            ("uniform_block" | "uniform_warp", 1) => self.expr(&m.args[0]),
            // A fact about an earlier phase, for the proof: its arguments are specification.
            ("left_phase", _) if m.args.iter().all(is_ghost_arg) => Ok(self.terms.unit()),
            ("sync_threads", 0)
            | ("sync_warp", 0)
            | ("cp_async_commit", 0)
            | ("cp_async_wait", 1)
            | ("shfl", 2)
            | ("shfl_xor", 2)
            | ("reduce_sum", 1)
            | ("mma_bf16", 3) => {
                let op = match name {
                    "sync_threads" => "sync_threads",
                    "sync_warp" => "sync_warp",
                    "cp_async_commit" => "cp_async_commit",
                    "cp_async_wait" => "cp_async_wait",
                    "shfl" => "shfl",
                    "shfl_xor" => "shfl_xor",
                    "reduce_sum" => "reduce_sum",
                    _ => "mma_bf16",
                };
                let v = self.args(m.args.iter())?;
                Ok(self.event(op, v, span))
            }
            _ => Err(no_rule(span, &format!("a call of `{}` on the thread", name))),
        }
    }

    /// A function of the expansion, called as Rust calls it: the arguments by value, in a
    /// scope that holds nothing else.
    fn helper(&mut self, name: &str, m: &'a ExprMethodCall, span: Span) -> Res<Id> {
        let Some(f) = self.helpers.get(name).copied() else {
            return Err(no_rule(
                span,
                &format!("a call of `{}`, which is no function of the expansion", name),
            ));
        };
        if self.depth >= 32 {
            return Err(no_rule(span, "functions of an expansion that call each other this deep"));
        }
        let mut scope = Scope::new();
        let mut args = m.args.iter();
        for input in &f.sig.inputs {
            let FnArgKind::Typed(pt) = &input.kind else {
                continue; // `&self`
            };
            let Some(arg) = args.next() else {
                return Err(no_rule(span, "a call with too few arguments"));
            };
            let param = match &*pt.pat {
                Pat::Ident(p) if p.by_ref.is_none() && p.subpat.is_none() => p.ident.to_string(),
                other => return Err(no_rule(other.span(), "this parameter")),
            };
            if param == TH {
                if ident_of(arg).as_deref() != Some(TH) {
                    return Err(no_rule(arg.span(), "a thread that is not the thread"));
                }
                continue;
            }
            let v = if is_ghost_type(&pt.ty) {
                // (specification: `Ghost(..)`, or a variable that holds one; neither runs)
                if !is_ghost_arg(arg) && ident_of(arg).is_none() {
                    return Err(no_rule(
                        arg.span(),
                        "an argument of specification that is neither `Ghost(..)` nor a variable",
                    ));
                }
                self.terms.mk(Term::Ghost)
            } else {
                self.expr(arg)?
            };
            scope.insert(param, v);
        }
        if args.next().is_some() {
            return Err(no_rule(span, "a call with too many arguments"));
        }
        let caller = std::mem::replace(&mut self.env, vec![scope]);
        self.depth += 1;
        let value = self.function(f);
        self.depth -= 1;
        self.env = caller;
        value
    }

    fn function(&mut self, f: &'a ImplItemFn) -> Res<Id> {
        if block_has_return(&f.block) {
            return Err(no_rule(f.sig.ident.span(), "a `return` in a function of an expansion"));
        }
        self.block(&f.block)
    }
}

// ---- the comparison -------------------------------------------------------------------

struct Compare<'a> {
    terms: &'a Terms,
}

/// A difference: where in the body, and what.
struct Diff {
    span: Span,
    what: String,
}

fn span_of(n: &Node) -> Span {
    match n {
        Node::Event(_, s) => *s,
        Node::If { span, .. } | Node::Loop { span, .. } => *span,
    }
}

/// The number of operations of the device in the nodes, a loop's iteration counted once.
fn operations(nodes: &[Node]) -> usize {
    nodes
        .iter()
        .map(|n| match n {
            Node::Event(..) => 1,
            Node::If { then, els, .. } => operations(then) + operations(els),
            Node::Loop { test, body, .. } => operations(test) + operations(body),
        })
        .sum()
}

impl Compare<'_> {
    fn event(&self, e: &Event) -> String {
        let args: Vec<String> = e.args.iter().map(|a| self.terms.show(*a)).collect();
        format!("{}({})", e.op, args.join(", "))
    }

    fn node(&self, n: &Node) -> String {
        match n {
            Node::Event(e, _) => self.event(e),
            Node::If { cond, .. } => format!("a conditional on {}", self.terms.show(*cond)),
            Node::Loop { cond, .. } => format!("a loop while {}", self.terms.show(*cond)),
        }
    }

    /// `body` and `exp` do the same. `tail`: they are the last a thread does.
    fn same(&self, body: &[Node], exp: &[Node], tail: bool, at: Span) -> Result<(), Diff> {
        for (n, b) in body.iter().enumerate() {
            let Some(e) = exp.get(n) else {
                return Err(Diff {
                    span: span_of(b),
                    what: format!(
                        "the body does {} here, and the expansion does nothing more",
                        self.node(b)
                    ),
                });
            };
            let last = n + 1 == body.len();
            match (b, e) {
                (Node::Event(x, span), Node::Event(y, _)) => {
                    if x != y {
                        return Err(Diff {
                            span: *span,
                            what: format!(
                                "the body does {}, the expansion {}",
                                self.event(x),
                                self.event(y)
                            ),
                        });
                    }
                }
                (
                    Node::If { cond: c1, then: t1, els: e1, ends: ends1, span },
                    Node::If { cond: c2, then: t2, els: e2, ends: ends2, .. },
                ) => {
                    if c1 != c2 {
                        return Err(Diff {
                            span: *span,
                            what: format!(
                                "the body branches on {}, the expansion on {}",
                                self.terms.show(*c1),
                                self.terms.show(*c2)
                            ),
                        });
                    }
                    // Where a thread may leave in the body, the branches are all that is
                    // left to do. The expansion has to end with its conditional as well.
                    let ends = *ends1 || *ends2;
                    if ends && !(tail && last && n + 1 == exp.len()) {
                        return Err(Diff {
                            span: *span,
                            what: "a thread may leave the kernel in this conditional, and what follows it is not inside its branches on both sides".to_string(),
                        });
                    }
                    if *ends2 && !*ends1 {
                        return Err(Diff {
                            span: *span,
                            what: "a thread may leave the kernel in the expansion where it does not in the body".to_string(),
                        });
                    }
                    self.same(t1, t2, tail && last, *span)?;
                    self.same(e1, e2, tail && last, *span)?;
                }
                (
                    Node::Loop { test: q1, cond: c1, also, body: b1, entry: n1, carried: k1, span },
                    Node::Loop { test: q2, cond: c2, body: b2, entry: n2, carried: k2, .. },
                ) => {
                    self.same(q1, q2, false, *span)?;
                    // (the other way to say a `for` loop, if that is the one the expansion has)
                    let also = also.as_ref().filter(|a| c1 != c2 && a.cond == *c2);
                    if c1 != c2 && also.is_none() {
                        return Err(Diff {
                            span: *span,
                            what: format!(
                                "the body loops while {}, the expansion while {}",
                                self.terms.show(*c1),
                                self.terms.show(*c2)
                            ),
                        });
                    }
                    self.same(b1, b2, false, *span)?;
                    for (which, m1, m2) in
                        [("before the loop", n1, n2), ("after an iteration", k1, k2)]
                    {
                        for (name, v1) in m1 {
                            let v1 = match also {
                                Some(a) if which == "after an iteration" && a.var == *name => {
                                    &a.next
                                }
                                _ => v1,
                            };
                            match m2.get(name) {
                                Some(v2) if v1 == v2 => {}
                                Some(v2) => {
                                    return Err(Diff {
                                        span: *span,
                                        what: format!(
                                            "{} `{}` is {} in the body and {} in the expansion",
                                            which,
                                            name,
                                            self.terms.show(*v1),
                                            self.terms.show(*v2)
                                        ),
                                    });
                                }
                                None => {
                                    return Err(Diff {
                                        span: *span,
                                        what: format!(
                                            "the loop of the body assigns `{}`, the loop of the expansion does not",
                                            name
                                        ),
                                    });
                                }
                            }
                        }
                        // (a variable of the expansion's own is nothing the body could read)
                        if let Some(name) =
                            m2.keys().find(|n| !m1.contains_key(*n) && !n.contains("__"))
                        {
                            return Err(Diff {
                                span: *span,
                                what: format!(
                                    "the loop of the expansion assigns `{}`, the loop of the body does not",
                                    name
                                ),
                            });
                        }
                    }
                }
                (b, e) => {
                    return Err(Diff {
                        span: span_of(b),
                        what: format!(
                            "the body does {}, the expansion {}",
                            self.node(b),
                            self.node(e)
                        ),
                    });
                }
            }
        }
        if let Some(extra) = exp.get(body.len()) {
            return Err(Diff {
                span: at,
                what: format!(
                    "the expansion does {}, and the body does nothing more here",
                    self.node(extra)
                ),
            });
        }
        Ok(())
    }
}

/// A conditional without an event in either branch is nothing a thread does.
fn pruned(nodes: Vec<Node>) -> Vec<Node> {
    let mut out = Vec::new();
    for n in nodes {
        match n {
            Node::If { cond, then, els, ends, span } => {
                let (then, els) = (pruned(then), pruned(els));
                if !(then.is_empty() && els.is_empty()) {
                    out.push(Node::If { cond, then, els, ends, span });
                }
            }
            Node::Loop { test, cond, also, body, entry, carried, span } => out.push(Node::Loop {
                test: pruned(test),
                cond,
                also,
                body: pruned(body),
                entry,
                carried,
                span,
            }),
            e => out.push(e),
        }
    }
    out
}

/// The executable functions of the expansion of `kernel`: `body`, and the functions it is
/// cut into.
fn functions<'a>(
    kernel: &Kernel,
    items: &'a [Item],
) -> (Option<&'a ImplItemFn>, HashMap<String, &'a ImplItemFn>) {
    let mut body = None;
    let mut helpers = HashMap::new();
    for item in items {
        let Item::Impl(i) = item else {
            continue;
        };
        let of_kernel = match &*i.self_ty {
            Type::Path(p) => p.path.segments.last().is_some_and(|s| s.ident == kernel.name),
            _ => false,
        };
        if !of_kernel {
            continue;
        }
        let is_kernel_trait = i
            .trait_
            .as_ref()
            .is_some_and(|(_, path, _)| path.segments.last().is_some_and(|s| s.ident == "Kernel"));
        for it in &i.items {
            let ImplItem::Fn(f) = it else {
                continue;
            };
            if !matches!(f.sig.mode, FnMode::Default | FnMode::Exec(_)) {
                continue;
            }
            if is_kernel_trait && f.sig.ident == "body" {
                body = Some(f);
            } else if i.trait_.is_none() {
                helpers.insert(f.sig.ident.to_string(), f);
            }
        }
    }
    (body, helpers)
}

/// Does the executable code of the expansion (`items`) do what the body of `kernel` says?
/// If so: the number of operations of the device that were compared.
pub fn check(kernel: &Kernel, items: &[Item]) -> Result<usize, Vec<Error>> {
    let mut terms = Terms::default();
    let said = {
        let mut run = Run::new(Side::Body, kernel, &mut terms);
        run.seq(&kernel.body.stmts, &None).map_err(|e| {
            vec![Error::unsupported(
                e.span,
                Missing::Unchecked,
                &format!(
                    "{}. The expansion of a kernel is compared with its body (erasure check), and the comparison has no rule for this",
                    e.msg
                ),
            )]
        })?;
        pruned(run.out.pop().expect("the nodes of the body"))
    };
    let (Some(body), helpers) = functions(kernel, items) else {
        return Err(vec![Error::new(
            kernel.name.span(),
            "internal error (erasure check): the expansion has no `body`",
        )]);
    };
    let done = {
        let mut run = Run::new(Side::Expansion, kernel, &mut terms);
        run.helpers = helpers;
        // (an error here is about generated code: it is reported at the kernel)
        match run.function(body) {
            Ok(_) => pruned(run.out.pop().expect("the nodes of the expansion")),
            Err(e) => {
                return Err(vec![Error::new(
                    kernel.name.span(),
                    format!(
                        "internal error (erasure check): the comparison of the expansion of this kernel with its body has no rule for {}, which is in the expansion. This is a defect of the kernel syntax, not of the kernel",
                        e.msg
                    ),
                )]);
            }
        }
    };
    match (Compare { terms: &terms }).same(&said, &done, true, kernel.name.span()) {
        Ok(()) => Ok(operations(&said)),
        Err(d) => Err(vec![Error::new(
            d.span,
            format!(
                "internal error (erasure check): the expansion of this kernel does not do what its body says: {}. This is a defect of the kernel syntax, not of the kernel",
                d.what
            ),
        )]),
    }
}

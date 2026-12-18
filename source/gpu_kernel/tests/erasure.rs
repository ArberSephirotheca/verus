//! The erasure check, tried on expansions that are wrong.
//!
//! `erase::check` says that the executable code of an expansion does what the body of the
//! kernel says. A check that says yes to everything would pass every case of the suite as
//! well, so this test asks the other question: is a wrong expansion seen? For every kernel of
//! the suite (`gpu/tests/kernels/items.txt`) it takes the expansion, changes one thing in its
//! executable code, in every place where that can be done, and runs the check on the result.
//! The changes are the mistakes a rewriting of a body can make: another number, another
//! operator, operands exchanged or used twice, another variable, a statement left out or
//! done twice, the branches of a conditional exchanged, an assignment that is not made,
//! another operation of the device.
//!
//! A changed expansion that the check accepts is not always a defect of the check: a change
//! to a value that no operation of the device depends on, an exchange of two variables that
//! hold the same value, or an assignment made twice leaves what the kernel does as it was.
//! To tell these from a change the check failed to see, the test has a judge that shares
//! nothing with the check: it *runs* the expansion (`Machine`), on numbers, loop by loop,
//! and lists the operations of the device it performs with their operands. A changed
//! expansion that the check accepts has to run as the unchanged one does, on every launch
//! that is tried. One that does not is a difference the check did not see, and fails the
//! test.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use verus_gpu_kernel::kernel::Kernel;
use verus_gpu_kernel::{Items, erase, expand_items, parse_items, preprocess};
use verus_syn::visit_mut::{self, VisitMut};
use verus_syn::{
    BinOp, Block, Expr, ExprMethodCall, FnArgKind, FnMode, ImplItem, ImplItemFn, Index, Item, Lit,
    LitFloat, LitInt, Local, Member, Pat, Stmt, Type, UnOp,
};

fn text<T: quote::ToTokens>(t: &T) -> String {
    t.to_token_stream().to_string()
}

fn ident_of(e: &Expr) -> Option<String> {
    match e {
        Expr::Path(p) if p.qself.is_none() => p.path.get_ident().map(|i| i.to_string()),
        Expr::Paren(p) => ident_of(&p.expr),
        _ => None,
    }
}

/// Specification, which Verus erases: no change is made in it.
fn is_ghost(e: &Expr) -> bool {
    match e {
        Expr::Assert(_) | Expr::Assume(_) | Expr::AssertForall(_) | Expr::RevealHide(_) => true,
        Expr::Unary(u) => matches!(u.op, UnOp::Proof(_)),
        Expr::Call(c) => matches!(ident_of(&c.func).as_deref(), Some("Ghost" | "Tracked")),
        _ => false,
    }
}

/// `th__.left_phase(Ghost(..), ..)`: a fact about an earlier phase, for the proof. The model
/// takes the thread as it is (`&self`) and specification: it does nothing to what runs, so
/// it may be left out or stated twice.
fn is_fact(e: &Expr) -> bool {
    matches!(e, Expr::MethodCall(m) if m.method == "left_phase" && m.args.iter().all(is_ghost))
}

fn is_ghost_type(ty: &Type) -> bool {
    match ty {
        Type::Path(p) => {
            p.path.segments.last().is_some_and(|s| s.ident == "Ghost" || s.ident == "Tracked")
        }
        _ => false,
    }
}

/// The kinds of change.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Kind {
    /// A literal is another value.
    Literal,
    /// An operator, or a function on floats, is another one.
    Operator,
    /// Two operands of a call are exchanged.
    Exchanged,
    /// An operand of a call is another operand of the same call.
    Reused,
    /// A variable is another variable that is in scope.
    Variable,
    /// A statement is left out.
    LeftOut,
    /// A statement is done twice.
    Twice,
    /// The branches of a conditional are exchanged, or its condition is negated.
    Branches,
    /// The value of an assignment is computed and not assigned.
    NotAssigned,
    /// An operation of the device is another operation.
    Operation,
    /// Another part of a tuple is taken.
    Part,
}

struct Change {
    /// The place to change, counted in the order of the visit. `usize::MAX`: count only.
    target: usize,
    seen: usize,
    done: Option<(Kind, String)>,
    /// The executable variables in scope, innermost scope last.
    scopes: Vec<Vec<String>>,
    /// The variables of specification (of type `Ghost<..>`): nothing of them runs.
    ghosts: Vec<String>,
}

impl Change {
    fn new(target: usize, params: Vec<String>, ghosts: Vec<String>) -> Change {
        Change { target, seen: 0, done: None, scopes: vec![params], ghosts }
    }

    /// Is this the place to change?
    fn here(&mut self) -> bool {
        let hit = self.done.is_none() && self.seen == self.target;
        self.seen += 1;
        hit
    }

    fn did(&mut self, kind: Kind, from: String, to: String) {
        self.done = Some((kind, format!("{}  =>  {}", from, to)));
    }

    fn declare(&mut self, pat: &Pat) {
        match pat {
            Pat::Ident(p) => self.scopes.last_mut().expect("a scope").push(p.ident.to_string()),
            Pat::Type(t) => self.declare(&t.pat),
            Pat::Paren(p) => self.declare(&p.pat),
            Pat::Tuple(t) => t.elems.iter().for_each(|p| self.declare(p)),
            _ => {}
        }
    }

    /// The variable declared last that is not `name`.
    fn another(&self, name: &str) -> Option<String> {
        self.scopes.iter().flatten().rev().find(|n| n.as_str() != name).cloned()
    }

    fn in_scope(&self, name: &str) -> bool {
        self.scopes.iter().flatten().any(|n| n == name)
    }

    /// The operands of a call that are values of the kernel: not the thread, not
    /// specification.
    fn operands(
        &self,
        args: &verus_syn::punctuated::Punctuated<Expr, verus_syn::Token![,]>,
    ) -> Vec<usize> {
        args.iter()
            .enumerate()
            .filter(|(_, a)| match ident_of(a) {
                Some(name) => name != "th__" && !self.ghosts.contains(&name),
                None => !is_ghost(a),
            })
            .map(|(n, _)| n)
            .collect()
    }

    fn call_operands(
        &mut self,
        args: &mut verus_syn::punctuated::Punctuated<Expr, verus_syn::Token![,]>,
    ) {
        let at = self.operands(args);
        for w in at.windows(2) {
            if args[w[0]] != args[w[1]] && self.here() {
                let (a, b) = (text(&args[w[0]]), text(&args[w[1]]));
                let (x, y) = (args[w[0]].clone(), args[w[1]].clone());
                args[w[0]] = y;
                args[w[1]] = x;
                self.did(Kind::Exchanged, format!("({}, {})", a, b), format!("({}, {})", b, a));
                return;
            }
        }
        for (k, n) in at.iter().enumerate() {
            let from = at[(k + 1) % at.len()];
            if args[*n] != args[from] && self.here() {
                let (a, b) = (text(&args[*n]), text(&args[from]));
                args[*n] = args[from].clone();
                self.did(Kind::Reused, a, b);
                return;
            }
        }
    }
}

fn other_operator(op: &BinOp) -> Option<BinOp> {
    Some(match op {
        BinOp::Add(_) => BinOp::Sub(Default::default()),
        BinOp::Sub(_) => BinOp::Add(Default::default()),
        BinOp::Mul(_) => BinOp::Add(Default::default()),
        BinOp::Div(_) => BinOp::Mul(Default::default()),
        BinOp::Rem(_) => BinOp::Div(Default::default()),
        BinOp::BitXor(_) => BinOp::BitAnd(Default::default()),
        BinOp::BitAnd(_) => BinOp::BitOr(Default::default()),
        BinOp::BitOr(_) => BinOp::BitAnd(Default::default()),
        BinOp::Shl(_) => BinOp::Shr(Default::default()),
        BinOp::Shr(_) => BinOp::Shl(Default::default()),
        BinOp::Eq(_) => BinOp::Ne(Default::default()),
        BinOp::Ne(_) => BinOp::Eq(Default::default()),
        BinOp::Lt(_) => BinOp::Le(Default::default()),
        BinOp::Le(_) => BinOp::Lt(Default::default()),
        BinOp::Gt(_) => BinOp::Ge(Default::default()),
        BinOp::Ge(_) => BinOp::Gt(Default::default()),
        BinOp::And(_) => BinOp::Or(Default::default()),
        BinOp::Or(_) => BinOp::And(Default::default()),
        BinOp::AddAssign(_) => BinOp::SubAssign(Default::default()),
        BinOp::SubAssign(_) => BinOp::AddAssign(Default::default()),
        BinOp::MulAssign(_) => BinOp::AddAssign(Default::default()),
        _ => return None,
    })
}

/// Another function of the model on values, of the same number of operands.
fn other_function(name: &str) -> Option<&'static str> {
    Some(match name {
        "f_add" => "f_sub",
        "f_sub" => "f_add",
        "f_mul" => "f_add",
        "f_div" => "f_mul",
        "f_max" => "f_add",
        "f_exp2" => "f_log2",
        "f_log2" => "f_exp2",
        "f_sqrt" => "f_exp2",
        "f_to_bf16" => "float_as_uint",
        "bf16_to_f" => "uint_as_float",
        "float_as_uint" => "f_to_bf16",
        "uint_as_float" => "bf16_to_f",
        _ => return None,
    })
}

/// Another operation of the device, of the same number of operands.
fn other_operation(name: &str) -> Option<&'static str> {
    Some(match name {
        "sync_threads" => "sync_warp",
        "sync_warp" => "sync_threads",
        "shfl" => "shfl_xor",
        "shfl_xor" => "shfl",
        "cp_async16" => "cp_async_zfill",
        "cp_async_zfill" => "cp_async16",
        "wrapping_add" => "wrapping_mul",
        "wrapping_sub" => "wrapping_add",
        "wrapping_mul" => "wrapping_add",
        _ => return None,
    })
}

impl VisitMut for Change {
    fn visit_block_mut(&mut self, b: &mut Block) {
        self.scopes.push(Vec::new());
        let mut n = 0;
        while n < b.stmts.len() {
            if self.done.is_some() {
                break;
            }
            let last = n + 1 == b.stmts.len();
            if let Stmt::Expr(e, semi) = &b.stmts[n] {
                // (the last expression of a block may be its value: it stays)
                if !is_ghost(e) && !is_fact(e) && !(last && semi.is_none()) {
                    if self.here() {
                        let gone = b.stmts.remove(n);
                        self.did(Kind::LeftOut, text(&gone), String::new());
                        break;
                    }
                    if self.here() {
                        let again = b.stmts[n].clone();
                        self.did(Kind::Twice, text(&again), "(twice)".to_string());
                        b.stmts.insert(n, again);
                        break;
                    }
                }
            }
            self.visit_stmt_mut(&mut b.stmts[n]);
            n += 1;
        }
        self.scopes.pop();
    }

    fn visit_local_mut(&mut self, l: &mut Local) {
        if let Pat::Type(t) = &l.pat {
            if is_ghost_type(&t.ty) {
                if let Pat::Ident(p) = &*t.pat {
                    self.ghosts.push(p.ident.to_string());
                }
                return;
            }
        }
        if l.ghost.is_some() || l.tracked.is_some() {
            return;
        }
        if let Some(init) = &mut l.init {
            self.visit_expr_mut(&mut init.expr);
        }
        self.declare(&l.pat);
    }

    fn visit_expr_mut(&mut self, e: &mut Expr) {
        if self.done.is_some() || is_ghost(e) {
            return;
        }
        match e {
            Expr::Lit(l) => {
                let from = text(l);
                let to = match &l.lit {
                    Lit::Int(i) => {
                        let n: u128 = i.base10_parse().expect("a number");
                        Some(Lit::Int(LitInt::new(&format!("{}{}", n + 1, i.suffix()), i.span())))
                    }
                    Lit::Float(f) => {
                        let x: f64 = f.base10_parse().expect("a number");
                        Some(Lit::Float(LitFloat::new(
                            &format!("{:?}{}", x + 1.0, f.suffix()),
                            f.span(),
                        )))
                    }
                    Lit::Bool(b) => {
                        let mut b = b.clone();
                        b.value = !b.value;
                        Some(Lit::Bool(b))
                    }
                    _ => None,
                };
                if let Some(to) = to {
                    if self.here() {
                        l.lit = to;
                        self.did(Kind::Literal, from, text(l));
                    }
                }
                return;
            }
            Expr::Binary(b) => {
                if let Some(op) = other_operator(&b.op) {
                    if self.here() {
                        let from = text(b);
                        b.op = op;
                        self.did(Kind::Operator, from, text(b));
                        return;
                    }
                }
            }
            Expr::Unary(u) if matches!(u.op, UnOp::Not(_)) => {
                if self.here() {
                    let from = text(u);
                    let inner = (*u.expr).clone();
                    self.did(Kind::Operator, from, text(&inner));
                    *e = inner;
                    return;
                }
            }
            Expr::Path(_) => {
                if let Some(name) = ident_of(e) {
                    if self.in_scope(&name) && !self.ghosts.contains(&name) {
                        if let Some(other) = self.another(&name) {
                            if self.here() {
                                *e = verus_syn::parse_str(&other).expect("a name");
                                self.did(Kind::Variable, name, other);
                            }
                        }
                    }
                }
                return;
            }
            Expr::Field(f) => {
                if let Member::Unnamed(ix) = &f.member {
                    if self.here() {
                        let from = text(f);
                        let n = if ix.index == 0 { 1 } else { ix.index - 1 };
                        f.member = Member::Unnamed(Index { index: n, span: ix.span });
                        self.did(Kind::Part, from, text(f));
                        return;
                    }
                }
                // (`self.x` is an argument of the kernel, not a variable)
                if ident_of(&f.base).as_deref() == Some("self") {
                    return;
                }
            }
            Expr::Assign(a) => {
                if self.here() {
                    let from = text(a);
                    let right = (*a.right).clone();
                    self.did(Kind::NotAssigned, from, text(&right));
                    *e = right;
                    return;
                }
            }
            Expr::If(i) => {
                if self.here() {
                    let from = format!("if {} ..", text(&i.cond));
                    match &mut i.else_branch {
                        Some((_, other)) if matches!(&**other, Expr::Block(_)) => {
                            let Expr::Block(b) = &mut **other else { unreachable!() };
                            std::mem::swap(&mut i.then_branch, &mut b.block);
                            self.did(Kind::Branches, from, "(branches exchanged)".to_string());
                        }
                        _ => {
                            let cond = text(&i.cond);
                            *i.cond =
                                verus_syn::parse_str(&format!("!({})", cond)).expect("a condition");
                            self.did(Kind::Branches, from, format!("if !({}) ..", cond));
                        }
                    }
                    return;
                }
            }
            Expr::Call(c) => {
                if let Some(to) = ident_of(&c.func).as_deref().and_then(other_function) {
                    if self.here() {
                        let from = text(&c.func);
                        *c.func = verus_syn::parse_str(to).expect("a name");
                        self.did(Kind::Operator, from, to.to_string());
                        return;
                    }
                }
                self.call_operands(&mut c.args);
                // (the name of the function is not a variable)
                for a in c.args.iter_mut() {
                    self.visit_expr_mut(a);
                }
                return;
            }
            Expr::MethodCall(m) => {
                if let Some(to) = other_operation(&m.method.to_string()) {
                    if self.here() {
                        let from = m.method.to_string();
                        m.method = verus_syn::Ident::new(to, m.method.span());
                        self.did(Kind::Operation, from, to.to_string());
                        return;
                    }
                }
                self.call_operands(&mut m.args);
            }
            Expr::While(w) => {
                // (its clauses are specification)
                self.visit_expr_mut(&mut w.cond);
                self.visit_block_mut(&mut w.body);
                return;
            }
            _ => {}
        }
        if self.done.is_none() {
            visit_mut::visit_expr_mut(self, e);
        }
    }
}

/// The names of the functions that the code calls on `self`.
fn called(b: &Block) -> Vec<String> {
    struct Calls(Vec<String>);
    impl<'ast> verus_syn::visit::Visit<'ast> for Calls {
        fn visit_expr_method_call(&mut self, m: &'ast verus_syn::ExprMethodCall) {
            if ident_of(&m.receiver).as_deref() == Some("self") {
                self.0.push(m.method.to_string());
            }
            verus_syn::visit::visit_expr_method_call(self, m);
        }
    }
    let mut c = Calls(Vec::new());
    verus_syn::visit::Visit::visit_block(&mut c, b);
    c.0
}

// ---- the check's reading of Rust ----------------------------------------------------------
//
// The check reads a body and an expansion with one interpreter. A mistake in how that
// interpreter reads Rust would be made on both sides alike, and no changed expansion would
// show it. Each test below therefore states the fact about Rust first, in Rust, where the
// compiler of this test decides it; then a kernel in which the fact matters, an expansion
// that respects it, which the check has to accept, and one that does not, which it has to
// refuse.

/// The check, on a kernel `k` given as text and on an expansion of it: the statements of its
/// `body`, and the other functions of the kernel's impl.
fn checked(source: &str, body: &str, functions: &str) -> Result<usize, String> {
    let items = verus_items(&format!("verus! {{ {} }}", source));
    let kernel =
        parse_items(&items).into_iter().next().expect("a kernel").map_err(|e| e[0].msg.clone())?;
    let expansion = format!(
        "impl Kernel for k {{ fn body(&self, th__: &mut Thread<Self>) {{ {} }} }} impl k {{ {} }}",
        body, functions
    );
    let file = verus_syn::parse_file(&expansion).expect("the expansion parses");
    erase::check(&kernel, &file.items).map_err(|e| e[0].msg.clone())
}

fn same(source: &str, body: &str) -> bool {
    let r = checked(source, body, "");
    r.as_ref().is_ok_and(|operations| *operations > 0) || panic!("{:?}", r)
}

fn different(source: &str, body: &str) -> bool {
    let r = checked(source, body, "");
    r.as_ref().is_err_and(|m| m.contains("does not do what its body says")) || panic!("{:?}", r)
}

#[test]
#[allow(unused_assignments)]
fn the_value_of_a_store_is_computed_before_its_index() {
    let mut cells = [0u32; 4];
    let mut x = 1usize;
    cells[x] = {
        x = 2;
        7
    };
    assert_eq!((cells, x), ([0, 0, 7, 0], 2));

    let k = "kernel fn k(y: &Buf) { let mut x = 1; y[x] = { x = 2; 7 }; }";
    assert!(same(
        k,
        "let y = self.y; let mut x = 1;
         { let val__0 = { x = 2; 7 }; let idx__0 = x; y.write(idx__0, val__0, th__); };"
    ));
    assert!(different(
        k,
        "let y = self.y; let mut x = 1;
         { let idx__0 = x; let val__0 = { x = 2; 7 }; y.write(idx__0, val__0, th__); };"
    ));
}

#[test]
#[allow(unused_assignments)]
fn a_compound_assignment_reads_its_place_after_its_right_side() {
    let mut x = 1u32;
    x += {
        x = 2;
        3
    };
    assert_eq!(x, 5);
    let mut z = 1u32;
    z = z + {
        z = 2;
        3
    };
    assert_eq!(z, 4);

    let k = "kernel fn k(y: &Buf) { let mut x = 1; x += { x = 2; 3 }; y[thread_idx()] = x; }";
    let store =
        "{ let val__0 = x; let idx__0 = th__.thread_idx(); y.write(idx__0, val__0, th__); };";
    assert!(same(
        k,
        &format!(
            "let y = self.y; let mut x = 1; {{ let r = {{ x = 2; 3 }}; x = x + r; }} {}",
            store
        )
    ));
    assert!(different(
        k,
        &format!("let y = self.y; let mut x = 1; x = x + {{ x = 2; 3 }}; {}", store)
    ));
}

#[test]
fn a_variable_of_an_else_block_ends_with_the_block() {
    let i = 0u32;
    if i == 1 {
    } else {
        let i = 9u32;
        let _ = i;
    }
    assert_eq!(i, 0);

    let k = "kernel fn k(y: &Buf) {
                 let i = 0;
                 if thread_idx() == 0 { return; } else { let i = thread_idx(); }
                 y[i] = 1;
             }";
    let store = "{ let val__0 = 1; let idx__0 = i; y.write(idx__0, val__0, th__); };";
    assert!(same(
        k,
        &format!(
            "let y = self.y; let i = 0;
             if th__.thread_idx() == 0 {{}} else {{ {{ let i = th__.thread_idx(); }} {} }}",
            store
        )
    ));
    assert!(different(
        k,
        &format!(
            "let y = self.y; let i = 0; if th__.thread_idx() == 0 {{}} else {{ let i = th__.thread_idx(); {} }}",
            store
        )
    ));
}

#[test]
fn a_thread_that_returns_does_nothing_more() {
    fn thread(t: u32, did: &mut Vec<u32>) {
        if t == 0 {
            did.push(1);
        } else {
            return;
        }
        did.push(2);
    }
    let (mut first, mut other) = (Vec::new(), Vec::new());
    thread(0, &mut first);
    thread(1, &mut other);
    assert_eq!((first, other), (vec![1, 2], vec![]));

    let k = "kernel fn k(y: &Buf) {
                 if thread_idx() == 0 { y[0] = 1; } else { return; }
                 y[thread_idx()] = 2;
             }";
    let one = "{ let val__0 = 1; let idx__0 = 0; y.write(idx__0, val__0, th__); };";
    let two = "{ let val__1 = 2; let idx__1 = th__.thread_idx(); y.write(idx__1, val__1, th__); };";
    assert!(same(
        k,
        &format!("let y = self.y; if th__.thread_idx() == 0 {{ {} {} }} else {{}}", one, two)
    ));
    assert!(different(
        k,
        &format!("let y = self.y; if th__.thread_idx() == 0 {{ {} }} else {{}} {}", one, two)
    ));
}

#[test]
fn a_for_loop_is_the_while_loop_an_expansion_writes() {
    for lo in 0u32..7 {
        for hi in 0u32..9 {
            let no_less = if hi < lo { lo } else { hi };
            for step in 1u32..5 {
                // The bound as written, or made no less than the start: one loop.
                let said: Vec<u32> = (lo..hi).step_by(step as usize).collect();
                for bound in [hi, no_less] {
                    let (mut v, mut done) = (lo, Vec::new());
                    while v < bound {
                        done.push(v);
                        if bound - v <= step {
                            v = bound;
                        } else {
                            v = v + step;
                        }
                    }
                    assert_eq!(said, done, "{}..{} by {}", lo, hi, step);
                }
            }
            let said: Vec<u32> = (lo..hi).collect();
            for bound in [hi, no_less] {
                let (mut v, mut done) = (lo, Vec::new());
                while v < bound {
                    done.push(v);
                    v = v + 1;
                }
                assert_eq!(said, done, "{}..{}", lo, hi);
            }
        }
    }

    let k = "kernel fn k(y: &Buf, lo: u32, n: u32, s: u32) { for i in (lo..n).step_by(s) { y[i] = 1; } }";
    let head = "let y = self.y; let lo = self.lo; let n = self.n; let s = self.s;
                let i__lo = lo; let i__hi = { let h__ = n; if h__ < i__lo { i__lo } else { h__ } }; let i__step = s;
                let mut i = i__lo;";
    let store = "{ let val__0 = 1; let idx__0 = i; y.write(idx__0, val__0, th__); };";
    let next = "if i__hi - i <= i__step { i = i__hi; } else { i = i + i__step; }";
    assert!(same(k, &format!("{} while i < i__hi {{ {{ {} }} {} }}", head, store, next)));
    // (the bound as written)
    let plain = head.replace("{ let h__ = n; if h__ < i__lo { i__lo } else { h__ } }", "n");
    assert!(
        plain != head
            && same(k, &format!("{} while i < i__hi {{ {{ {} }} {} }}", plain, store, next))
    );
    // (one bound in the condition and the other in the step is neither)
    let mixed = next.replace("i__hi", "n");
    assert!(different(k, &format!("{} while i < i__hi {{ {{ {} }} {} }}", head, store, mixed)));
    assert!(different(k, &format!("{} while i <= i__hi {{ {{ {} }} {} }}", head, store, next)));
    assert!(different(k, &format!("{} while i < i__hi {{ {{ {} }} i = i + 1; }}", head, store)));
    // (the variable moves after the body of the iteration, not before it)
    assert!(different(k, &format!("{} while i < i__hi {{ {} {{ {} }} }}", head, next, store)));

    let k = "kernel fn k(y: &Buf, lo: u32, n: u32) { for i in lo..n { y[i] = 1; } }";
    let head = "let y = self.y; let lo = self.lo; let n = self.n; let i__lo = lo;";
    let rest = format!("let mut i = i__lo; while i < i__hi {{ {{ {} }} i = i + 1; }}", store);
    assert!(same(k, &format!("{} let i__hi = n; {}", head, rest)));
    assert!(same(
        k,
        &format!(
            "{} let i__hi = {{ let h__ = n; if h__ < i__lo {{ i__lo }} else {{ h__ }} }}; {}",
            head, rest
        )
    ));
    assert!(different(k, &format!("{} let i__hi = n + 1; {}", head, rest)));
}

#[test]
fn the_right_side_of_a_lazy_operator_runs_only_if_the_left_one_does_not_decide() {
    let mut loads = 0;
    let mut load = || {
        loads += 1;
        0u32
    };
    let _ = false && load() == 0;
    let _ = true || load() == 0;
    assert_eq!(loads, 0);

    let k = "kernel fn k(x: &Buf, y: &Buf, n: u32) {
                 if thread_idx() < n && x[thread_idx()] == 0 { y[thread_idx()] = 1; }
             }";
    let head = "let x = self.x; let y = self.y; let n = self.n;";
    let load = "({ let idx__0 = th__.thread_idx(); x.read(idx__0, th__) })";
    let store =
        "{ let val__1 = 1; let idx__1 = th__.thread_idx(); y.write(idx__1, val__1, th__); };";
    assert!(same(
        k,
        &format!("{} if th__.thread_idx() < n && {} == 0 {{ {} }}", head, load, store)
    ));
    assert!(different(
        k,
        &format!(
            "{} let loaded = {}; if th__.thread_idx() < n && loaded == 0 {{ {} }}",
            head, load, store
        )
    ));
}

#[test]
fn a_function_takes_its_arguments_by_value() {
    fn stretch(acc: u32) -> u32 {
        let mut acc = acc;
        acc = acc + 1;
        acc
    }
    let acc = 0;
    stretch(acc);
    assert_eq!((acc, stretch(acc)), (0, 1));

    let k = "kernel fn k(x: &Buf, y: &Buf, n: u32) {
                 let mut acc = 0;
                 for r in 0..n { acc = acc + x[r]; }
                 y[thread_idx()] = acc;
             }";
    let stretch = "fn stretch_0(&self, th__: &mut Thread<Self>, r: u32, acc: u32) -> u32 {
                       let x = self.x;
                       let mut acc = acc;
                       acc = acc + ({ let idx__0 = r; x.read(idx__0, th__) });
                       acc
                   }";
    let body = |call: &str| {
        format!(
            "let x = self.x; let y = self.y; let n = self.n; let mut acc = 0;
             {{ let r__lo = 0; let r__hi = n; let mut r = r__lo; while r < r__hi {{ {{ {} }} r = r + 1; }} }}
             {{ let val__1 = acc; let idx__1 = th__.thread_idx(); y.write(idx__1, val__1, th__); }};",
            call
        )
    };
    assert_eq!(checked(k, &body("acc = self.stretch_0(th__, r, acc);"), stretch), Ok(2));
    let dropped = checked(k, &body("self.stretch_0(th__, r, acc);"), stretch);
    assert!(
        dropped.as_ref().is_err_and(|m| m.contains("does not do what its body says")),
        "{:?}",
        dropped
    );
}

/// The operands of `|` may be exchanged (an expansion does so for a pair of 16-bit elements);
/// the order in which they are computed may not.
#[test]
fn the_operands_of_a_bitwise_operator_are_computed_in_order() {
    for (a, b) in [(0u32, 0u32), (0x1234, 0xffff_0000), (7, 9), (u32::MAX, 1)] {
        assert_eq!((a | b, a & b, a ^ b), (b | a, b & a, b ^ a));
    }

    let k = "kernel fn k(x: &Buf, y: &Buf) { y[thread_idx()] = (x[1] << 16) | x[0]; }";
    let store = |value: &str| {
        format!(
            "let x = self.x; let y = self.y; {{ let val__0 = {}; let idx__0 = th__.thread_idx(); y.write(idx__0, val__0, th__); }};",
            value
        )
    };
    let load = |n: u32| format!("({{ let idx__{} = {}; x.read(idx__{}, th__) }})", n + 1, n, n + 1);
    assert!(same(
        k,
        &store(&format!(
            "({{ let first__0 = {}; let second__0 = {}; second__0 | (first__0 << 16) }})",
            load(1),
            load(0)
        ))
    ));
    // the load of `x[0]` before the load of `x[1]`
    assert!(different(
        k,
        &store(&format!(
            "({{ let second__0 = {}; let first__0 = {}; second__0 | (first__0 << 16) }})",
            load(0),
            load(1)
        ))
    ));
    // (`<<` is not an operator whose operands may be exchanged)
    assert!(different(k, &store(&format!("(16 << {}) | {}", load(1), load(0)))));
}

/// A function that is not of the dictionary may do anything, and may give another result
/// each time it is called: its calls are compared one by one, in their places.
#[test]
fn a_call_of_an_unknown_function_is_an_event_in_its_place() {
    use std::cell::Cell;
    let calls = Cell::new(0u32);
    let next = |_: u32| {
        calls.set(calls.get() + 1);
        calls.get()
    };
    assert_ne!(next(7), next(7));
    let mut a = [1u32, 2];
    let first = a[0];
    a.reverse();
    assert_ne!(first, a[0]);

    let k = "kernel fn k(y: &Buf, n: u32) { let v = pick(thread_idx(), n); y[v] = pick(thread_idx(), n); }";
    let head = "let y = self.y; let n = self.n;";
    let store = |value: &str| {
        format!("{{ let val__0 = {}; let idx__0 = v; y.write(idx__0, val__0, th__); }};", value)
    };
    let call = "pick(th__.thread_idx(), n)";
    assert!(same(k, &format!("{} let v = {}; {}", head, call, store(call))));
    // one call for two
    assert!(different(k, &format!("{} let v = {}; {}", head, call, store("v"))));
    // other operands
    assert!(different(k, &format!("{} let v = pick(n, th__.thread_idx()); {}", head, store(call))));
    // another function
    assert!(different(k, &format!("{} let v = pack(th__.thread_idx(), n); {}", head, store(call))));
    // the second call after the store's index was taken is the same; after the store it is not
    assert!(different(
        k,
        &format!(
            "{} let v = {}; {{ let idx__0 = v; y.write(idx__0, 0, th__); }}; let w = {};",
            head, call, call
        )
    ));

    // A method may change what it is called on.
    let k = "kernel fn k(y: &Buf) { let mut a = [1, 2]; a.reverse(); y[a[0]] = 1; }";
    let store = |index: &str| {
        format!("{{ let val__0 = 1; let idx__0 = {}; y.write(idx__0, val__0, th__); }};", index)
    };
    assert!(same(
        k,
        &format!("let y = self.y; let mut a = [1, 2]; a.reverse(); {}", store("a[0]"))
    ));
    assert!(different(
        k,
        &format!(
            "let y = self.y; let mut a = [1, 2]; let first = a[0]; a.reverse(); {}",
            store("first")
        )
    ));
    // ... in a loop as well: what the variable holds at the head of an iteration is not what
    // it held before the loop.
    let k = "kernel fn k(y: &Buf, n: u32) { let mut a = [1, 2]; for i in 0..n { a.reverse(); y[a[0]] = 1; } }";
    let lap = |index: &str| {
        format!(
            "let y = self.y; let n = self.n; let mut a = [1, 2]; let first = a[0];
             {{ let i__lo = 0; let i__hi = n; let mut i = i__lo;
                while i < i__hi {{ {{ a.reverse(); {} }} i = i + 1; }} }}",
            store(index)
        )
    };
    assert!(same(k, &lap("a[0]")));
    assert!(different(k, &lap("first")));
}

/// What the check cannot read it refuses: a kernel is checked or rejected.
#[test]
fn what_has_no_rule_is_refused() {
    let no_rule = |r: Result<usize, String>| {
        r.as_ref().is_err_and(|m| m.contains("has no rule")) || panic!("{:?}", r)
    };
    // In a body: under the name of a capability.
    let in_body = checked(
        "kernel fn k(y: &Buf) { let v = match thread_idx() { 0 => 1, _ => 2 }; y[v] = 1; }",
        "let y = self.y;",
        "",
    );
    assert!(
        in_body.as_ref().is_err_and(|m| m.contains("(capability `unchecked`)")),
        "{:?}",
        in_body
    );
    assert!(no_rule(in_body));
    // (what is done through a `&mut` would be done to a variable)
    assert!(no_rule(checked(
        "kernel fn k(y: &Buf) { let mut v = 1; bump(&mut v); y[v] = 1; }",
        "let y = self.y; let mut v = 1; bump(&mut v); { let val__0 = 1; let idx__0 = v; y.write(idx__0, val__0, th__); };",
        ""
    )));
    // In an expansion: a variable of specification whose value is made by code that runs.
    assert!(no_rule(checked(
        "kernel fn k(y: &Buf) { y[0] = 1; }",
        "let y = self.y;
         let g: Ghost<int> = { y.write(1, 1, th__); Ghost(0) };
         { let val__0 = 1; let idx__0 = 0; y.write(idx__0, val__0, th__); };",
        ""
    )));
}

// ---- running an expansion ---------------------------------------------------------------

/// A value when an expansion runs.
#[derive(Clone, PartialEq, Debug)]
enum V {
    I(u64),
    /// A float, by its bits.
    F(u32),
    B(bool),
    Unit,
    /// Specification: nothing of it exists when the kernel runs.
    Ghost,
    Buf(String),
    /// An array or a tuple.
    Seq(Vec<V>),
}

/// Why a run ends before the end of the body.
type Stop = String;

/// A construct the machine cannot run. No expansion of the suite may meet it.
const NO_RULE: &str = "the machine has no rule for";

/// A value of a kind that the code cannot take there, or a name that is not declared: the
/// changed expansion is not Rust that compiles. (A change is made without knowing the types.
/// The erasure check does not look at types either: the expansion is typed by rustc.)
const NOT_RUST: &str = "not Rust that compiles:";

fn not_rust(what: String) -> Stop {
    format!("{} {}", NOT_RUST, what)
}

fn mix(a: u64, b: u64) -> u64 {
    let mut x = a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 29)
}

fn mix_str(seed: u64, s: &str) -> u64 {
    s.bytes().fold(seed, |h, c| mix(h, c as u64))
}

/// One thread of one launch, run on the executable code of an expansion. Memory, the
/// arguments of the kernel and the results of the operations that involve other threads are
/// numbers made from `seed`: the same for every expansion that is run with it.
struct Machine<'a> {
    kernel: &'a Kernel,
    functions: HashMap<String, &'a ImplItemFn>,
    env: Vec<HashMap<String, V>>,
    memory: HashMap<(String, u64), u64>,
    /// The operations of the device so far, with their operands.
    trace: Vec<String>,
    seed: u64,
    rounds: usize,
}

type Value = Result<V, Stop>;

fn float(x: f32) -> V {
    V::F(x.to_bits())
}

impl<'a> Machine<'a> {
    fn operation(&mut self, name: &str, operands: &[V]) -> u64 {
        let line = format!("{}{:?}", name, operands);
        let h = mix_str(mix(self.seed, self.trace.len() as u64), &line);
        self.trace.push(line);
        h
    }

    fn lookup(&self, name: &str) -> Option<&V> {
        self.env.iter().rev().find_map(|s| s.get(name))
    }

    fn set(&mut self, name: &str, v: V) -> Result<(), Stop> {
        for scope in self.env.iter_mut().rev() {
            if let Some(slot) = scope.get_mut(name) {
                *slot = v;
                return Ok(());
            }
        }
        Err(not_rust(format!("`{}` is not a variable", name)))
    }

    fn bind(&mut self, pat: &Pat, v: V) -> Result<(), Stop> {
        match pat {
            Pat::Ident(p) => {
                self.env.last_mut().expect("a scope").insert(p.ident.to_string(), v);
                Ok(())
            }
            Pat::Wild(_) => Ok(()),
            Pat::Type(t) => self.bind(&t.pat, v),
            Pat::Paren(p) => self.bind(&p.pat, v),
            Pat::Tuple(t) => match v {
                V::Seq(parts) if parts.len() == t.elems.len() => {
                    for (p, part) in t.elems.iter().zip(parts) {
                        self.bind(p, part)?;
                    }
                    Ok(())
                }
                _ => Err(not_rust("not a tuple of this size".to_string())),
            },
            _ => Err(format!("{} this pattern", NO_RULE)),
        }
    }

    fn block(&mut self, b: &'a Block) -> Value {
        let depth = self.env.len();
        self.env.push(HashMap::new());
        let mut value = V::Unit;
        for (n, stmt) in b.stmts.iter().enumerate() {
            match stmt {
                Stmt::Local(l) => {
                    if l.ghost.is_some() || l.tracked.is_some() {
                        continue;
                    }
                    let v = match (&l.pat, &l.init) {
                        (Pat::Type(t), _) if is_ghost_type(&t.ty) => V::Ghost,
                        (_, Some(init)) => self.expr(&init.expr)?,
                        (_, None) => V::Unit,
                    };
                    self.bind(&l.pat, v)?;
                }
                Stmt::Expr(e, semi) => {
                    let v = self.expr(e)?;
                    if semi.is_none() && n + 1 == b.stmts.len() {
                        value = v;
                    }
                }
                _ => return Err(format!("{} this statement", NO_RULE)),
            }
        }
        self.env.truncate(depth);
        Ok(value)
    }

    fn int(&mut self, e: &'a Expr) -> Result<u64, Stop> {
        match self.expr(e)? {
            V::I(n) => Ok(n),
            other => Err(not_rust(format!("{:?} where a number is needed", other))),
        }
    }

    fn truth(&mut self, e: &'a Expr) -> Result<bool, Stop> {
        match self.expr(e)? {
            V::B(b) => Ok(b),
            other => Err(not_rust(format!("{:?} where a condition is needed", other))),
        }
    }

    fn operator(op: &str, l: V, r: V) -> Value {
        Ok(match (l, r) {
            (V::I(a), V::I(b)) => match op {
                "+" => V::I(a.wrapping_add(b)),
                "-" => V::I(a.wrapping_sub(b)),
                "*" => V::I(a.wrapping_mul(b)),
                "/" | "%" if b == 0 => return Err("a division by zero".to_string()),
                "/" => V::I(a / b),
                "%" => V::I(a % b),
                "^" => V::I(a ^ b),
                "&" => V::I(a & b),
                "|" => V::I(a | b),
                "<<" | ">>" if b >= 64 => return Err("a shift that is too long".to_string()),
                "<<" => V::I(a << b),
                ">>" => V::I(a >> b),
                "==" => V::B(a == b),
                "!=" => V::B(a != b),
                "<" => V::B(a < b),
                "<=" => V::B(a <= b),
                ">" => V::B(a > b),
                ">=" => V::B(a >= b),
                _ => return Err(format!("{} the operator {} on numbers", NO_RULE, op)),
            },
            (V::F(a), V::F(b)) => {
                let (x, y) = (f32::from_bits(a), f32::from_bits(b));
                match op {
                    "+" => float(x + y),
                    "-" => float(x - y),
                    "*" => float(x * y),
                    "/" => float(x / y),
                    "==" => V::B(x == y),
                    "!=" => V::B(x != y),
                    "<" => V::B(x < y),
                    "<=" => V::B(x <= y),
                    ">" => V::B(x > y),
                    ">=" => V::B(x >= y),
                    _ => return Err(format!("{} the operator {} on floats", NO_RULE, op)),
                }
            }
            (V::B(a), V::B(b)) => match op {
                "==" => V::B(a == b),
                "!=" => V::B(a != b),
                "&" => V::B(a & b),
                "|" => V::B(a | b),
                "^" => V::B(a ^ b),
                _ => return Err(format!("{} the operator {} on conditions", NO_RULE, op)),
            },
            (l, r) => return Err(not_rust(format!("{:?} {} {:?}", l, op, r))),
        })
    }

    fn name_of(op: &BinOp) -> Option<(&'static str, bool)> {
        Some(match op {
            BinOp::Add(_) => ("+", false),
            BinOp::Sub(_) => ("-", false),
            BinOp::Mul(_) => ("*", false),
            BinOp::Div(_) => ("/", false),
            BinOp::Rem(_) => ("%", false),
            BinOp::BitXor(_) => ("^", false),
            BinOp::BitAnd(_) => ("&", false),
            BinOp::BitOr(_) => ("|", false),
            BinOp::Shl(_) => ("<<", false),
            BinOp::Shr(_) => (">>", false),
            BinOp::Eq(_) => ("==", false),
            BinOp::Ne(_) => ("!=", false),
            BinOp::Lt(_) => ("<", false),
            BinOp::Le(_) => ("<=", false),
            BinOp::Gt(_) => (">", false),
            BinOp::Ge(_) => (">=", false),
            BinOp::AddAssign(_) => ("+", true),
            BinOp::SubAssign(_) => ("-", true),
            BinOp::MulAssign(_) => ("*", true),
            BinOp::DivAssign(_) => ("/", true),
            BinOp::RemAssign(_) => ("%", true),
            BinOp::BitXorAssign(_) => ("^", true),
            BinOp::BitAndAssign(_) => ("&", true),
            BinOp::BitOrAssign(_) => ("|", true),
            BinOp::ShlAssign(_) => ("<<", true),
            BinOp::ShrAssign(_) => (">>", true),
            _ => return None,
        })
    }

    /// `place = v`, or `place op= v`: the value has been computed, the place is found now.
    fn assign(&mut self, place: &'a Expr, v: V, op: Option<&str>) -> Result<(), Stop> {
        match place {
            Expr::Paren(p) => self.assign(&p.expr, v, op),
            Expr::Path(_) => {
                let name = ident_of(place).ok_or_else(|| format!("{} this place", NO_RULE))?;
                let new = match op {
                    None => v,
                    Some(op) => {
                        let old = self
                            .lookup(&name)
                            .cloned()
                            .ok_or_else(|| not_rust(format!("`{}` is not a variable", name)))?;
                        Machine::operator(op, old, v)?
                    }
                };
                self.set(&name, new)
            }
            Expr::Index(ix) => {
                let name = ident_of(&ix.expr).ok_or_else(|| format!("{} this place", NO_RULE))?;
                let k = self.int(&ix.index)? as usize;
                let Some(V::Seq(mut parts)) = self.lookup(&name).cloned() else {
                    return Err(not_rust(format!("`{}` is not an array", name)));
                };
                if k >= parts.len() {
                    return Err("an index outside of an array".to_string());
                }
                parts[k] = match op {
                    None => v,
                    Some(op) => Machine::operator(op, parts[k].clone(), v)?,
                };
                self.set(&name, V::Seq(parts))
            }
            _ => Err(format!("{} this place", NO_RULE)),
        }
    }

    fn expr(&mut self, e: &'a Expr) -> Value {
        if is_ghost(e) {
            return Ok(if matches!(e, Expr::Call(_)) { V::Ghost } else { V::Unit });
        }
        match e {
            Expr::Paren(p) => self.expr(&p.expr),
            Expr::Group(g) => self.expr(&g.expr),
            Expr::Lit(l) => match &l.lit {
                Lit::Int(i) => {
                    Ok(V::I(i.base10_parse().map_err(|_| "a number too large".to_string())?))
                }
                Lit::Float(f) => Ok(float(f.base10_parse().map_err(|_| "a float".to_string())?)),
                Lit::Bool(b) => Ok(V::B(b.value)),
                _ => Err(format!("{} this literal", NO_RULE)),
            },
            Expr::Path(p) => match ident_of(e) {
                Some(name) => self
                    .lookup(&name)
                    .cloned()
                    .ok_or_else(|| not_rust(format!("`{}` is not a variable", name))),
                None if text(&p.path).replace(' ', "") == "u32::MAX" => Ok(V::I(u32::MAX as u64)),
                None => Err(format!("{} the path {}", NO_RULE, text(p))),
            },
            Expr::Field(f) => {
                if ident_of(&f.base).as_deref() == Some("self") {
                    let Member::Named(name) = &f.member else {
                        return Err(format!("{} this field", NO_RULE));
                    };
                    let name = name.to_string();
                    if self.kernel.is_buffer(&name) {
                        return Ok(V::Buf(name));
                    }
                    let Some(param) = self.kernel.params.iter().find(|p| p.name == name.as_str())
                    else {
                        return Err(not_rust(format!("`{}` is no argument of the kernel", name)));
                    };
                    let n = mix_str(self.seed, &name) % 9;
                    let is = |ty: &str| matches!(&param.ty, Type::Path(t) if t.path.is_ident(ty));
                    return Ok(if is("f32") {
                        float(n as f32 - 3.5)
                    } else if is("bool") {
                        V::B(n % 2 == 1)
                    } else {
                        V::I(n)
                    });
                }
                match (self.expr(&f.base)?, &f.member) {
                    (V::Seq(parts), Member::Unnamed(ix)) if (ix.index as usize) < parts.len() => {
                        Ok(parts[ix.index as usize].clone())
                    }
                    (other, _) => Err(not_rust(format!("a part of {:?}", other))),
                }
            }
            Expr::Unary(u) => match (&u.op, self.expr(&u.expr)?) {
                (UnOp::Not(_), V::B(b)) => Ok(V::B(!b)),
                (UnOp::Not(_), V::I(n)) => Ok(V::I(!n)),
                (UnOp::Neg(_), V::F(x)) => Ok(float(-f32::from_bits(x))),
                (_, v) => Err(not_rust(format!("an operator on {:?}", v))),
            },
            Expr::Binary(b) => {
                if matches!(b.op, BinOp::And(_) | BinOp::Or(_)) {
                    let l = self.truth(&b.left)?;
                    return Ok(V::B(if l == matches!(b.op, BinOp::And(_)) {
                        self.truth(&b.right)?
                    } else {
                        l
                    }));
                }
                let Some((op, assigns)) = Machine::name_of(&b.op) else {
                    return Err(format!("{} this operator", NO_RULE));
                };
                if assigns {
                    // (on numbers: the right side first, then the place is read)
                    let v = self.expr(&b.right)?;
                    self.assign(&b.left, v, Some(op))?;
                    return Ok(V::Unit);
                }
                let l = self.expr(&b.left)?;
                let r = self.expr(&b.right)?;
                Machine::operator(op, l, r)
            }
            Expr::Assign(a) => {
                let v = self.expr(&a.right)?;
                self.assign(&a.left, v, None)?;
                Ok(V::Unit)
            }
            Expr::Index(ix) => {
                let base = self.expr(&ix.expr)?;
                let k = self.int(&ix.index)? as usize;
                match base {
                    V::Seq(parts) if k < parts.len() => Ok(parts[k].clone()),
                    V::Seq(_) => Err("an index outside of an array".to_string()),
                    other => Err(not_rust(format!("element {} of {:?}", k, other))),
                }
            }
            Expr::Array(a) => {
                let mut parts = Vec::new();
                for x in &a.elems {
                    parts.push(self.expr(x)?);
                }
                Ok(V::Seq(parts))
            }
            Expr::Tuple(t) => {
                let mut parts = Vec::new();
                for x in &t.elems {
                    parts.push(self.expr(x)?);
                }
                Ok(if parts.is_empty() { V::Unit } else { V::Seq(parts) })
            }
            Expr::Block(b) => self.block(&b.block),
            Expr::If(i) => {
                if self.truth(&i.cond)? {
                    self.block(&i.then_branch)
                } else {
                    match &i.else_branch {
                        Some((_, other)) => self.expr(other),
                        None => Ok(V::Unit),
                    }
                }
            }
            Expr::While(w) => {
                while self.truth(&w.cond)? {
                    self.rounds += 1;
                    if self.rounds > 300 {
                        return Err("a loop that does not end".to_string());
                    }
                    self.block(&w.body)?;
                }
                Ok(V::Unit)
            }
            Expr::Call(c) => {
                let f = ident_of(&c.func).ok_or_else(|| format!("{} this call", NO_RULE))?;
                let mut v = Vec::new();
                for a in &c.args {
                    v.push(self.expr(a)?);
                }
                Ok(match (f.as_str(), v.as_slice()) {
                    ("f_add", [V::F(a), V::F(b)]) => float(f32::from_bits(*a) + f32::from_bits(*b)),
                    ("f_sub", [V::F(a), V::F(b)]) => float(f32::from_bits(*a) - f32::from_bits(*b)),
                    ("f_mul", [V::F(a), V::F(b)]) => float(f32::from_bits(*a) * f32::from_bits(*b)),
                    ("f_div", [V::F(a), V::F(b)]) => float(f32::from_bits(*a) / f32::from_bits(*b)),
                    ("f_max", [V::F(a), V::F(b)]) => {
                        float(f32::from_bits(*a).max(f32::from_bits(*b)))
                    }
                    ("f_lt", [V::F(a), V::F(b)]) => V::B(f32::from_bits(*a) < f32::from_bits(*b)),
                    ("f_exp2", [V::F(a)]) => float(f32::from_bits(*a).exp2()),
                    ("f_log2", [V::F(a)]) => float(f32::from_bits(*a).log2()),
                    ("f_sqrt", [V::F(a)]) => float(f32::from_bits(*a).sqrt()),
                    ("uint_as_float", [V::I(n)]) => V::F(*n as u32),
                    ("float_as_uint", [V::F(x)]) => V::I(*x as u64),
                    ("f_to_bf16", [V::F(x)]) => V::I((*x >> 16) as u64),
                    ("bf16_to_f", [V::I(n)]) => V::F((*n as u32) << 16),
                    (f, v) => return Err(format!("{} the call {}{:?}", NO_RULE, f, v)),
                })
            }
            Expr::MethodCall(m) => self.method(m),
            _ => Err(format!("{} this form of expression", NO_RULE)),
        }
    }

    fn method(&mut self, m: &'a ExprMethodCall) -> Value {
        let name = m.method.to_string();
        match ident_of(&m.receiver).as_deref() {
            Some("th__") => {
                match name.as_str() {
                    "thread_idx" => return Ok(V::I(mix(self.seed, 1) % 32)),
                    "block_dim" => return Ok(V::I(32)),
                    "grid_dim" => return Ok(V::I(1 + mix(self.seed, 2) % 3)),
                    "block_idx" => {
                        return Ok(V::I(mix(self.seed, 3) % (1 + mix(self.seed, 2) % 3)));
                    }
                    "uniform_block" | "uniform_warp" if m.args.len() == 1 => {
                        return self.expr(&m.args[0]);
                    }
                    "left_phase" => return Ok(V::Unit),
                    _ => {}
                }
                let mut v = Vec::new();
                for a in &m.args {
                    v.push(self.expr(a)?);
                }
                let h = self.operation(&name, &v);
                Ok(match name.as_str() {
                    "sync_threads" | "sync_warp" | "cp_async_commit" | "cp_async_wait" => V::Unit,
                    "shfl" | "shfl_xor" | "reduce_sum" => V::I(h % 11),
                    "mma_bf16" => {
                        V::Seq((0..4).map(|k| float(((h >> (8 * k)) % 7) as f32)).collect())
                    }
                    _ => return Err(format!("{} the operation {}", NO_RULE, name)),
                })
            }
            Some("self") => {
                let f = *self
                    .functions
                    .get(&name)
                    .ok_or_else(|| not_rust(format!("no function `{}`", name)))?;
                let mut scope = HashMap::new();
                let mut args = m.args.iter();
                for input in &f.sig.inputs {
                    let FnArgKind::Typed(pt) = &input.kind else { continue };
                    let Pat::Ident(p) = &*pt.pat else {
                        return Err(format!("{} this parameter", NO_RULE));
                    };
                    let arg =
                        args.next().ok_or_else(|| not_rust("too few arguments".to_string()))?;
                    if p.ident == "th__" {
                        continue;
                    }
                    let v = if is_ghost_type(&pt.ty) { V::Ghost } else { self.expr(arg)? };
                    scope.insert(p.ident.to_string(), v);
                }
                if self.env.len() > 40 {
                    return Err("calls that are too deep".to_string());
                }
                let caller = std::mem::replace(&mut self.env, vec![scope]);
                let value = self.block(&f.block);
                self.env = caller;
                value
            }
            _ => {
                let receiver = self.expr(&m.receiver)?;
                let mut v = vec![receiver.clone()];
                for a in &m.args {
                    if ident_of(a).as_deref() != Some("th__") {
                        v.push(self.expr(a)?);
                    }
                }
                match (&receiver, name.as_str(), &v[1..]) {
                    (V::I(a), "wrapping_add", [V::I(b)]) => {
                        Ok(V::I((*a as u32).wrapping_add(*b as u32) as u64))
                    }
                    (V::I(a), "wrapping_sub", [V::I(b)]) => {
                        Ok(V::I((*a as u32).wrapping_sub(*b as u32) as u64))
                    }
                    (V::I(a), "wrapping_mul", [V::I(b)]) => {
                        Ok(V::I((*a as u32).wrapping_mul(*b as u32) as u64))
                    }
                    (V::Buf(b), "read", [V::I(i)]) => {
                        self.operation("read", &v);
                        let held = self.memory.get(&(b.clone(), *i)).copied();
                        Ok(V::I(held.unwrap_or_else(|| mix_str(mix(self.seed, *i), b) % 11)))
                    }
                    (V::Buf(b), "write", [V::I(i), V::I(x)]) => {
                        self.operation("write", &v);
                        self.memory.insert((b.clone(), *i), *x);
                        Ok(V::Unit)
                    }
                    (V::Buf(_), "cp_async" | "cp_async_zfill" | "cp_async16", _) => {
                        self.operation(&name, &v);
                        Ok(V::Unit)
                    }
                    _ => Err(format!("{} the call of `{}` with {:?}", NO_RULE, name, v)),
                }
            }
        }
    }
}

/// What one thread does when the executable code (`items`, as `executable` gives it) runs
/// in the launch that `seed` makes: the operations of the device in order, and at the end
/// why it stopped, if it did not reach the end of the body.
fn run(kernel: &Kernel, items: &[Item], seed: u64) -> Vec<String> {
    let mut functions = HashMap::new();
    for item in items {
        let Item::Impl(i) = item else { continue };
        for it in &i.items {
            if let ImplItem::Fn(f) = it {
                functions.insert(f.sig.ident.to_string(), f);
            }
        }
    }
    let body = *functions.get("body").expect("a body");
    let mut m = Machine {
        kernel,
        functions,
        env: vec![HashMap::new()],
        memory: HashMap::new(),
        trace: Vec::new(),
        seed,
        rounds: 0,
    };
    if let Err(stop) = m.block(&body.block) {
        m.trace.push(format!("stops: {}", stop));
    }
    m.trace
}

/// The launches a changed expansion is run in.
const LAUNCHES: u64 = 6;

/// The impls of the expansion that belong to the kernel, with the executable code of the
/// kernel only: `body`, and the functions it is cut into. (The other executable function of
/// an expansion is `launch`, which is the host's call of the model's launch with a contract:
/// Verus checks it against that contract, and it is no part of what a thread does.)
fn executable(kernel: &Kernel, items: &[Item]) -> Vec<Item> {
    let mut reached = vec!["body".to_string()];
    let mut n = 0;
    while n < reached.len() {
        for item in items {
            let Item::Impl(i) = item else { continue };
            for it in &i.items {
                let ImplItem::Fn(f) = it else { continue };
                if f.sig.ident == reached[n].as_str() {
                    for name in called(&f.block) {
                        if !reached.contains(&name) {
                            reached.push(name);
                        }
                    }
                }
            }
        }
        n += 1;
    }
    let mut out = Vec::new();
    for item in items {
        let Item::Impl(i) = item else { continue };
        let of_kernel = match &*i.self_ty {
            Type::Path(p) => p.path.segments.last().is_some_and(|s| s.ident == kernel.name),
            _ => false,
        };
        if !of_kernel {
            continue;
        }
        let mut i = i.clone();
        i.items.retain(|it| {
            matches!(it, ImplItem::Fn(f) if matches!(f.sig.mode, FnMode::Default | FnMode::Exec(_))
                && reached.contains(&f.sig.ident.to_string()))
        });
        if !i.items.is_empty() {
            out.push(Item::Impl(i));
        }
    }
    out
}

/// The change number `target` in the executable functions, or only their count.
fn change(items: &mut [Item], target: usize) -> (usize, Option<(Kind, String)>) {
    let mut seen = 0;
    for item in items.iter_mut() {
        let Item::Impl(i) = item else { continue };
        for it in i.items.iter_mut() {
            let ImplItem::Fn(f) = it else { continue };
            let (mut params, mut ghosts) = (Vec::new(), Vec::new());
            for a in &f.sig.inputs {
                let FnArgKind::Typed(pt) = &a.kind else { continue };
                let Pat::Ident(p) = &*pt.pat else { continue };
                if is_ghost_type(&pt.ty) {
                    ghosts.push(p.ident.to_string());
                } else if p.ident != "th__" {
                    params.push(p.ident.to_string());
                }
            }
            let mut c = Change::new(
                if target >= seen { target - seen } else { usize::MAX },
                params,
                ghosts,
            );
            c.visit_block_mut(&mut f.block);
            seen += c.seen;
            if c.done.is_some() {
                return (seen, c.done);
            }
        }
    }
    (seen, None)
}

fn verus_items(src: &str) -> Vec<Item> {
    let file = verus_syn::parse_file(src).expect("the case parses");
    let mut out = Vec::new();
    for item in file.items {
        if let Item::Macro(m) = item {
            if m.mac.path.is_ident("verus") {
                let items = verus_syn::parse2::<Items>(preprocess(m.mac.tokens.clone()))
                    .expect("its items parse");
                out.extend(items.0);
            }
        }
    }
    out
}

/// A changed expansion that the check accepted.
struct Accepted {
    case: String,
    kernel: String,
    kind: Kind,
    what: String,
    ran: Ran,
}

/// How a changed expansion runs, next to the unchanged one.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ran {
    /// As the unchanged one, in every launch that was tried.
    TheSame,
    /// It does other operations, or the same with other operands, in some launch.
    Differently,
    /// It is not Rust that compiles (`NOT_RUST`), or the machine cannot run it (`NO_RULE`):
    /// nothing is known of it.
    NotAtAll,
}

/// Per kind of change: how many there were, how many the check saw as a difference, how
/// many of those also ran differently, and how many it refused to read.
type Counts = BTreeMap<Kind, [usize; 4]>;

#[derive(Default)]
struct Swept {
    counts: Counts,
    accepted: Vec<Accepted>,
    kernels: usize,
    /// Operations of the device performed by the unchanged expansions, in all launches.
    operations: usize,
    /// Runs of an unchanged expansion that the machine could not run to its end.
    no_rule: Vec<String>,
}

/// Every change in every expansion of the cases, or of the whole suite.
fn sweep(only: Option<&[&str]>) -> Swept {
    let suite = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../gpu/tests/kernels");
    let list = std::fs::read_to_string(suite.join("items.txt")).expect("the list of cases");
    let cases: Vec<&str> = list
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| l.split_whitespace().nth(2))
        .filter(|c| only.is_none_or(|only| only.contains(c)))
        .collect();
    assert!(
        only.is_none_or(|only| only.len() == cases.len()),
        "a case that the suite does not have"
    );
    let next = std::sync::atomic::AtomicUsize::new(0);
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let parts: Vec<Swept> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                s.spawn(|| {
                    let mut part = Swept::default();
                    loop {
                        let n = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(case) = cases.get(n) else { break };
                        sweep_case(&suite, case, &mut part);
                    }
                    part
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("a worker")).collect()
    });
    let mut all = Swept::default();
    for part in parts {
        for (kind, c) in part.counts {
            let slot = all.counts.entry(kind).or_insert([0; 4]);
            for k in 0..4 {
                slot[k] += c[k];
            }
        }
        all.accepted.extend(part.accepted);
        all.kernels += part.kernels;
        all.operations += part.operations;
        all.no_rule.extend(part.no_rule);
    }
    all.accepted.sort_by(|a, b| {
        (&a.case, &a.kernel, a.kind, &a.what).cmp(&(&b.case, &b.kernel, b.kind, &b.what))
    });
    all
}

fn sweep_case(suite: &std::path::Path, case: &str, out: &mut Swept) {
    {
        let src = std::fs::read_to_string(suite.join(case)).expect("the case");
        let items = verus_items(&src);
        let (expanded, errors) = expand_items(items.clone());
        if !errors.is_empty() {
            return; // (a kernel the syntax rejects has no expansion)
        }
        for kernel in parse_items(&items).into_iter().flatten() {
            let exec = executable(&kernel, &expanded);
            assert!(erase::check(&kernel, &exec).is_ok(), "{}: the expansion as it is", case);
            out.kernels += 1;
            let unchanged: Vec<Vec<String>> =
                (0..LAUNCHES).map(|seed| run(&kernel, &exec, seed)).collect();
            for trace in &unchanged {
                out.operations += trace.len();
                if let Some(line) =
                    trace.iter().find(|l| l.contains(NO_RULE) || l.contains(NOT_RUST))
                {
                    out.no_rule.push(format!("{} {}: {}", case, kernel.name, line));
                }
            }
            let (sites, _) = change(&mut exec.clone(), usize::MAX);
            for target in 0..sites {
                let mut changed = exec.clone();
                let (_, done) = change(&mut changed, target);
                let (kind, what) = done.expect("a change at every place that was counted");
                let mut ran = Ran::TheSame;
                for seed in 0..LAUNCHES {
                    let trace = run(&kernel, &changed, seed);
                    if trace.last().is_some_and(|l| l.contains(NOT_RUST) || l.contains(NO_RULE)) {
                        ran = Ran::NotAtAll;
                        break;
                    }
                    if trace != unchanged[seed as usize] {
                        ran = Ran::Differently;
                    }
                }
                let slot = out.counts.entry(kind).or_insert([0; 4]);
                slot[0] += 1;
                match erase::check(&kernel, &changed) {
                    Err(errors)
                        if errors
                            .iter()
                            .any(|e| e.msg.contains("does not do what its body says")) =>
                    {
                        slot[1] += 1;
                        slot[2] += (ran == Ran::Differently) as usize;
                    }
                    Err(_) => slot[3] += 1,
                    Ok(_) => out.accepted.push(Accepted {
                        case: case.to_string(),
                        kernel: kernel.name.to_string(),
                        kind,
                        what,
                        ran,
                    }),
                }
            }
        }
    }
}

/// The sweep, and what has to hold of it. `kernels`: the least number of kernels it reads.
fn every_change_is_seen_or_changes_nothing(only: Option<&[&str]>, kernels: usize) {
    let swept = sweep(only);
    let mut total = [0usize; 4];
    for (kind, c) in &swept.counts {
        eprintln!(
            "{:12} {:6} changes: {:6} seen as a difference ({:6} of them run differently), {:5} refused",
            format!("{:?}", kind),
            c[0],
            c[1],
            c[2],
            c[3]
        );
        for k in 0..4 {
            total[k] += c[k];
        }
    }
    let count = |ran: Ran| swept.accepted.iter().filter(|a| a.ran == ran).count();
    eprintln!(
        "{} kernels, {} operations run; {} changes: {} seen as a difference ({} of them run differently), {} refused, \
         {} accepted: {} run the same, {} are not Rust that compiles, {} run differently",
        swept.kernels,
        swept.operations,
        total[0],
        total[1],
        total[2],
        total[3],
        swept.accepted.len(),
        count(Ran::TheSame),
        count(Ran::NotAtAll),
        count(Ran::Differently)
    );
    for a in &swept.accepted {
        match a.ran {
            Ran::Differently => {
                eprintln!("NOT SEEN {} {} {:?}: {}", a.case, a.kernel, a.kind, a.what)
            }
            _ if std::env::var_os("ERASURE_ACCEPTED").is_some() => {
                let how = if a.ran == Ran::TheSame { "runs the same" } else { "not Rust" };
                eprintln!("ACCEPTED ({}) {} {} {:?}: {}", how, a.case, a.kernel, a.kind, a.what)
            }
            _ => {}
        }
    }
    assert!(swept.kernels >= kernels, "the cases were read");
    assert!(
        swept.no_rule.is_empty(),
        "the machine cannot run an expansion of the suite: {:?}",
        swept.no_rule
    );
    // The judge has to be one: of the changes the check sees, most run differently on the
    // machine as well. (Not all: the check also refuses a change that leaves every run as
    // it was, such as `<` for `<=` where the two sides are never equal.)
    assert!(
        swept.operations >= 20 * swept.kernels && 5 * total[2] >= 4 * total[1],
        "the machine tells changes apart"
    );
    assert_eq!(
        count(Ran::Differently),
        0,
        "changes that run differently were accepted by the erasure check"
    );
}

/// A few small cases, of the shapes an expansion takes: an early exit with an `else`, a loop
/// with a step, a loop whose bounds are loaded, a float shuffle in a loop, copies in nested
/// loops with their function, a body in pieces, an iteration in a function of its own, a
/// multiply-accumulate.
#[test]
fn a_changed_expansion_is_seen() {
    let cases = [
        "block/early_exit_else.rs",
        "stride/strided_ownership.rs",
        "loads/csr_row_sum.rs",
        "floats/rounds_max.rs",
        "copies/fetch_nested_same_group.rs",
        "copies/fetch_loop_no_wait.rs",
        "copies/tile_sum_lanes.rs",
        "tensor/short_warp.rs",
    ];
    every_change_is_seen_or_changes_nothing(Some(&cases), cases.len());
}

/// The same for every case of the suite. It takes minutes without `--release`: the step
/// `erasure` of `gpu/x` runs it.
#[test]
#[ignore]
fn a_changed_expansion_is_seen_in_every_case() {
    every_change_is_seen_or_changes_nothing(None, 200);
}

//! The kernel printed as CUDA C (`gpu-kernel emit-cuda`): the *twin* that the original
//! faial-subgroup is run on, so that its verdict and its protocol can be compared with the
//! port's (`gpu/tools/conform.py`).
//!
//! The printing is syntax-directed, statement by statement. It does not go through the
//! inference: the twin must say what the kernel says, not what the port concluded about it.
//! A construct that has no faithful C form here is an error, and the kernel has no twin.
//!
//! Types are kept: a `u32` is an `unsigned int`. Rust's checked `+` and C's wrapping `+`
//! differ only where the Rust kernel would not verify; a clause of the launch contract is
//! printed as an `__assume` over 64-bit values, so that it means in C what it means in
//! the specification.
//!
//! Floats (RFC 0011): a buffer of `f32` cells is a `float *`, an operation on floats the
//! C operator or the function of CUDA's `math.h` (`fmaxf`, `exp2f`, `log2f`), and the two
//! conversions CUDA's `__uint_as_float` and `__float_as_uint`. A local without a type is a
//! `float` if its initialiser is one by its form (`Printer::is_float`).

use crate::kernel::{Cell, Error, Kernel, ParamKind};
use proc_macro2::Span;
use verus_syn::spanned::Spanned;
use verus_syn::visit::{self, Visit};
use verus_syn::{BinOp, Block, Expr, Lit, Pat, RangeLimits, Stmt, Type, UnOp};

struct Printer<'k> {
    kernel: &'k Kernel,
    errors: Vec<Error>,
    uses_reduce: bool,
    /// Does the body convert between a float and its BF16 pattern?
    uses_bf16: bool,
    /// The parameters and locals that are floats.
    floats: Vec<String>,
}

fn c_type(name: &str) -> Option<&'static str> {
    Some(match name {
        "u8" => "unsigned char",
        "u16" => "unsigned short",
        "u32" => "unsigned int",
        "u64" | "usize" => "unsigned long",
        "i32" => "int",
        "i64" | "isize" => "long",
        "bool" => "bool",
        "f32" => "float",
        "f64" => "double",
        _ => return None,
    })
}

fn type_name(ty: &Type) -> Option<String> {
    match ty {
        Type::Path(p) if p.qself.is_none() => p.path.get_ident().map(|i| i.to_string()),
        Type::Paren(p) => type_name(&p.elem),
        _ => None,
    }
}

fn ident_of(e: &Expr) -> Option<String> {
    match e {
        Expr::Path(p) if p.qself.is_none() => p.path.get_ident().map(|i| i.to_string()),
        Expr::Paren(p) => ident_of(&p.expr),
        _ => None,
    }
}

/// The names the block assigns to (`m = e`, `m += e`), at any depth.
fn assigned(b: &Block) -> Vec<String> {
    struct Assigned(Vec<String>);
    impl<'ast> Visit<'ast> for Assigned {
        fn visit_expr(&mut self, e: &'ast Expr) {
            let left = match e {
                Expr::Assign(a) => ident_of(&a.left),
                Expr::Binary(b) if assign_text(&b.op).is_some() => ident_of(&b.left),
                _ => None,
            };
            self.0.extend(left);
            visit::visit_expr(self, e);
        }
    }
    let mut found = Assigned(Vec::new());
    found.visit_block(b);
    found.0
}

/// Does the expression mention the name? By its tokens: a mention too many costs a twin, a
/// mention missed would cost a wrong one.
fn mentions(e: &Expr, name: &str) -> bool {
    fn within(tokens: proc_macro2::TokenStream, name: &str) -> bool {
        tokens.into_iter().any(|t| match t {
            proc_macro2::TokenTree::Ident(i) => i == name,
            proc_macro2::TokenTree::Group(g) => within(g.stream(), name),
            _ => false,
        })
    }
    within(quote::ToTokens::to_token_stream(e), name)
}

fn bin_text(op: &BinOp) -> Option<&'static str> {
    Some(match op {
        BinOp::Add(_) => "+",
        BinOp::Sub(_) => "-",
        BinOp::Mul(_) => "*",
        BinOp::Div(_) => "/",
        BinOp::Rem(_) => "%",
        BinOp::And(_) => "&&",
        BinOp::Or(_) => "||",
        BinOp::BitXor(_) => "^",
        BinOp::BitAnd(_) => "&",
        BinOp::BitOr(_) => "|",
        BinOp::Shl(_) => "<<",
        BinOp::Shr(_) => ">>",
        BinOp::Eq(_) => "==",
        BinOp::Lt(_) => "<",
        BinOp::Le(_) => "<=",
        BinOp::Ne(_) => "!=",
        BinOp::Ge(_) => ">=",
        BinOp::Gt(_) => ">",
        _ => return None,
    })
}

fn assign_text(op: &BinOp) -> Option<&'static str> {
    Some(match op {
        BinOp::AddAssign(_) => "+=",
        BinOp::SubAssign(_) => "-=",
        BinOp::MulAssign(_) => "*=",
        BinOp::DivAssign(_) => "/=",
        BinOp::RemAssign(_) => "%=",
        BinOp::BitXorAssign(_) => "^=",
        BinOp::BitAndAssign(_) => "&=",
        BinOp::BitOrAssign(_) => "|=",
        BinOp::ShlAssign(_) => "<<=",
        BinOp::ShrAssign(_) => ">>=",
        _ => return None,
    })
}

impl Printer<'_> {
    fn no(&mut self, span: Span, what: &str) -> String {
        self.errors.push(Error::new(span, format!("no CUDA form for {}", what)));
        "0".to_string()
    }

    fn query(name: &str) -> Option<&'static str> {
        Some(match name {
            "thread_idx" => "threadIdx.x",
            "block_idx" => "blockIdx.x",
            "block_dim" => "blockDim.x",
            "grid_dim" => "gridDim.x",
            _ => return None,
        })
    }

    /// Is the expression a float, by its form?
    fn is_float(&self, e: &Expr) -> bool {
        match e {
            Expr::Lit(l) => matches!(l.lit, Lit::Float(_)),
            Expr::Paren(p) => self.is_float(&p.expr),
            Expr::Group(g) => self.is_float(&g.expr),
            Expr::Path(_) => ident_of(e).is_some_and(|n| self.floats.contains(&n)),
            Expr::Index(ix) => ident_of(&ix.expr).is_some_and(|b| self.kernel.is_float_buf(&b)),
            Expr::Unary(u) => matches!(u.op, UnOp::Neg(_)) && self.is_float(&u.expr),
            Expr::Binary(b) => {
                matches!(b.op, BinOp::Add(_) | BinOp::Sub(_) | BinOp::Mul(_) | BinOp::Div(_))
                    && (self.is_float(&b.left) || self.is_float(&b.right))
            }
            Expr::MethodCall(m) => {
                matches!(m.method.to_string().as_str(), "max" | "exp2" | "log2" | "sqrt")
                    && self.is_float(&m.receiver)
            }
            Expr::Call(c) => ident_of(&c.func).is_some_and(|n| {
                n == "uint_as_float"
                    || n == "bf16_to_f"
                    || crate::sym::FOp::from_exec(&n).is_some()
                    // a shuffle gives what a lane sent
                    || (matches!(n.as_str(), "shfl" | "shfl_xor")
                        && c.args.first().is_some_and(|v| self.is_float(v)))
            }),
            Expr::If(i) => match i.then_branch.stmts.as_slice() {
                [Stmt::Expr(e, None)] => self.is_float(e),
                _ => false,
            },
            _ => false,
        }
    }

    /// A function of CUDA on floats, by its name there (CUDA's headers declare it, and so
    /// does the reference's).
    fn helper(&mut self, name: &'static str, args: &[String]) -> String {
        format!("{}({})", name, args.join(", "))
    }

    /// An expression of the body.
    fn expr(&mut self, e: &Expr) -> String {
        match e {
            Expr::Lit(l) => match &l.lit {
                Lit::Int(i) => i.base10_digits().to_string(),
                Lit::Bool(b) => if b.value { "true" } else { "false" }.to_string(),
                Lit::Float(f) if f.suffix() != "f64" => {
                    let digits = f.base10_digits();
                    format!("{}{}f", digits, if digits.ends_with('.') { "0" } else { "" })
                }
                _ => self.no(e.span(), "this literal"),
            },
            Expr::Paren(p) => format!("({})", self.expr(&p.expr)),
            Expr::Group(g) => self.expr(&g.expr),
            Expr::Path(_) => match ident_of(e) {
                Some(n) => n,
                None => self.no(e.span(), "a path"),
            },
            Expr::Unary(u) => match u.op {
                UnOp::Not(_) => format!("!{}", self.operand(&u.expr)),
                UnOp::Neg(_) => format!("-{}", self.operand(&u.expr)),
                _ => self.no(e.span(), "this unary operator"),
            },
            Expr::Binary(b) => match bin_text(&b.op) {
                Some(op) => format!("{} {} {}", self.operand(&b.left), op, self.operand(&b.right)),
                None => self.no(e.span(), "this operator"),
            },
            Expr::Cast(c) => match type_name(&c.ty).as_deref().and_then(c_type) {
                Some(t) => format!("({}){}", t, self.operand(&c.expr)),
                None => self.no(c.ty.span(), "a cast to this type"),
            },
            Expr::Index(ix) => format!("{}[{}]", self.operand(&ix.expr), self.expr(&ix.index)),
            Expr::Call(c) => {
                let name = ident_of(&c.func);
                let args: Vec<String> = c.args.iter().map(|a| self.expr(a)).collect();
                match name.as_deref() {
                    Some(q) if Self::query(q).is_some() && args.is_empty() => {
                        Self::query(q).unwrap().to_string()
                    }
                    Some("sync_threads") if args.is_empty() => "__syncthreads()".to_string(),
                    Some("sync_warp") if args.is_empty() => "__syncwarp()".to_string(),
                    Some("shfl") if args.len() == 2 => {
                        format!("__shfl_sync(0xffffffffu, {}, {})", args[0], args[1])
                    }
                    Some("shfl_xor") if args.len() == 2 => {
                        format!("__shfl_xor_sync(0xffffffffu, {}, {})", args[0], args[1])
                    }
                    Some("reduce_sum") if args.len() == 1 => {
                        self.uses_reduce = true;
                        format!("warp_reduce_sum({})", args[0])
                    }
                    Some("uint_as_float") if args.len() == 1 => {
                        self.helper("__uint_as_float", &args)
                    }
                    Some("float_as_uint") if args.len() == 1 => {
                        self.helper("__float_as_uint", &args)
                    }
                    // the conversions to and from BF16: functions of their operand, declared
                    Some("f_to_bf16") if args.len() == 1 => {
                        self.uses_bf16 = true;
                        self.helper("f_to_bf16", &args)
                    }
                    Some("bf16_to_f") if args.len() == 1 => {
                        self.uses_bf16 = true;
                        self.helper("bf16_to_f", &args)
                    }
                    // an operation of the model, written by its name
                    Some("f_add") if args.len() == 2 => format!("({} + {})", args[0], args[1]),
                    Some("f_sub") if args.len() == 2 => format!("({} - {})", args[0], args[1]),
                    Some("f_mul") if args.len() == 2 => format!("({} * {})", args[0], args[1]),
                    Some("f_div") if args.len() == 2 => format!("({} / {})", args[0], args[1]),
                    Some("f_lt") if args.len() == 2 => format!("({} < {})", args[0], args[1]),
                    Some("f_max") if args.len() == 2 => self.helper("fmaxf", &args),
                    Some("f_exp2") if args.len() == 1 => self.helper("exp2f", &args),
                    Some("f_log2") if args.len() == 1 => self.helper("log2f", &args),
                    Some("f_sqrt") if args.len() == 1 => self.helper("sqrtf", &args),
                    _ => self.no(e.span(), "a call of this function"),
                }
            }
            Expr::MethodCall(m) if self.is_float(&m.receiver) => {
                let name = match (m.method.to_string().as_str(), m.args.len()) {
                    ("max", 1) => "fmaxf",
                    ("exp2", 0) => "exp2f",
                    ("log2", 0) => "log2f",
                    ("sqrt", 0) => "sqrtf",
                    _ => return self.no(m.method.span(), "this method of a float"),
                };
                let mut args = vec![self.expr(&m.receiver)];
                for a in m.args.iter() {
                    args.push(self.expr(a));
                }
                self.helper(name, &args)
            }
            Expr::MethodCall(m) => {
                let op = match m.method.to_string().as_str() {
                    "wrapping_add" => "+",
                    "wrapping_sub" => "-",
                    "wrapping_mul" => "*",
                    _ => return self.no(m.method.span(), "this method"),
                };
                if m.args.len() != 1 {
                    return self.no(m.span(), "this method call");
                }
                format!("({} {} {})", self.operand(&m.receiver), op, self.operand(&m.args[0]))
            }
            Expr::If(i) => {
                // a conditional value: `if c { a } else { b }` with one expression in each arm
                let single = |b: &Block| match b.stmts.as_slice() {
                    [Stmt::Expr(e, None)] => Some(e.clone()),
                    _ => None,
                };
                let els = match &i.else_branch {
                    Some((_, e)) => match &**e {
                        Expr::Block(b) => single(&b.block),
                        _ => None,
                    },
                    None => None,
                };
                match (single(&i.then_branch), els) {
                    (Some(a), Some(b)) => {
                        format!(
                            "({} ? {} : {})",
                            self.operand(&i.cond),
                            self.operand(&a),
                            self.operand(&b)
                        )
                    }
                    _ => self.no(e.span(), "this conditional value"),
                }
            }
            _ => self.no(e.span(), "this expression"),
        }
    }

    /// An expression as the operand of an operator: parenthesised unless it is atomic.
    fn operand(&mut self, e: &Expr) -> String {
        let text = self.expr(e);
        match e {
            Expr::Lit(_)
            | Expr::Path(_)
            | Expr::Paren(_)
            | Expr::Index(_)
            | Expr::Call(_)
            | Expr::MethodCall(_)
            | Expr::If(_) => text,
            _ => format!("({})", text),
        }
    }

    /// A clause of the launch contract, over 64-bit values so that sums do not wrap.
    /// `None` if it says something C cannot (the length of a buffer).
    fn contract(&mut self, e: &Expr) -> Option<String> {
        Some(match e {
            Expr::Lit(l) => match &l.lit {
                Lit::Int(i) => format!("{}ul", i.base10_digits()),
                Lit::Bool(b) => if b.value { "true" } else { "false" }.to_string(),
                _ => return None,
            },
            Expr::Paren(p) => format!("({})", self.contract(&p.expr)?),
            Expr::Group(g) => self.contract(&g.expr)?,
            Expr::Path(p) => {
                if let Some(n) = ident_of(e) {
                    match self.kernel.params.iter().find(|q| q.name == n).map(|q| &q.kind) {
                        Some(ParamKind::Scalar(Some(crate::sym::Ty::Bool))) => n,
                        Some(ParamKind::Scalar(Some(crate::sym::Ty::F32))) => return None,
                        Some(ParamKind::Scalar(Some(_))) => format!("(unsigned long){}", n),
                        _ => return None,
                    }
                } else {
                    // `u32::MAX` and its relatives
                    let segs: Vec<String> =
                        p.path.segments.iter().map(|s| s.ident.to_string()).collect();
                    match segs.iter().map(|s| s.as_str()).collect::<Vec<_>>().as_slice() {
                        ["u8", "MAX"] => "255ul".to_string(),
                        ["u16", "MAX"] => "65535ul".to_string(),
                        ["u32", "MAX"] => "4294967295ul".to_string(),
                        _ => return None,
                    }
                }
            }
            Expr::Unary(u) => match u.op {
                UnOp::Not(_) => format!("!({})", self.contract(&u.expr)?),
                _ => return None,
            },
            Expr::Binary(b) => {
                let op = match &b.op {
                    BinOp::Add(_)
                    | BinOp::Mul(_)
                    | BinOp::Div(_)
                    | BinOp::Rem(_)
                    | BinOp::And(_)
                    | BinOp::Or(_)
                    | BinOp::Eq(_)
                    | BinOp::Lt(_)
                    | BinOp::Le(_)
                    | BinOp::Ne(_)
                    | BinOp::Ge(_)
                    | BinOp::Gt(_) => bin_text(&b.op)?,
                    // a difference can be negative in a specification and cannot in C
                    _ => return None,
                };
                format!("({} {} {})", self.contract(&b.left)?, op, self.contract(&b.right)?)
            }
            Expr::Call(c) => {
                let name = ident_of(&c.func)?;
                if !c.args.is_empty() || name == "thread_idx" {
                    return None;
                }
                format!("(unsigned long){}", Self::query(&name)?)
            }
            _ => return None,
        })
    }

    fn block(&mut self, b: &Block, indent: usize, out: &mut String) {
        for stmt in &b.stmts {
            self.stmt(stmt, indent, out);
        }
    }

    fn line(indent: usize, text: &str, out: &mut String) {
        for _ in 0..indent {
            out.push_str("  ");
        }
        out.push_str(text);
        out.push('\n');
    }

    fn stmt(&mut self, stmt: &Stmt, indent: usize, out: &mut String) {
        match stmt {
            Stmt::Local(local) => {
                if local.ghost.is_some() || local.tracked.is_some() {
                    return;
                }
                let (name, ty) = match &local.pat {
                    Pat::Ident(p) => (Some(p.ident.to_string()), None),
                    Pat::Type(pt) => match &*pt.pat {
                        Pat::Ident(p) => (Some(p.ident.to_string()), type_name(&pt.ty)),
                        _ => (None, None),
                    },
                    _ => (None, None),
                };
                let Some(name) = name else {
                    self.no(local.pat.span(), "this pattern");
                    return;
                };
                let ty = match ty {
                    Some(t) => match c_type(&t) {
                        Some(c) => c,
                        None => {
                            self.no(local.pat.span(), "this type");
                            return;
                        }
                    },
                    None if local.init.as_ref().is_some_and(|i| self.is_float(&i.expr)) => "float",
                    None => "unsigned int",
                };
                if ty == "float" && !self.floats.contains(&name) {
                    self.floats.push(name.clone());
                }
                match &local.init {
                    Some(init) => {
                        // `let i = i + 1` reads the `i` before it. A declaration of C is in
                        // scope in its own initialiser, which would read the new variable.
                        if mentions(&init.expr, &name) {
                            self.no(
                                local.span(),
                                "a `let` whose initialiser reads the name it declares (in C that is the new variable, not the one before it)",
                            );
                            return;
                        }
                        let value = self.expr(&init.expr);
                        Self::line(indent, &format!("{} {} = {};", ty, name, value), out);
                    }
                    None => Self::line(indent, &format!("{} {};", ty, name), out),
                }
            }
            Stmt::Expr(e, _) => self.stmt_expr(e, indent, out),
            Stmt::Item(i) => {
                self.no(i.span(), "an item in the body");
            }
            Stmt::Macro(m) => {
                self.no(m.span(), "a macro in the body");
            }
        }
    }

    fn stmt_expr(&mut self, e: &Expr, indent: usize, out: &mut String) {
        match e {
            Expr::Assign(a) => {
                let (l, r) = (self.expr(&a.left), self.expr(&a.right));
                Self::line(indent, &format!("{} = {};", l, r), out);
            }
            Expr::Binary(b) if assign_text(&b.op).is_some() => {
                let (l, r) = (self.expr(&b.left), self.expr(&b.right));
                Self::line(indent, &format!("{} {} {};", l, assign_text(&b.op).unwrap(), r), out);
            }
            Expr::If(i) => {
                let cond = self.expr(&i.cond);
                Self::line(indent, &format!("if ({}) {{", cond), out);
                self.block(&i.then_branch, indent + 1, out);
                let mut els = i.else_branch.as_ref().map(|(_, e)| &**e);
                // `else if` chains
                while let Some(Expr::If(next)) = els {
                    let cond = self.expr(&next.cond);
                    Self::line(indent, &format!("}} else if ({}) {{", cond), out);
                    self.block(&next.then_branch, indent + 1, out);
                    els = next.else_branch.as_ref().map(|(_, e)| &**e);
                }
                if let Some(Expr::Block(b)) = els {
                    Self::line(indent, "} else {", out);
                    self.block(&b.block, indent + 1, out);
                } else if let Some(other) = els {
                    self.no(other.span(), "this `else`");
                }
                Self::line(indent, "}", out);
            }
            Expr::ForLoop(f) => {
                let var = match &*f.pat {
                    Pat::Ident(p) => p.ident.to_string(),
                    other => {
                        self.no(other.span(), "this loop variable");
                        return;
                    }
                };
                // (as for a `let`: `for i in i..n` starts at the `i` before it)
                if mentions(&f.expr, &var) {
                    self.no(
                        f.expr.span(),
                        "a loop whose range reads the name of its variable (in C that is the variable of the loop, not the one before it)",
                    );
                    return;
                }
                // Rust evaluates the range once, C the bound and the step in every round
                if assigned(&f.body).iter().any(|name| mentions(&f.expr, name)) {
                    self.no(
                        f.expr.span(),
                        "a loop that assigns to a name its range reads (in C that is read again in every round)",
                    );
                    return;
                }
                let mut range: &Expr = &f.expr;
                while let Expr::Paren(p) = range {
                    range = &p.expr;
                }
                // `(lo..hi).step_by(s)`
                let mut step: Option<String> = None;
                if let Expr::MethodCall(m) = range {
                    if m.method == "step_by" && m.args.len() == 1 {
                        step = Some(self.expr(&m.args[0]));
                        range = &m.receiver;
                        while let Expr::Paren(p) = range {
                            range = &p.expr;
                        }
                    }
                }
                let Expr::Range(r) = range else {
                    self.no(f.expr.span(), "a loop over anything but `lo..hi`");
                    return;
                };
                let (Some(lo), Some(hi), RangeLimits::HalfOpen(_)) = (&r.start, &r.end, &r.limits)
                else {
                    self.no(r.span(), "a loop over anything but `lo..hi`");
                    return;
                };
                let (lo, hi) = (self.expr(lo), self.expr(hi));
                let advance = match step {
                    Some(s) => format!("{} += {}", var, s),
                    None => format!("{}++", var),
                };
                Self::line(
                    indent,
                    &format!("for (unsigned int {v} = {lo}; {v} < {hi}; {advance}) {{", v = var),
                    out,
                );
                self.block(&f.body, indent + 1, out);
                Self::line(indent, "}", out);
            }
            Expr::While(w) => {
                let cond = self.expr(&w.cond);
                Self::line(indent, &format!("while ({}) {{", cond), out);
                self.block(&w.body, indent + 1, out);
                Self::line(indent, "}", out);
            }
            Expr::Block(b) => {
                Self::line(indent, "{", out);
                self.block(&b.block, indent + 1, out);
                Self::line(indent, "}", out);
            }
            Expr::Return(r) if r.expr.is_none() => Self::line(indent, "return;", out),
            // specification code has no counterpart
            Expr::Assert(_) | Expr::Assume(_) | Expr::AssertForall(_) | Expr::RevealHide(_) => {}
            Expr::Unary(u) if matches!(u.op, UnOp::Proof(_)) => {}
            Expr::Call(_) => {
                let text = self.expr(e);
                Self::line(indent, &format!("{};", text), out);
            }
            other => {
                self.no(other.span(), "this statement");
            }
        }
    }
}

/// The kernel as a CUDA C translation unit.
pub fn emit(kernel: &Kernel) -> Result<String, Vec<Error>> {
    if crate::infer::has_copies(&kernel.body) {
        // the twin is what the reference reads, and the reference has no rule for cp.async
        return Err(vec![Error::new(
            kernel.name.span(),
            "a kernel with asynchronous copies has no CUDA twin: the reference has no rule for cp.async"
                .to_string(),
        )]);
    }
    if crate::infer::has_mma(&kernel.body) {
        // The reference reads a multiply-accumulate as `mma_sync` of CUDA's `wmma` interface,
        // on fragments that `load_matrix_sync` or `fill_fragment` filled. A kernel in this
        // syntax fills its registers itself, in PTX's layout: that has no form it reads.
        return Err(vec![Error::new(
            kernel.name.span(),
            "a kernel with a tensor-core multiply-accumulate has no CUDA twin: the reference reads `mma_sync` on `wmma` fragments, not registers that the kernel fills itself"
                .to_string(),
        )]);
    }
    let mut p = Printer {
        kernel,
        errors: Vec::new(),
        uses_reduce: false,
        uses_bf16: false,
        floats: Vec::new(),
    };
    let cell = |c: Cell| match c {
        Cell::U32 => "unsigned int",
        Cell::F32 => "float",
    };
    let mut params: Vec<String> = Vec::new();
    for param in &kernel.params {
        match &param.kind {
            ParamKind::Buf => params.push(format!("{} *{}", cell(param.cell), param.name)),
            ParamKind::Scalar(_) => match type_name(&param.ty).as_deref().and_then(c_type) {
                Some(t) => {
                    if t == "float" {
                        p.floats.push(param.name.to_string());
                    }
                    params.push(format!("{} {}", t, param.name))
                }
                None => {
                    p.no(param.ty.span(), "a parameter of this type");
                }
            },
        }
    }
    let mut body = String::new();
    // launches are one-dimensional
    Printer::line(1, "__assume(blockDim.y == 1 && blockDim.z == 1);", &mut body);
    Printer::line(1, "__assume(gridDim.y == 1 && gridDim.z == 1);", &mut body);
    for clause in &kernel.requires {
        match p.contract(clause) {
            Some(text) => Printer::line(1, &format!("__assume({});", text), &mut body),
            None => {
                let text = crate::fmt::pretty(quote::ToTokens::to_token_stream(clause));
                Printer::line(
                    1,
                    &format!("// not a fact about the launch in C: {}", text.trim()),
                    &mut body,
                );
            }
        }
    }
    for s in &kernel.shared {
        Printer::line(1, &format!("__shared__ {} {}[{}];", cell(s.cell), s.name, s.len), &mut body);
    }
    p.block(&kernel.body, 1, &mut body);
    if !p.errors.is_empty() {
        return Err(p.errors);
    }
    let mut out = String::new();
    if p.uses_reduce {
        out.push_str("__device__ unsigned int warp_reduce_sum(unsigned int value);\n\n");
    }
    if p.uses_bf16 {
        // CUDA's `__float2bfloat16` and `__bfloat162float` on the pattern of 16 bits, which
        // the kernel keeps in an `unsigned int`: what they compute is nothing to the reference
        out.push_str("__device__ unsigned int f_to_bf16(float x);\n");
        out.push_str("__device__ float bf16_to_f(unsigned int h);\n\n");
    }
    out.push_str(&format!("__global__ void {}({}) {{\n", kernel.name, params.join(", ")));
    out.push_str(&body);
    out.push_str("}\n");
    Ok(out)
}

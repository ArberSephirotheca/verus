//! A `kernel fn` as written: its name, parameters, launch contract and body.

use crate::sym::Ty;
use proc_macro2::Span;
use verus_syn::spanned::Spanned;
use verus_syn::{
    Attribute, Block, Expr, FnArgKind, FnMode, Ident, ItemFn, Lit, Pat, ReturnType, Stmt, Type,
    Visibility,
};

/// The name `kernel fn NAME` is given on the token stream, see `crate::preprocess`.
pub const MANGLE: &str = "__verus_gpu_kernel__";

/// Names the expansion uses for its own parameters; a kernel parameter cannot have one.
pub const RESERVED: &[&str] = &["launch", "dev", "grid_dim", "block_dim", "th__", "self"];

#[derive(Clone, Debug)]
pub struct Error {
    pub span: Span,
    pub msg: String,
}

impl Error {
    pub fn new(span: Span, msg: impl Into<String>) -> Error {
        Error { span, msg: msg.into() }
    }

    /// A construct outside what the kernel syntax supports: it is rejected, by name, never
    /// dropped or approximated.
    pub fn unsupported(span: Span, capability: Missing, what: &str) -> Error {
        Error {
            span,
            msg: format!(
                "not supported in a kernel yet (capability `{}`): {}",
                capability.name(),
                what
            ),
        }
    }
}

macro_rules! missing {
    ($($variant:ident $name:literal $what:literal)*) => {
        /// What a kernel cannot contain yet. The only way to reject a construct as unsupported
        /// is to name one of these (`Error::unsupported`), and a unit test has a kernel for
        /// each that is rejected under its name. `gpu-kernel capabilities` prints the table.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Missing {
            $($variant,)*
        }

        impl Missing {
            pub const ALL: &'static [Missing] = &[$(Missing::$variant,)*];

            /// The name in the error message.
            pub fn name(self) -> &'static str {
                match self {
                    $(Missing::$variant => $name,)*
                }
            }

            /// What is rejected under this name.
            pub fn what(self) -> &'static str {
                match self {
                    $(Missing::$variant => $what,)*
                }
            }
        }
    };
}

missing! {
    EarlyExit "early-exit"
        "`return` inside a loop or a nested branch; `break`, `continue`; labelled blocks and loops; `let ... else`"
    WhileBarrier "while-barrier"
        "a barrier or warp collective inside a `while` loop that is not a literal loop"
    NestedBarrierLoops "nested-barrier-loops"
        "a loop whose iterations do not all execute the same, literal, number of barriers (a barrier loop nested in it with a bound that is not a literal)"
    StrideBarrier "stride-barrier"
        "a barrier or warp collective inside a loop with a step"
    ConditionalEvent "conditional-event"
        "a barrier or warp collective on the right of `&&` or `||`, or inside the index of a store"
    CompoundStore "compound-store"
        "a compound assignment to a buffer cell (`b[i] += v`)"
    TypedBuffers "typed-buffers"
        "a reference parameter other than `&Buf` (the cells of a buffer are `u32`)"
    GenericKernel "generic-kernel"
        "a kernel with generic parameters"
    NestedItem "nested-item"
        "an item inside a kernel body"
    Closure "closure"
        "a closure"
    Match "match"
        "`match` and `if let`"
    GeneralLoop "general-loop"
        "`loop`"
    IteratorName "iterator-name"
        "a named iterator (`for x in it: ..`)"
    LoopEnsures "loop-ensures"
        "`invariant_except_break` and `ensures` on a counted loop"
    Stride "stride"
        "a counted loop over anything but `lo..hi` or `(lo..hi).step_by(s)`"
    Expression "expression"
        "a form of expression the inference has no rule for"
    AsyncWaitForm "async-wait-form"
        "an argument of `cp_async_wait` that is not a literal"
    AsyncConditional "async-conditional"
        "`cp_async_commit` or `cp_async_wait` under a condition or in a loop without barriers"
    AsyncLongFlight "async-long-flight"
        "a copy that is in flight at the head of a loop iteration and that the iteration does not end"
    AsyncLoop "async-loop"
        "`cp_async` in a loop without barriers (a family of copies)"
    AsyncKind "async-kind"
        "a copy whose destination is not a shared array of the kernel, or whose source is not a buffer argument"
    AsyncLoopForm "async-loop-form"
        "a copy operation in a loop with barriers that is not a `for v in lo..hi` loop outside every other loop"
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParamKind {
    /// `&Buf`: a device buffer.
    Buf,
    /// Passed by value. The integer type if it is one the inference tracks.
    Scalar(Option<Ty>),
}

#[derive(Clone)]
pub struct Param {
    pub name: Ident,
    pub ty: Type,
    pub kind: ParamKind,
}

/// `let NAME = shared_buf(LEN);` at the top of the body: a `__shared__` array.
#[derive(Clone)]
pub struct Shared {
    pub name: Ident,
    pub len: u64,
}

/// The name under which `crate::preprocess` hands over the proof of an `ensures` clause:
/// `CLAUSE by { PROOF }` arrives as the two clauses `CLAUSE, ensures_by__({ PROOF })`.
pub const BY: &str = "ensures_by__";

/// A clause of the `ensures` of a kernel, with its proof if it has one (`by { .. }`).
#[derive(Clone)]
pub struct Ensure {
    pub clause: Expr,
    pub proof: Option<Block>,
}

#[derive(Clone)]
pub struct Kernel {
    pub attrs: Vec<Attribute>,
    pub vis: Visibility,
    pub name: Ident,
    pub params: Vec<Param>,
    pub requires: Vec<Expr>,
    /// What one block of a launch leaves in memory, as the author states it
    /// (`crate::ensures`).
    pub ensures: Vec<Ensure>,
    pub shared: Vec<Shared>,
    /// The body without the `shared_buf` declarations.
    pub body: Block,
}

impl Kernel {
    pub fn buffers(&self) -> Vec<&Ident> {
        let mut out: Vec<&Ident> =
            self.params.iter().filter(|p| p.kind == ParamKind::Buf).map(|p| &p.name).collect();
        out.extend(self.shared.iter().map(|s| &s.name));
        out
    }

    pub fn is_buffer(&self, name: &str) -> bool {
        self.buffers().iter().any(|b| *b == name)
    }
}

pub fn is_kernel(f: &ItemFn) -> bool {
    f.sig.ident.to_string().starts_with(MANGLE)
}

fn type_name(ty: &Type) -> Option<String> {
    match ty {
        Type::Path(p) if p.qself.is_none() => p.path.get_ident().map(|i| i.to_string()),
        Type::Paren(p) => type_name(&p.elem),
        _ => None,
    }
}

/// `shared_buf(LEN)` with a literal length.
fn shared_decl(stmt: &Stmt) -> Option<Result<Shared, Error>> {
    let Stmt::Local(local) = stmt else { return None };
    let init = local.init.as_ref()?;
    let Expr::Call(call) = &*init.expr else { return None };
    let Expr::Path(func) = &*call.func else { return None };
    if !func.path.is_ident("shared_buf") {
        return None;
    }
    let name = match &local.pat {
        Pat::Ident(p) if p.mutability.is_none() && p.by_ref.is_none() => p.ident.clone(),
        other => {
            return Some(Err(Error::new(
                other.span(),
                "a shared array is declared as `let NAME = shared_buf(LEN);`",
            )));
        }
    };
    let len = match call.args.first() {
        Some(Expr::Lit(l)) if call.args.len() == 1 => match &l.lit {
            Lit::Int(i) => i.base10_parse::<u64>().ok(),
            _ => None,
        },
        _ => None,
    };
    Some(match len {
        Some(len) if len > 0 && len <= u32::MAX as u64 => Ok(Shared { name, len }),
        _ => Err(Error::new(
            call.span(),
            "the length of a shared array is a positive integer literal",
        )),
    })
}

/// Read a `kernel fn` item (after `crate::preprocess`).
pub fn parse(f: ItemFn) -> Result<Kernel, Vec<Error>> {
    let mut errors = Vec::new();
    let sig = &f.sig;
    let name = Ident::new(&sig.ident.to_string()[MANGLE.len()..], sig.ident.span());

    if !matches!(sig.mode, FnMode::Default) {
        errors.push(Error::new(
            sig.fn_token.span(),
            "`kernel fn` takes no other mode (`spec`, `proof`, `exec`)",
        ));
    }
    if sig.constness.is_some()
        || sig.asyncness.is_some()
        || sig.unsafety.is_some()
        || sig.abi.is_some()
    {
        errors.push(Error::new(
            sig.fn_token.span(),
            "a kernel cannot be `const`, `async`, `unsafe` or `extern`",
        ));
    }
    if !sig.generics.params.is_empty() || sig.generics.where_clause.is_some() {
        errors.push(Error::unsupported(
            sig.generics.span(),
            Missing::GenericKernel,
            "a kernel with generic parameters",
        ));
    }
    if !matches!(sig.output, ReturnType::Default) {
        errors.push(Error::new(
            sig.output.span(),
            "a kernel returns nothing: results go through buffers",
        ));
    }
    let spec = &sig.spec;
    let mut ensures: Vec<Ensure> = Vec::new();
    for clause in spec.ensures.iter().flat_map(|e| e.exprs.exprs.iter()) {
        // the proof of the clause before it
        let proof = match clause {
            Expr::Call(c) if matches!(&*c.func, Expr::Path(p) if p.path.is_ident(BY)) => {
                match c.args.first() {
                    Some(Expr::Block(b)) if c.args.len() == 1 => Some(b.block.clone()),
                    _ => {
                        errors.push(Error::new(c.span(), "the proof of a clause is `by { .. }`"));
                        continue;
                    }
                }
            }
            _ => None,
        };
        match (proof, ensures.last_mut()) {
            (None, _) => ensures.push(Ensure { clause: clause.clone(), proof: None }),
            (Some(p), Some(last)) if last.proof.is_none() => last.proof = Some(p),
            (Some(_), _) => errors.push(Error::new(
                clause.span(),
                "`by { .. }` follows the clause it proves: `ensures CLAUSE by { PROOF }`",
            )),
        }
    }
    if spec.recommends.is_some()
        || spec.default_ensures.is_some()
        || spec.returns.is_some()
        || spec.decreases.is_some()
        || spec.invariants.is_some()
        || spec.unwind.is_some()
        || spec.with.is_some()
        || spec.prover.is_some()
        || spec.atomic_spec.is_some()
    {
        errors.push(Error::new(
            sig.ident.span(),
            "the specification clauses of a kernel are `requires` and `ensures`",
        ));
    }
    let requires: Vec<Expr> =
        spec.requires.as_ref().map(|r| r.exprs.exprs.iter().cloned().collect()).unwrap_or_default();

    let mut params: Vec<Param> = Vec::new();
    for arg in &sig.inputs {
        if arg.tracked.is_some() {
            errors.push(Error::new(arg.span(), "a kernel parameter cannot be `tracked`"));
        }
        let FnArgKind::Typed(pt) = &arg.kind else {
            errors.push(Error::new(arg.span(), "a kernel is a function, not a method"));
            continue;
        };
        let pname = match &*pt.pat {
            Pat::Ident(p) if p.by_ref.is_none() && p.subpat.is_none() && p.mutability.is_none() => {
                p.ident.clone()
            }
            other => {
                errors.push(Error::new(other.span(), "a kernel parameter is `name: type`"));
                continue;
            }
        };
        if RESERVED.contains(&pname.to_string().as_str()) {
            errors.push(Error::new(
                pname.span(),
                format!(
                    "`{}` is a name the kernel expansion uses; choose another parameter name",
                    pname
                ),
            ));
        }
        if params.iter().any(|p| p.name == pname) {
            errors
                .push(Error::new(pname.span(), format!("parameter `{}` is declared twice", pname)));
        }
        let kind = match &*pt.ty {
            Type::Reference(r) => {
                if r.mutability.is_none()
                    && r.lifetime.is_none()
                    && type_name(&r.elem).as_deref() == Some("Buf")
                {
                    ParamKind::Buf
                } else {
                    errors.push(Error::unsupported(
                        r.span(),
                        Missing::TypedBuffers,
                        "a reference parameter other than `&Buf` (a device buffer of `u32` cells)",
                    ));
                    continue;
                }
            }
            ty => ParamKind::Scalar(type_name(ty).and_then(|n| Ty::from_name(&n))),
        };
        params.push(Param { name: pname, ty: (*pt.ty).clone(), kind });
    }

    // `let s = shared_buf(N);` declarations: at the top of the body only.
    let mut body = (*f.block).clone();
    let mut shared: Vec<Shared> = Vec::new();
    let mut rest: Vec<Stmt> = Vec::new();
    let mut top = true;
    for stmt in body.stmts.drain(..) {
        match shared_decl(&stmt) {
            Some(Ok(s)) if top => {
                if RESERVED.contains(&s.name.to_string().as_str())
                    || params.iter().any(|p| p.name == s.name)
                    || shared.iter().any(|o| o.name == s.name)
                {
                    errors.push(Error::new(s.name.span(), format!("`{}` is already a name of this kernel", s.name)));
                }
                shared.push(s);
            }
            Some(Ok(s)) => errors.push(Error::new(
                s.name.span(),
                "a shared array is declared at the top of the kernel body, before any other statement",
            )),
            Some(Err(e)) => errors.push(e),
            None => {
                top = false;
                rest.push(stmt);
            }
        }
    }
    body.stmts = rest;

    if errors.is_empty() {
        Ok(Kernel { attrs: f.attrs, vis: f.vis, name, params, requires, ensures, shared, body })
    } else {
        Err(errors)
    }
}

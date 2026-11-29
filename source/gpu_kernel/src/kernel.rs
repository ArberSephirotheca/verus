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

    /// A construct outside what the kernel syntax supports (DESIGN rule 2: it is rejected,
    /// by name, never approximated).
    pub fn unsupported(span: Span, capability: &str, what: &str) -> Error {
        Error {
            span,
            msg: format!("not supported in a kernel yet (capability `{}`): {}", capability, what),
        }
    }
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

#[derive(Clone)]
pub struct Kernel {
    pub attrs: Vec<Attribute>,
    pub vis: Visibility,
    pub name: Ident,
    pub params: Vec<Param>,
    pub requires: Vec<Expr>,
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
            "generic-kernel",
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
    if let Some(e) = &spec.ensures {
        errors.push(Error::unsupported(
            e.token.span(),
            "kernel-postcondition",
            "`ensures` on a kernel",
        ));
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
            "the only specification clause of a kernel is `requires`",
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
                        "typed-buffers",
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
        Ok(Kernel { attrs: f.attrs, vis: f.vis, name, params, requires, shared, body })
    } else {
        Err(errors)
    }
}

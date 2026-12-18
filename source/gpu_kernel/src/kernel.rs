//! A `kernel fn` as written: its name, parameters, launch contract and body.

use crate::sym::Ty;
use proc_macro2::Span;
use verus_syn::spanned::Spanned;
use verus_syn::visit::Visit;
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
    CompoundOperand "compound-operand"
        "a compound assignment whose right side assigns to something, or has a `&mut` (`x += { x = 2.0; 3.0 }`)"
    Macro "macro"
        "a macro in a kernel, in its body, its proofs or its clauses (`m!(..)`): its text is not read"
    Unchecked "unchecked"
        "a form of statement or expression that the erasure check has no rule for (a `&mut`, a struct, a range that is not the range of a loop): the executable code of an expansion is compared with the body as written, and a body that the comparison cannot read is rejected"
    TypedBuffers "typed-buffers"
        "a reference parameter other than `&Buf`, `&Buf<u32>` or `&Buf<f32>`, a shared array of other cells than `u32` or `f32`, and a copy between a buffer of `f32` cells and one of `u32` cells"
    FloatOperation "float-operation"
        "an operation on floats that the model has no name for (`<=`, `>=`, `==`, `!=`, `%`, the negation of a value, a method other than `max`, `exp2`, `log2`, `sqrt`, a cast, `f64`), and the sum of floats across lanes (`reduce_sum`)"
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
        "copies issued in loops without barriers that are not `for v in lo..hi` loops whose variables all move the destination"
    AsyncKind "async-kind"
        "a copy whose destination is not a shared array of the kernel, or whose source is not a buffer argument"
    AsyncLoopForm "async-loop-form"
        "a copy operation in a loop with barriers that is not a `for v in lo..hi` loop outside every other loop"
    StoredContents "stored-contents"
        "a clause of the launch contract (`requires`) about a cell of a buffer that the kernel stores to"
}

/// The macros of a piece of a kernel: where, and by what name.
struct Macros(Vec<(Span, String)>);

impl<'ast> Visit<'ast> for Macros {
    fn visit_macro(&mut self, m: &'ast verus_syn::Macro) {
        let name = m.path.segments.last().map(|s| s.ident.to_string()).unwrap_or_default();
        self.0.push((m.path.span(), name));
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParamKind {
    /// `&Buf`: a device buffer.
    Buf,
    /// Passed by value. The integer type if it is one the inference tracks.
    Scalar(Option<Ty>),
}

/// What the kernel takes the cells of a buffer to hold (RFC 0011). It is a view that
/// the kernel declares: a cell of the model is 32 bits, and a float is kept as its bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cell {
    U32,
    F32,
}

impl Cell {
    fn from_name(name: &str) -> Option<Cell> {
        match name {
            "u32" => Some(Cell::U32),
            "f32" => Some(Cell::F32),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub struct Param {
    pub name: Ident,
    pub ty: Type,
    pub kind: ParamKind,
    /// For a buffer: its cells (`&Buf` is `&Buf<u32>`).
    pub cell: Cell,
}

/// `let NAME = shared_buf(LEN);` at the top of the body: a `__shared__` array.
/// `shared_buf::<f32>(LEN)` is one of floats.
#[derive(Clone)]
pub struct Shared {
    pub name: Ident,
    pub len: u64,
    pub cell: Cell,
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

    /// Does the kernel read and write the cells of this buffer as floats?
    pub fn is_float_buf(&self, name: &str) -> bool {
        self.params
            .iter()
            .any(|p| p.kind == ParamKind::Buf && p.name == name && p.cell == Cell::F32)
            || self.shared.iter().any(|s| s.name == name && s.cell == Cell::F32)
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

/// The one type argument of the last segment of a path (`Buf<f32>`, `shared_buf::<f32>`):
/// `Some(None)` if the path has no arguments, `None` if it has others than one type.
fn cell_argument(path: &verus_syn::Path, name: &str) -> Option<Option<String>> {
    if path.leading_colon.is_some() || path.segments.len() != 1 {
        return None;
    }
    let seg = path.segments.first()?;
    if seg.ident != name {
        return None;
    }
    match &seg.arguments {
        verus_syn::PathArguments::None => Some(None),
        verus_syn::PathArguments::AngleBracketed(a) if a.args.len() == 1 => match a.args.first()? {
            verus_syn::GenericArgument::Type(t) => Some(Some(type_name(t)?)),
            _ => None,
        },
        _ => None,
    }
}

/// `Buf` or `Buf<CELL>`: the cells. `None`: not a buffer type the kernel syntax has.
fn buffer_cell(ty: &Type) -> Option<Cell> {
    match ty {
        Type::Path(p) if p.qself.is_none() => match cell_argument(&p.path, "Buf")? {
            None => Some(Cell::U32),
            Some(cell) => Cell::from_name(&cell),
        },
        Type::Paren(p) => buffer_cell(&p.elem),
        _ => None,
    }
}

/// `shared_buf(LEN)` with a literal length.
fn shared_decl(stmt: &Stmt) -> Option<Result<Shared, Error>> {
    let Stmt::Local(local) = stmt else { return None };
    let init = local.init.as_ref()?;
    let Expr::Call(call) = &*init.expr else { return None };
    let Expr::Path(func) = &*call.func else { return None };
    let cell = match cell_argument(&func.path, "shared_buf") {
        Some(None) => Cell::U32,
        Some(Some(cell)) => match Cell::from_name(&cell) {
            Some(c) => c,
            None => {
                return Some(Err(Error::unsupported(
                    func.span(),
                    Missing::TypedBuffers,
                    "a shared array of other cells than `u32` or `f32`",
                )));
            }
        },
        None => {
            // `shared_buf` with other arguments than one type
            let named = func.path.segments.last().map_or(false, |s| s.ident == "shared_buf");
            if named && func.path.segments.len() == 1 {
                return Some(Err(Error::new(
                    func.span(),
                    "a shared array is `shared_buf(LEN)` or `shared_buf::<f32>(LEN)`",
                )));
            }
            return None;
        }
    };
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
        Some(len) if len > 0 && len <= u32::MAX as u64 => Ok(Shared { name, len, cell }),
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
        let mut cell = Cell::U32;
        let kind = match &*pt.ty {
            Type::Reference(r) => {
                let cells = buffer_cell(&r.elem);
                match cells {
                    Some(c) if r.mutability.is_none() && r.lifetime.is_none() => {
                        cell = c;
                        ParamKind::Buf
                    }
                    _ => {
                        errors.push(Error::unsupported(
                            r.span(),
                            Missing::TypedBuffers,
                            "a reference parameter other than `&Buf`, `&Buf<u32>` or `&Buf<f32>` (a device buffer whose cells the kernel reads as `u32` or as `f32`)",
                        ));
                        continue;
                    }
                }
            }
            ty => {
                if type_name(ty).as_deref() == Some("f64") {
                    errors.push(Error::unsupported(
                        ty.span(),
                        Missing::FloatOperation,
                        "a parameter of type `f64` (the floats of a kernel are `f32`)",
                    ));
                }
                ParamKind::Scalar(type_name(ty).and_then(|n| Ty::from_name(&n)))
            }
        };
        params.push(Param { name: pname, ty: (*pt.ty).clone(), kind, cell });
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

    // A macro is text that nothing here reads: the inference, the rewriting of the body and
    // the CUDA twin would go by what stands around it. Rejected wherever it is.
    let mut macros = Macros(Vec::new());
    for clause in &requires {
        macros.visit_expr(clause);
    }
    for e in &ensures {
        macros.visit_expr(&e.clause);
        if let Some(proof) = &e.proof {
            macros.visit_block(proof);
        }
    }
    macros.visit_block(&body);
    for (span, name) in macros.0 {
        errors.push(Error::unsupported(
            span,
            Missing::Macro,
            &format!(
                "a macro (`{}!`): its text is not read by the kernel syntax; write what it expands to",
                name
            ),
        ));
    }

    if errors.is_empty() {
        Ok(Kernel { attrs: f.attrs, vis: f.vis, name, params, requires, ensures, shared, body })
    } else {
        Err(errors)
    }
}

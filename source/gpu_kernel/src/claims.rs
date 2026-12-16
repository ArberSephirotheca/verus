//! What `gpu/x unnoticed` (`gpu/tools/unnoticed.py`) has to know of a file: where its kernels
//! store to a buffer of the device, so that a wrong value can be put there, and what the
//! contract of a specification says, so that Verus can be asked what it leaves open.
//!
//! Nothing here is trusted. What the tool reports is what Verus says of the text it writes.

use crate::export::string;
use crate::kernel::{Cell, Kernel, ParamKind};
use proc_macro2::{Delimiter, Group, Ident, Span, TokenStream, TokenTree};
use quote::ToTokens;
use std::ops::Range;
use verus_syn::spanned::Spanned;
use verus_syn::visit::{self, Visit};
use verus_syn::{Expr, ExprAssign, FnArgKind, Item, ItemTrait, Pat, ReturnType, TraitItem, Type};

/// `BUFFER[..] = VALUE` in a kernel, for a buffer the kernel is given. The ranges are bytes of
/// the file.
#[derive(Debug, PartialEq)]
pub struct Store {
    pub kernel: String,
    pub buffer: String,
    pub float: bool,
    pub line: usize,
    pub all: Range<usize>,
    pub target: Range<usize>,
    pub value: Range<usize>,
}

struct Stores<'a> {
    kernel: &'a Kernel,
    found: Vec<Store>,
}

impl<'a, 'ast> Visit<'ast> for Stores<'a> {
    fn visit_expr_assign(&mut self, a: &'ast ExprAssign) {
        if let Expr::Index(target) = &*a.left {
            if let Expr::Path(p) = &*target.expr {
                let name = p.path.get_ident().map(|i| i.to_string()).unwrap_or_default();
                let mut params = self.kernel.params.iter();
                if let Some(b) = params.find(|b| b.kind == ParamKind::Buf && b.name == name) {
                    self.found.push(Store {
                        kernel: self.kernel.name.to_string(),
                        buffer: name,
                        float: b.cell == Cell::F32,
                        line: a.span().start().line,
                        all: a.span().byte_range(),
                        target: a.left.span().byte_range(),
                        value: a.right.span().byte_range(),
                    });
                }
            }
        }
        visit::visit_expr_assign(self, a);
    }
}

/// The stores of a kernel to the buffers it is given, in the order of the text. A shared array
/// is not one of them: what is in it ends with the block.
pub fn stores(kernel: &Kernel) -> Vec<Store> {
    let mut v = Stores { kernel, found: Vec::new() };
    v.visit_block(&kernel.body);
    v.found
}

pub fn stores_json(stores: &[Store]) -> String {
    let range = |r: &Range<usize>| format!("[{}, {}]", r.start, r.end);
    let one = |s: &Store| {
        format!(
            "{{\"kernel\": {}, \"buffer\": {}, \"float\": {}, \"line\": {}, \"all\": {}, \"target\": {}, \"value\": {}}}",
            string(&s.kernel),
            string(&s.buffer),
            s.float,
            s.line,
            range(&s.all),
            range(&s.target),
            range(&s.value)
        )
    };
    format!("[{}]\n", stores.iter().map(one).collect::<Vec<_>>().join(",\n "))
}

/// A method of the trait of a specification. In its clauses `old(p)` is `(&before__p)`,
/// `final(p)` is `(&after__p)`, and the result is `result__`.
#[derive(Debug)]
pub struct Method {
    pub of: String,
    pub name: String,
    /// Name and type; for `p: &mut T` the type is `&mut T`.
    pub params: Vec<(String, String)>,
    pub result: Option<String>,
    pub requires: Vec<String>,
    pub ensures: Vec<String>,
}

fn text(t: impl ToTokens) -> String {
    t.to_token_stream().to_string()
}

/// The clauses speak of three states at most; here each gets a name of its own.
fn name_states(tokens: TokenStream, result: &Option<Ident>) -> TokenStream {
    let tokens: Vec<TokenTree> = tokens.into_iter().collect();
    let mut out: Vec<TokenTree> = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let field = matches!(out.last(), Some(TokenTree::Punct(p)) if p.as_char() == '.');
        match (&tokens[i], tokens.get(i + 1)) {
            (TokenTree::Ident(state), Some(TokenTree::Group(g)))
                if (state == "old" || state == "final")
                    && !field
                    && g.delimiter() == Delimiter::Parenthesis =>
            {
                let prefix = if state == "old" { "before__" } else { "after__" };
                let name = Ident::new(&format!("{}{}", prefix, g.stream()), Span::call_site());
                out.push(Group::new(Delimiter::Parenthesis, quote::quote!(&#name)).into());
                i += 1;
            }
            (TokenTree::Ident(id), _) if !field && result.as_ref() == Some(id) => {
                out.push(Ident::new("result__", Span::call_site()).into());
            }
            (TokenTree::Group(g), _) => {
                out.push(Group::new(g.delimiter(), name_states(g.stream(), result)).into());
            }
            (t, _) => out.push(t.clone()),
        }
        i += 1;
    }
    out.into_iter().collect()
}

fn method(of: &ItemTrait, item: &TraitItem) -> Result<Method, String> {
    let TraitItem::Fn(f) = item else {
        return Err(format!("trait `{}` has an item that is not a function", of.ident));
    };
    let (sig, spec) = (&f.sig, &f.sig.spec);
    let name = sig.ident.to_string();
    let other = spec.returns.is_some()
        || spec.default_ensures.is_some()
        || spec.invariants.is_some()
        || spec.unwind.is_some()
        || spec.with.is_some()
        || spec.atomic_spec.is_some();
    if other || !sig.generics.params.is_empty() {
        return Err(format!(
            "`{name}` has type parameters, or a clause other than `requires` and `ensures`"
        ));
    }
    let mut params = Vec::new();
    for a in &sig.inputs {
        match &a.kind {
            FnArgKind::Typed(t) => match &*t.pat {
                Pat::Ident(p) => params.push((p.ident.to_string(), text(&t.ty))),
                _ => return Err(format!("a parameter of `{name}` is a pattern")),
            },
            FnArgKind::Receiver(_) => return Err(format!("`{name}` has a `self`")),
        }
    }
    let (result, ident) = match &sig.output {
        ReturnType::Default => (None, None),
        ReturnType::Type(_, _, named, ty) => {
            if matches!(&**ty, Type::Tuple(t) if t.elems.is_empty()) {
                (None, None)
            } else {
                let ident = named.as_ref().and_then(|n| match &n.1 {
                    Pat::Ident(p) => Some(p.ident.clone()),
                    _ => None,
                });
                (Some(text(ty)), ident)
            }
        }
    };
    let clauses = |exprs: Option<&verus_syn::Specification>| -> Vec<String> {
        let exprs = exprs.into_iter().flat_map(|s| s.exprs.iter());
        exprs.map(|e| crate::fmt::pretty(name_states(e.to_token_stream(), &ident))).collect()
    };
    Ok(Method {
        of: of.ident.to_string(),
        name,
        params,
        result,
        requires: clauses(spec.requires.as_ref().map(|r| &r.exprs)),
        ensures: clauses(spec.ensures.as_ref().map(|e| &e.exprs)),
    })
}

/// The methods of the traits among `items`.
pub fn methods(items: &[Item]) -> Result<Vec<Method>, String> {
    let mut out = Vec::new();
    for item in items {
        if let Item::Trait(t) = item {
            if !t.generics.params.is_empty() || !t.supertraits.is_empty() {
                return Err(format!("trait `{}` has type parameters or a supertrait", t.ident));
            }
            for i in &t.items {
                out.push(method(t, i)?);
            }
        }
    }
    Ok(out)
}

pub fn methods_json(methods: &[Method]) -> String {
    let list = |l: &[String]| l.iter().map(|s| string(s)).collect::<Vec<_>>().join(", ");
    let one = |m: &Method| {
        let params: Vec<String> =
            m.params.iter().map(|(n, t)| format!("[{}, {}]", string(n), string(t))).collect();
        format!(
            "{{\"trait\": {}, \"name\": {}, \"params\": [{}], \"result\": {}, \"requires\": [{}], \"ensures\": [{}]}}",
            string(&m.of),
            string(&m.name),
            params.join(", "),
            m.result.as_ref().map(|r| string(r)).unwrap_or("null".into()),
            list(&m.requires),
            list(&m.ensures)
        )
    };
    format!("[{}]\n", methods.iter().map(one).collect::<Vec<_>>().join(",\n "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    fn items(src: &str) -> Vec<Item> {
        let tokens = crate::preprocess(TokenStream::from_str(src).unwrap());
        verus_syn::parse2::<crate::Items>(tokens).unwrap().0
    }

    #[test]
    fn the_stores_of_a_kernel() {
        let src = "kernel fn k(a: &Buf, f: &Buf<f32>, n: u32) requires n <= a.len() {\n\
                   let s = shared_buf(4);\n s[0] = 1;\n\
                   if thread_idx() < n { a[thread_idx()] = a[0] + 1 }\n\
                   for i in 0..4 { f[i * 4] = 2.0; }\n}";
        let kernels = crate::parse_items(&items(src));
        let found = stores(kernels[0].as_ref().ok().unwrap());
        let at = |r: &Range<usize>| &src[r.clone()];
        let seen: Vec<_> = found
            .iter()
            .map(|s| (at(&s.all), at(&s.target), at(&s.value), s.float, s.line))
            .collect();
        assert_eq!(
            seen,
            [
                ("a[thread_idx()] = a[0] + 1", "a[thread_idx()]", "a[0] + 1", false, 4),
                ("f[i * 4] = 2.0", "f[i * 4]", "2.0", true, 5),
            ]
        );
    }

    #[test]
    fn the_contract_of_a_specification() {
        let src = "pub trait T { fn run(dev: &mut Device, x: &Buf, n: u32) -> (r: u32)\n\
                   requires fits(*old(dev), x, n), ensures r == final(dev).mem(x.id(), 0), s.r == 1; }";
        let m = methods(&items(src)).unwrap();
        let flat = |l: &[String]| {
            l.iter().map(|s| s.split_whitespace().collect::<String>()).collect::<Vec<_>>()
        };
        assert_eq!(flat(&m[0].requires), ["fits(*(&before__dev),x,n)"]);
        assert_eq!(flat(&m[0].ensures), ["result__==(&after__dev).mem(x.id(),0)", "s.r==1"]);
        assert_eq!(m[0].result.as_deref(), Some("u32"));
        assert_eq!(m[0].params.len(), 3);
        for refused in [
            "trait T { fn f(&self); }",
            "trait T { const N: u32; }",
            "trait T { fn f<A>(a: A); }",
            "trait T<A> { fn f(a: A); }",
            "trait T { fn f() -> u32 returns 1u32; }",
        ] {
            assert!(methods(&items(refused)).is_err(), "{refused}");
        }
    }
}

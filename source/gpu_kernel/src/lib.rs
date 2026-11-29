//! Verus for GPU: the kernel syntax.
//!
//! `kernel fn NAME(..) requires .. { .. }` inside `verus!` is a GPU kernel written per thread,
//! as in CUDA. This crate turns it into ordinary Verus items in the encoding of the trusted
//! GPU model (`gpu/lib/gpu.rs`). What a kernel author used to write by hand against that
//! model (the footprint of every access, the block and warp schedules, the loop invariants
//! about phases) is inferred from the body; the inference is a port of faial-subgroup's
//! (`infer.rs`). Nothing this crate produces is trusted: Verus and the model check it.
//!
//! See gpu/DESIGN.md and gpu/rfcs/ in the repository.

pub mod check;
pub mod cuda;
pub mod emit;
pub mod export;
pub mod fmt;
pub mod infer;
pub mod kernel;
pub mod sym;

pub use kernel::Error;

use proc_macro2::{Delimiter, Group, Ident, TokenStream, TokenTree};
use verus_syn::parse::{Parse, ParseStream};
use verus_syn::{Item, ItemFn};

/// `kernel` is not a keyword of the parser: `kernel fn NAME` is recognised here, on the
/// token stream of a `verus!` block, and becomes `fn <MANGLE>NAME`, which `expand_items`
/// picks up after parsing. This keeps the parser fork (`dependencies/syn`) unchanged.
pub fn preprocess(stream: TokenStream) -> TokenStream {
    let tokens: Vec<TokenTree> = stream.into_iter().collect();
    let mut out: Vec<TokenTree> = Vec::with_capacity(tokens.len());
    let is_ident =
        |t: Option<&TokenTree>, name: &str| matches!(t, Some(TokenTree::Ident(i)) if i == name);
    let mut i = 0;
    while i < tokens.len() {
        if is_ident(tokens.get(i), "kernel") && is_ident(tokens.get(i + 1), "fn") {
            if let Some(TokenTree::Ident(name)) = tokens.get(i + 2) {
                out.push(tokens[i + 1].clone());
                out.push(TokenTree::Ident(Ident::new(
                    &format!("{}{}", kernel::MANGLE, name),
                    name.span(),
                )));
                i += 3;
                continue;
            }
        }
        // the body of an inline module: `mod NAME { .. }`
        if let TokenTree::Group(g) = &tokens[i] {
            let after_mod = i >= 2
                && is_ident(tokens.get(i - 2), "mod")
                && matches!(tokens.get(i - 1), Some(TokenTree::Ident(_)));
            if g.delimiter() == Delimiter::Brace && after_mod {
                let mut inner = Group::new(Delimiter::Brace, preprocess(g.stream()));
                inner.set_span(g.span());
                out.push(TokenTree::Group(inner));
                i += 1;
                continue;
            }
        }
        out.push(tokens[i].clone());
        i += 1;
    }
    out.into_iter().collect()
}

/// A sequence of items, as in the body of a `verus!` block.
pub struct Items(pub Vec<Item>);

impl Parse for Items {
    fn parse(input: ParseStream) -> verus_syn::parse::Result<Items> {
        let mut items = Vec::new();
        while !input.is_empty() {
            items.push(input.parse()?);
        }
        Ok(Items(items))
    }
}

/// A kernel with everything the inference found out about it.
pub struct Analysed {
    pub kernel: kernel::Kernel,
    pub inferred: infer::Inferred,
}

pub fn analyse(f: ItemFn) -> Result<Analysed, Vec<Error>> {
    let kernel = kernel::parse(f)?;
    let inferred = infer::infer(&kernel)?;
    Ok(Analysed { kernel, inferred })
}

/// The items one `kernel fn` expands to.
pub fn expand_fn(f: ItemFn) -> Result<Vec<Item>, Vec<Error>> {
    let span = f.sig.ident.span();
    let a = analyse(f)?;
    let tokens = emit::expand(&a.kernel, &a.inferred)?;
    match verus_syn::parse2::<Items>(tokens.clone()) {
        Ok(items) => Ok(items.0),
        Err(e) => Err(vec![Error::new(
            span,
            format!("internal error: the kernel expansion does not parse: {}\n{}", e, tokens),
        )]),
    }
}

/// Replace every kernel among `items` (also inside inline modules) by its expansion.
/// A kernel with errors is removed; its errors are returned.
pub fn expand_items(items: Vec<Item>) -> (Vec<Item>, Vec<Error>) {
    let mut out = Vec::with_capacity(items.len());
    let mut errors = Vec::new();
    for item in items {
        match item {
            Item::Fn(f) if kernel::is_kernel(&f) => match expand_fn(f) {
                Ok(mut new) => out.append(&mut new),
                Err(mut e) => errors.append(&mut e),
            },
            Item::Mod(mut m) => {
                if let Some((brace, content)) = m.content.take() {
                    let (content, mut e) = expand_items(content);
                    errors.append(&mut e);
                    m.content = Some((brace, content));
                }
                out.push(Item::Mod(m));
            }
            other => out.push(other),
        }
    }
    (out, errors)
}

/// Every kernel among `items`, as written (for `emit-cuda`: the twin does not depend on
/// the inference).
pub fn parse_items(items: &[Item]) -> Vec<Result<kernel::Kernel, Vec<Error>>> {
    let mut out = Vec::new();
    for item in items {
        match item {
            Item::Fn(f) if kernel::is_kernel(f) => out.push(kernel::parse(f.clone())),
            Item::Mod(m) => {
                if let Some((_, content)) = &m.content {
                    out.extend(parse_items(content));
                }
            }
            _ => {}
        }
    }
    out
}

/// Every kernel among `items`, analysed (for the exports of the command-line tool).
pub fn analyse_items(items: &[Item]) -> Vec<Result<Analysed, Vec<Error>>> {
    let mut out = Vec::new();
    for item in items {
        match item {
            Item::Fn(f) if kernel::is_kernel(f) => out.push(analyse(f.clone())),
            Item::Mod(m) => {
                if let Some((_, content)) = &m.content {
                    out.extend(analyse_items(content));
                }
            }
            _ => {}
        }
    }
    out
}

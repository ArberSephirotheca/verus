//! A small printer for token streams of Verus code, used by `gpu-kernel expand`.
//!
//! `verus_prettyplease` prints the Rust part of an item and drops the Verus part (modes,
//! `requires`, `invariant`), so it cannot show an expansion. This printer keeps every token;
//! it only decides where lines break and where spaces go. Its output is meant to be read and
//! to be accepted by Verus, not to be pretty.

use proc_macro2::{Delimiter, Spacing, TokenStream, TokenTree};

const CLAUSES: &[&str] = &["requires", "ensures", "invariant", "decreases", "recommends"];
const KEYWORDS: &[&str] = &[
    "if",
    "while",
    "for",
    "in",
    "match",
    "return",
    "let",
    "else",
    "as",
    "mut",
    "fn",
    "spec",
    "proof",
    "open",
    "pub",
    "impl",
    "struct",
    "use",
    "exists",
    "forall",
    "assert",
    "by",
    "loop",
    "where",
    "dyn",
    "ref",
    "move",
    "invariant",
    "requires",
    "ensures",
    "decreases",
    "recommends",
    "choose",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Prev {
    /// Start of a line.
    Start,
    Word,
    Keyword,
    /// An operator that is followed by a space: binary operators, `,`, `:`, `=`.
    Op,
    /// An operator that is not: `.`, `::`, `#`, a unary operator, the `'` of a lifetime.
    Tight,
    Open,
    Close,
}

struct Printer {
    out: String,
    prev: Prev,
    prev_text: String,
}

impl Printer {
    fn newline(&mut self, indent: usize) {
        while self.out.ends_with(' ') {
            self.out.pop();
        }
        if !self.out.ends_with('\n') && !self.out.is_empty() {
            self.out.push('\n');
        }
        for _ in 0..indent {
            self.out.push_str("    ");
        }
        self.prev = Prev::Start;
        self.prev_text.clear();
    }

    fn emit(&mut self, space: bool, text: &str, now: Prev) {
        if space && !matches!(self.prev, Prev::Start | Prev::Tight | Prev::Open) {
            self.out.push(' ');
        }
        self.out.push_str(text);
        self.prev = now;
        self.prev_text = text.to_string();
    }

    fn op(&mut self, op: &str) {
        let unary_position =
            matches!(self.prev, Prev::Start | Prev::Op | Prev::Open | Prev::Keyword);
        let space = match op {
            "," | ";" | "." | "?" | ":" | "::" | "@" => false,
            ".." | "..=" => self.prev_text == ",",
            "!" => self.prev != Prev::Word,
            _ => true,
        };
        let now = match op {
            "." | "::" | "#" | ".." | "..=" | "'" => Prev::Tight,
            "!" if self.prev == Prev::Word => Prev::Word, // the `!` of a macro call
            "!" if self.prev_text == "#" => Prev::Tight,
            "!" | "&" | "-" | "*" if unary_position => Prev::Tight,
            _ => Prev::Op,
        };
        self.emit(space, op, now);
    }

    fn stream(&mut self, ts: TokenStream, indent: usize) {
        let tokens: Vec<TokenTree> = ts.into_iter().collect();
        let mut n = 0;
        while n < tokens.len() {
            match &tokens[n] {
                TokenTree::Punct(p) => {
                    // a run of joint punctuation is one operator: `==>`, `&&`, `::`, `->`
                    let mut op = String::from(p.as_char());
                    let mut spacing = p.spacing();
                    while spacing == Spacing::Joint && p.as_char() != '\'' {
                        match tokens.get(n + 1) {
                            // the `'` of a lifetime starts a token of its own
                            Some(TokenTree::Punct(q)) if q.as_char() != '\'' => {
                                op.push(q.as_char());
                                spacing = q.spacing();
                                n += 1;
                            }
                            _ => break,
                        }
                    }
                    self.op(&op);
                    if op == ";" {
                        self.newline(indent);
                    }
                }
                TokenTree::Group(g) if g.delimiter() == Delimiter::Brace => {
                    self.emit(true, "{", Prev::Open);
                    if !g.stream().is_empty() {
                        self.newline(indent + 1);
                        self.stream(g.stream(), indent + 1);
                        self.newline(indent);
                    }
                    self.out.push('}');
                    self.prev = Prev::Close;
                    self.prev_text = "}".to_string();
                    // stay on the line for `} else`, `};`, `},`, `})`, `}.`
                    let stay = match tokens.get(n + 1) {
                        Some(TokenTree::Ident(i)) => i == "else",
                        Some(TokenTree::Punct(p)) => matches!(p.as_char(), ';' | ',' | '.' | '?'),
                        _ => false,
                    };
                    if !stay && n + 1 < tokens.len() {
                        self.newline(indent);
                    }
                }
                TokenTree::Group(g) => {
                    let (open, close) = match g.delimiter() {
                        Delimiter::Parenthesis => ("(", ")"),
                        Delimiter::Bracket => ("[", "]"),
                        _ => ("", ""),
                    };
                    let attribute = self.prev_text == "#"
                        || (self.prev_text == "!" && self.prev == Prev::Tight);
                    let attached =
                        matches!(self.prev, Prev::Word | Prev::Close) || self.prev_text == ">";
                    self.emit(!attached, open, Prev::Open);
                    self.stream(g.stream(), indent + 1);
                    self.out.push_str(close);
                    self.prev = Prev::Close;
                    self.prev_text = close.to_string();
                    if attribute {
                        self.newline(indent);
                    }
                }
                TokenTree::Ident(i) => {
                    let text = i.to_string();
                    if CLAUSES.contains(&text.as_str()) && self.prev != Prev::Start {
                        self.newline(indent + 1);
                    }
                    let kind =
                        if KEYWORDS.contains(&text.as_str()) { Prev::Keyword } else { Prev::Word };
                    self.emit(true, &text, kind);
                }
                TokenTree::Literal(l) => self.emit(true, &l.to_string(), Prev::Word),
            }
            n += 1;
        }
    }
}

pub fn pretty(ts: TokenStream) -> String {
    let mut p = Printer { out: String::new(), prev: Prev::Start, prev_text: String::new() };
    p.stream(ts, 0);
    p.newline(0);
    p.out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The printed text lexes to the same tokens (compared without their spacing).
    fn roundtrip(src: &str) {
        fn flat(ts: TokenStream, out: &mut Vec<String>) {
            for tt in ts {
                match tt {
                    TokenTree::Group(g) => {
                        out.push(format!("{:?}(", g.delimiter()));
                        flat(g.stream(), out);
                        out.push(")".to_string());
                    }
                    other => out.push(other.to_string()),
                }
            }
        }
        let ts: TokenStream = src.parse().unwrap();
        let printed = pretty(ts.clone());
        let again: TokenStream =
            printed.parse().unwrap_or_else(|e| panic!("does not lex: {}\n{}", e, printed));
        let (mut a, mut b) = (Vec::new(), Vec::new());
        flat(ts, &mut a);
        flat(again, &mut b);
        assert_eq!(a, b, "{}", printed);
    }

    #[test]
    fn printing_keeps_the_tokens() {
        roundtrip("pub open spec fn f(&self, l: Launch, i: int) -> bool { a ==> b &&& c != d }");
        roundtrip(
            "fn g<'a>(x: &'a Buf) requires 0 < n <= 4, ensures r == x@.len(), { if a { b } else { c }; x.y::<u32>(1) }",
        );
        roundtrip(
            "while th.uniform_block(r < n) invariant r <= n, decreases n - r, { th@ == (State { bp: 2 * r, ..old(th)@ }); }",
        );
        roundtrip("#[verifier::loop_isolation(false)] impl<'a> Kernel for saxpy<'a> { }");
        roundtrip("let v = !a && -b < c || x[i] >= y.0;");
        roundtrip(
            "exists|r: int| #![trigger self.f(l, r)] self.f(l, r) && bp == (2int * (r as int)) && i == (-3int)",
        );
    }

    #[test]
    fn binary_operators_are_spaced() {
        let ts: TokenStream = "a && b == *c - d".parse().unwrap();
        assert_eq!(pretty(ts), "a && b == *c - d\n");
        let ts: TokenStream = "x: &'a Buf, y: &mut T".parse().unwrap();
        assert_eq!(pretty(ts), "x: &'a Buf, y: &mut T\n");
    }
}

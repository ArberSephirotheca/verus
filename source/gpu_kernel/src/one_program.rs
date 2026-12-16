//! One program for two compilers. TRUSTED.
//!
//! `gpu/x run` gives the file with the kernels to rustc for the device, and to Verus, which
//! verifies it and compiles it for the host. A file can be another program for each of them
//! (`#[cfg(target_arch = "nvptx64")]`), and then the kernel that runs is not the one that was
//! verified. This refuses every word by which a program can ask what it is compiled for, and
//! every second file, which nobody would have looked at.
//!
//! It reads tokens, not text: a comment or a string is never taken for code, nor code for one. A
//! word is refused wherever it stands, also as the name of a variable, because `use core::cfg as
//! c;` gives a macro another name.

use crate::kernel::Error;
use proc_macro2::{Delimiter, TokenStream, TokenTree};

/// Words that tell the two compilers apart, or Verus from the compiler that runs after it.
const ASKS: [&str; 4] = ["cfg", "cfg_attr", "cfg_match", "cfg_select"];
/// Another file.
const LOADS: [&str; 1] = ["include"];
/// What differs between the two targets, or between the two commands, without `cfg`: the
/// variables of the build, the path of the crate, the C types (`core::ffi::c_char` has a sign on
/// one target and none on the other), the operations of one processor.
const DIFFERS: [&str; 6] = ["env", "option_env", "module_path", "type_name", "ffi", "arch"];

/// What is wrong with a file of the program. `both`: the file is compiled for the device and for
/// the host (otherwise for the host alone, where the words of `DIFFERS` mean one thing).
pub fn check(tokens: TokenStream, both: bool) -> Vec<Error> {
    let mut errors = Vec::new();
    walk(tokens, both, &mut errors);
    errors
}

fn walk(tokens: TokenStream, both: bool, errors: &mut Vec<Error>) {
    let tokens: Vec<TokenTree> = tokens.into_iter().collect();
    for (i, t) in tokens.iter().enumerate() {
        match t {
            TokenTree::Group(g) => walk(g.stream(), both, errors),
            TokenTree::Ident(id) => {
                let word = id.to_string();
                let word = word.strip_prefix("r#").unwrap_or(&word);
                let asks = ASKS.contains(&word) || both && DIFFERS.contains(&word);
                if asks || LOADS.contains(&word) {
                    errors.push(Error::new(id.span(), format!(
                        "`{word}`: the host and the device have to be built from one program, so this word is refused \
                         (if it is the name of something of yours, rename it)")));
                }
                // (only `mod NAME { .. }`: a macro can write the `;` behind a name it is given)
                let here = matches!(
                    (tokens.get(i + 1), tokens.get(i + 2)),
                    (Some(TokenTree::Ident(_)), Some(TokenTree::Group(g))) if g.delimiter() == Delimiter::Brace
                );
                if word == "mod" && !here {
                    let msg = "a module in another file: a program is one file with kernels and at most one with the host";
                    errors.push(Error::new(id.span(), msg));
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    fn words(src: &str, both: bool) -> Vec<String> {
        let errors = check(TokenStream::from_str(src).unwrap(), both);
        errors.iter().map(|e| e.msg.split(':').next().unwrap().to_string()).collect()
    }

    #[test]
    fn refused() {
        for src in [
            "#[cfg(target_arch = \"nvptx64\")] fn f() {}",
            "#![cfg_attr(x, y)]",
            "fn f() { if cfg!(x) {} }",
            "use core::cfg as c;",
            "fn f() { r#cfg!(x) }",
            "const A: char = '\"'; #[cfg(x)] fn f() {} const B: char = '\"';",
            "#/**/[/**/cfg/**/(x)] fn f() {}",
            "macro_rules! m { () => { #[cfg(x)] fn f() {} } }",
            "include!(\"x.rs\");",
            "#[path = \"x.rs\"] mod m;",
            "mod /* here */ r#m;",
            "macro_rules! m { ($x:ident) => { mod $x; } }",
            "m!(mod);",
        ] {
            assert_eq!(words(src, true).len(), 1, "{src}");
            assert_eq!(words(src, false).len(), 1, "{src}");
        }
        for src in [
            "fn f() -> u32 { core::ffi::c_char::MAX as u32 }",
            "fn f() -> bool { option_env!(\"X\").is_some() }",
            "use core::any::type_name as n;",
        ] {
            assert_eq!(words(src, true).len(), 1, "{src}");
            assert_eq!(words(src, false).len(), 0, "{src}");
        }
    }

    #[test]
    fn accepted() {
        for src in [
            "// #[cfg(x)]\n/* include!(\"x\") */ fn f() {}",
            "const S: &str = \"#[cfg(x)] mod m;\"; const R: &str = r#\"cfg!(x)\"#;",
            "mod m { fn f() {} }",
            "fn f(config: u32, environment: u32) {}",
        ] {
            assert_eq!(words(src, true).len(), 0, "{src}");
        }
    }
}

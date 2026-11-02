//! R-9: the HTTP and application layers authenticate only through
//! `app::identity::api_auth`; the P2 virtual-key `Authenticator` is its internal building block.
//! Calls of `authenticate_admin` are not matched: the `ApiAuthentication` trait has a method of
//! that name, so a direct use of the P2 type is caught by its name or its `authenticate` call.

use std::path::{Path, PathBuf};

use litellm_test_suite::workspace_root;

const SCANNED: [&str; 2] = ["crates/api-http/src", "crates/app/src"];
const ALLOWED_FILE: &str = "crates/app/src/identity/api_auth.rs";
const ALLOWED_DIR: &str = "crates/app/src/auth/";

fn rust_files(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .flat_map(|path| {
            if path.is_dir() {
                rust_files(&path)
            } else if path.extension().is_some_and(|e| e == "rs") {
                vec![path]
            } else {
                Vec::new()
            }
        })
        .collect()
}

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// `word` as a whole identifier in `line`.
fn names(line: &str, word: &str) -> bool {
    line.match_indices(word).any(|(at, _)| {
        let before = line[..at].chars().next_back();
        let after = line[at + word.len()..].chars().next();
        !before.is_some_and(is_ident_char) && !after.is_some_and(is_ident_char)
    })
}

/// Code lines (not `//` comments) that name the P2 type or call its inference method.
fn offending_lines(text: &str) -> Vec<String> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.starts_with("//"))
        .filter(|line| names(line, "Authenticator") || line.contains(".authenticate("))
        .map(str::to_owned)
        .collect()
}

fn relative(path: &Path, root: &Path) -> String {
    path.strip_prefix(root)
        .unwrap()
        .to_string_lossy()
        .replace('\\', "/")
}

#[test]
fn only_api_auth_calls_the_virtual_key_authenticator() {
    let root = workspace_root();
    let files: Vec<(String, String)> = SCANNED
        .iter()
        .flat_map(|dir| rust_files(&root.join(dir)))
        .map(|path| {
            let text = std::fs::read_to_string(&path).unwrap();
            (relative(&path, &root), text)
        })
        .collect();
    assert!(files.iter().any(|(path, _)| path == ALLOWED_FILE));

    let flagged: Vec<(String, Vec<String>)> = files
        .iter()
        .map(|(path, text)| (path.clone(), offending_lines(text)))
        .filter(|(_, lines)| !lines.is_empty())
        .collect();
    // The detector is live: the one allowed caller is found.
    assert!(
        flagged.iter().any(|(path, _)| path == ALLOWED_FILE),
        "{flagged:?}"
    );
    let outside: Vec<&(String, Vec<String>)> = flagged
        .iter()
        .filter(|(path, _)| path != ALLOWED_FILE && !path.starts_with(ALLOWED_DIR))
        .collect();
    assert!(outside.is_empty(), "{outside:#?}");
}

#[test]
fn the_detector_ignores_the_api_authenticator_and_comments() {
    assert!(offending_lines("use crate::auth::Authenticator;").len() == 1);
    assert!(offending_lines("self.keys.authenticate(creds, ip).await").len() == 1);
    assert!(offending_lines("let a: ApiAuthenticator<P> = x;").is_empty());
    assert!(offending_lines("/// the P2 `Authenticator` stays internal").is_empty());
    assert!(offending_lines("auth.authenticate_inference(c, &ctx).await").is_empty());
    assert!(offending_lines("auth.authenticate_admin(c, &ctx).await").is_empty());
}

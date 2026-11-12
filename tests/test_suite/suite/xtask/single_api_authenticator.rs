//! R-9 (ruling E-T9p-1): the HTTP and application layers authenticate only through
//! `app::identity::api_auth`; the P2 virtual-key `Authenticator` is its internal building block.
//! Its methods carry unique names (`authenticate_key`, `authenticate_key_admin`, `authenticate_key_for`), so whole
//! identifier matches catch a direct use whatever the receiver, type alias or call syntax, while
//! other `authenticate` methods (the `ApiAuthentication` trait, sessions) stay free.

use std::path::{Path, PathBuf};

use litellm_test_suite::workspace_root;

const SCANNED: [&str; 2] = ["crates/api-http/src", "crates/app/src"];
const ALLOWED_FILE: &str = "crates/app/src/identity/api_auth.rs";
const ALLOWED_DIR: &str = "crates/app/src/auth/";
const P2_NAMES: [&str; 4] = [
    "Authenticator",
    "authenticate_key",
    "authenticate_key_admin",
    "authenticate_key_for",
];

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

/// Code lines (not `//` comments) that name the P2 type or one of its methods.
fn offending_lines(text: &str) -> Vec<String> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.starts_with("//"))
        .filter(|line| P2_NAMES.iter().any(|word| names(line, word)))
        .map(str::to_owned)
        .collect()
}

/// The files (workspace-relative paths) outside the allowed module that use the P2 type.
fn violations(files: &[(String, String)]) -> Vec<(String, Vec<String>)> {
    files
        .iter()
        .filter(|(path, _)| path != ALLOWED_FILE && !path.starts_with(ALLOWED_DIR))
        .map(|(path, text)| (path.clone(), offending_lines(text)))
        .filter(|(_, lines)| !lines.is_empty())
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
    // The detector is live: the one allowed caller uses the P2 type.
    let allowed = files.iter().find(|(path, _)| path == ALLOWED_FILE).unwrap();
    assert!(!offending_lines(&allowed.1).is_empty());
    let outside = violations(&files);
    assert!(outside.is_empty(), "{outside:#?}");
}

fn file(path: &str, text: &str) -> (String, String) {
    (path.to_owned(), text.to_owned())
}

#[test]
fn flags_authenticate_key_for_outside_allowed_paths() {
    let outside = "crates/app/src/mcp/authz.rs";
    let files = [
        file(
            outside,
            "let p = keys.authenticate_key_for(&creds, ip, KeyScope::Mcp).await?;",
        ),
        file(
            "crates/app/src/mcp/other.rs",
            "let p = api.authenticate_mcp(&creds, &ctx).await?;",
        ),
        file(
            "crates/app/src/auth/mod.rs",
            "self.authenticate_key_for(creds, ip, KeyScope::Inference)",
        ),
        file(
            ALLOWED_FILE,
            "self.keys.authenticate_key_for(creds, ip, required)",
        ),
    ];
    let found = violations(&files);
    let paths: Vec<&str> = found.iter().map(|(path, _)| path.as_str()).collect();
    assert_eq!(paths, [outside], "{found:#?}");
}

#[test]
fn the_detector_flags_direct_and_aliased_calls_outside_the_auth_module() {
    let direct = "crates/api-http/src/inference.rs";
    let aliased = "crates/api-http/src/admin/extract.rs";
    let files = [
        file(direct, "let p = keys.authenticate_key(&creds, ip).await?;"),
        file(
            aliased,
            "fn admin(k: &Arc<KeyAuth<P, L, C, G>>) {\n    k.authenticate_key_admin(&creds, ip)\n}",
        ),
        file(
            "crates/app/src/inference/pipeline.rs",
            "let p = Authenticator::authenticate_key(&keys, &creds, ip);",
        ),
        file(
            "crates/api-http/src/admin/session.rs",
            "let user = sessions.authenticate(&cookie).await?;\n\
             // keys.authenticate_key_admin(c, ip) in a comment\n\
             let a: ApiAuthenticator<P, L, C, G> = api;\n\
             auth.authenticate_inference(c, &ctx).await?;\n\
             auth.authenticate_admin(c, &ctx).await?;",
        ),
        file(
            "crates/app/src/auth/alias.rs",
            "pub type KeyAuth<P, L, C, G> = Authenticator<P, L, C, G>;",
        ),
        file(
            ALLOWED_FILE,
            "self.keys.authenticate_key(creds, ctx.client_ip).await",
        ),
    ];
    let found = violations(&files);
    let paths: Vec<&str> = found.iter().map(|(path, _)| path.as_str()).collect();
    assert_eq!(
        paths,
        [direct, aliased, "crates/app/src/inference/pipeline.rs"],
        "{found:#?}"
    );
    assert_eq!(
        found[1].1,
        ["k.authenticate_key_admin(&creds, ip)".to_owned()]
    );
}

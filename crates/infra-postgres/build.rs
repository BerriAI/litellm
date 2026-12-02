//! Embeds the SHA-256 of `scripts/schema.sql` so the binary knows which schema it was built for,
//! and writes the schema body `db init` applies (the file without its trailing psql statement).

use std::error::Error;
use std::path::Path;

use sha2::{Digest, Sha256};

/// The last statement of `scripts/schema.sql`: it uses a psql variable and cannot run through the
/// server, so `db init` writes `schema_meta` itself with the hash computed here.
const TRAILING_PSQL_STATEMENT: &str =
    "INSERT INTO schema_meta (id, schema_sha256) VALUES (1, :'schema_sha256');";

fn main() -> Result<(), Box<dyn Error>> {
    let schema = Path::new(&std::env::var("CARGO_MANIFEST_DIR")?).join("../../scripts/schema.sql");
    let bytes = std::fs::read(&schema)?;
    let digest = Sha256::digest(&bytes);
    println!(
        "cargo:rustc-env=LITELLM_SCHEMA_SHA256={}",
        hex::encode(digest)
    );
    let text = String::from_utf8(bytes)?;
    let trimmed = text.trim_end();
    let body = trimmed
        .strip_suffix(TRAILING_PSQL_STATEMENT)
        .ok_or("scripts/schema.sql must end with the statement `INSERT INTO schema_meta (id, schema_sha256) VALUES (1, :'schema_sha256');`")?;
    if body.contains(":'schema_sha256'") {
        return Err("scripts/schema.sql uses the psql variable before its last statement".into());
    }
    let out = Path::new(&std::env::var("OUT_DIR")?).join("schema_body.sql");
    std::fs::write(out, body.trim_end())?;
    println!("cargo:rerun-if-changed=../../scripts/schema.sql");
    Ok(())
}

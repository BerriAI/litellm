//! Embeds the SHA-256 of `scripts/schema.sql` so the binary knows which schema it was built for.

use std::error::Error;
use std::path::Path;

use sha2::{Digest, Sha256};

fn main() -> Result<(), Box<dyn Error>> {
    let schema = Path::new(&std::env::var("CARGO_MANIFEST_DIR")?).join("../../scripts/schema.sql");
    let digest = Sha256::digest(std::fs::read(&schema)?);
    println!(
        "cargo:rustc-env=LITELLM_SCHEMA_SHA256={}",
        hex::encode(digest)
    );
    println!("cargo:rerun-if-changed=../../scripts/schema.sql");
    Ok(())
}

use std::path::Path;

fn main() {
    let checkout = Path::new("../../../packaging/litellm-runtime/pyproject.toml");
    let manifest = if checkout.is_file() {
        checkout
    } else {
        Path::new("../../../../pyproject.toml")
    };
    println!("cargo:rerun-if-changed={}", manifest.display());
    let contents = std::fs::read_to_string(manifest).expect("read runtime pyproject.toml");
    let project = contents
        .parse::<toml::Table>()
        .expect("parse runtime pyproject.toml");
    assert_eq!(project["project"]["name"].as_str(), Some("litellm-runtime"));
    let version = project["project"]["version"]
        .as_str()
        .expect("runtime version")
        .parse::<pep440_rs::Version>()
        .expect("valid runtime version");
    println!("cargo:rustc-env=LITELLM_RUNTIME_VERSION={version}");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-cdylib-link-arg=-undefined");
        println!("cargo:rustc-cdylib-link-arg=dynamic_lookup");
    }
}

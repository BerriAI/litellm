use std::fs;

const PYPROJECT: &str = "../../../../pyproject.toml";

fn main() {
    println!("cargo:rerun-if-changed={PYPROJECT}");
    let version = fs::read_to_string(PYPROJECT)
        .ok()
        .and_then(|pyproject| {
            pyproject.lines().find_map(|line| {
                Some(
                    line.strip_prefix("version = \"")?
                        .strip_suffix('"')?
                        .to_owned(),
                )
            })
        })
        .unwrap_or_else(|| "unknown".to_owned());
    println!("cargo:rustc-env=LITELLM_VERSION={version}");
}

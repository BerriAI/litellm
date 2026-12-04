//! Generates the Riva ASR gRPC client and server code from the vendored protos in
//! `proto/riva/proto` (NVIDIA `nvidia-riva/common`, MIT, commit
//! 09764438d0c3d950a2c1def7b514a976668941e5, taken unchanged). `protoc` comes from
//! `protoc-bin-vendored`, so building needs neither a system `protoc` nor the network. The server
//! code is generated for the fake Riva server of the tests.

use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let protoc = protoc_bin_vendored::protoc_bin_path()?;
    let root = PathBuf::from("proto");
    let files = ["riva_asr.proto", "riva_audio.proto", "riva_common.proto"]
        .map(|name| root.join("riva").join("proto").join(name));
    let mut config = prost_build::Config::new();
    config.protoc_executable(protoc);
    tonic_prost_build::configure()
        .build_client(true)
        .build_server(true)
        .compile_with_config(config, &files, &[root])?;
    println!("cargo:rerun-if-changed=proto");
    Ok(())
}

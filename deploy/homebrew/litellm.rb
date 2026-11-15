class Litellm < Formula
  desc "Command line client for the LiteLLM gateway"
  homepage "https://github.com/BerriAI/litellm"
  version "@VERSION@"
  license "MIT"

  on_macos do
    on_arm do
      url "https://github.com/BerriAI/litellm/releases/download/v@VERSION@/litellm-@VERSION@-aarch64-apple-darwin.tar.gz"
      sha256 "@SHA256_AARCH64_APPLE_DARWIN@"
    end
    on_intel do
      url "https://github.com/BerriAI/litellm/releases/download/v@VERSION@/litellm-@VERSION@-x86_64-apple-darwin.tar.gz"
      sha256 "@SHA256_X86_64_APPLE_DARWIN@"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/BerriAI/litellm/releases/download/v@VERSION@/litellm-@VERSION@-aarch64-unknown-linux-musl.tar.gz"
      sha256 "@SHA256_AARCH64_UNKNOWN_LINUX_MUSL@"
    end
    on_intel do
      url "https://github.com/BerriAI/litellm/releases/download/v@VERSION@/litellm-@VERSION@-x86_64-unknown-linux-musl.tar.gz"
      sha256 "@SHA256_X86_64_UNKNOWN_LINUX_MUSL@"
    end
  end

  def install
    bin.install "litellm"
    bin.install_symlink "litellm" => "lite"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/litellm --version")
    refute_empty shell_output("#{bin}/litellm completion bash")
  end
end

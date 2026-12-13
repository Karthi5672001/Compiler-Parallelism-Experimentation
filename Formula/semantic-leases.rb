# Homebrew formula for Semantic Leases (source build).
#
# Install from this repository checkout (or a release tarball):
#   brew install --build-from-source ./Formula/semantic-leases.rb
#
# Distribution decision (2026-12-12): source builds only. No
# notarization/signing of binaries until binary distribution is
# explicitly decided; this formula builds everything locally.
# TODO(maintainer): add a LICENSE file to the repository and a
# `license` stanza here before publishing to a tap.
class SemanticLeases < Formula
  desc "Runtime-validated execution permissions for indirect-update loops"
  homepage "https://github.com/Karthi5672001/Compiler-Parallelism-Experimentation"
  url "https://github.com/Karthi5672001/Compiler-Parallelism-Experimentation/releases/download/v2026.12.12/semantic-leases-20261212.tar.gz"
  version "2026.12.12"
  # TODO: update when the release asset is uploaded
  # (scripts/package_release.sh prints the SHA-256).
  sha256 "64ee2a9141348dcd8cd4937953c0f5106861701fc698c7e3346a09fe7084a5f0"

  depends_on "cmake" => :build
  depends_on "ninja" => :build
  depends_on "llvm"
  depends_on "libomp"
  depends_on "nlohmann-json"

  def install
    llvm_bin = Formula["llvm"].opt_bin

    # The release tarball wraps everything in export_latest/
    # (llvm/ layout inside; build_llvm_plugin.sh discovers either).
    cd "export_latest" do
      ENV["LLVM_BIN"] = llvm_bin
      system "bash", "scripts/build_llvm_plugin.sh"

      # Runtime + C ABI shared library.
      system "cmake", "-S", "semantic-leases-v5_16", "-B", "build",
             "-DCMAKE_BUILD_TYPE=Release", "-G", "Ninja",
             "-DLLVM_BIN=#{llvm_bin}"
      system "cmake", "--build", "build", "-j"
      lib.install "build/libsemantic_leases.dylib"

      # Driver tree (scripts + runtime sources for the driver's
      # runtime-archive cache + headers), preserved as one layout so
      # semantic-leases-clang's ROOT resolution keeps working.
      libexec.install "scripts"
      libexec.install "semantic-leases-v5_16"
      libexec.install "llvm"
      include.install "semantic-leases-v5_16/include" => "semantic-leases"
    end
    bin.install_symlink libexec/"scripts/semantic-leases-clang.sh" => "semantic-leases-clang"
  end

  test do
    assert_match "usage: semantic-leases-clang.sh",
                 shell_output("#{bin}/semantic-leases-clang --help")
  end

  def caveats
    <<~EOS
      The driver needs the LLVM plugin built by this formula; it is
      installed under #{opt_libexec}/llvm. Contract signing is
      opt-in via SEMANTIC_LEASES_CONTRACT_KEY (see COMPILER_ABI.md).
      Metal execution requires an Apple Silicon Mac; other backends
      (CPU, near-memory model) work everywhere.
    EOS
  end
end

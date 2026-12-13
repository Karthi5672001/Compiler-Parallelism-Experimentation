# Homebrew formula for Semantic Leases (source build).
#
# Install from this repository checkout (or a release tarball):
#   brew install --build-from-source "$PWD/Formula/semantic-leases.rb"
# (absolute path: recent Homebrew parses relative formula paths as
# tap references; a local tap works too:
#   brew install --build-from-source karthi5672001/sl/semantic-leases)
#
# Distribution decision (2026-12-12): source builds only. No
# notarization/signing of binaries until binary distribution is
# explicitly decided; this formula builds everything locally.
class SemanticLeases < Formula
  desc "Runtime-validated execution permissions for indirect-update loops"
  homepage "https://github.com/Karthi5672001/Compiler-Parallelism-Experimentation"
  url "https://github.com/Karthi5672001/Compiler-Parallelism-Experimentation/releases/download/v2026.12.12/semantic-leases-20261212.tar.gz"
  version "2026.12.12"
  license "Apache-2.0"
  sha256 "5c3cf94c0db4a66e5127c3ef258d30ad887cfacdf25689eefe492811aa477294"

  depends_on "cmake" => :build
  depends_on "ninja" => :build
  depends_on "llvm"
  depends_on "libomp"
  depends_on "nlohmann-json"

  def install
    llvm_bin = Formula["llvm"].opt_bin

    # The release tarball wraps everything in a single top-level
    # export_latest/ directory, which Homebrew stages directly as
    # the build directory (no extra cd). llvm/ layout inside;
    # build_llvm_plugin.sh discovers compiler/ or llvm/.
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
    # Headers via cp -R, NOT include.install: current Homebrew's
    # install DSL *moves* source trees (include.install consumed
    # libexec/.../include, after which the driver could not find
    # semantic_leases.hpp under libexec). cp -R leaves the libexec
    # tree complete for the driver's runtime-archive cache.
    (include/"semantic-leases").mkpath
    system "cp", "-R", libexec/"semantic-leases-v5_16/include",
           include/"semantic-leases"
    # The driver script is 0644 in git/tarball; the bin symlink
    # target must be executable (test block caught this).
    chmod 0755, libexec/"scripts/semantic-leases-clang.sh"
    # NOTE: do not bin.install libexec/scripts/llvm_env.sh here --
    # bin.install consumes the source file, and the driver
    # (which canonicalises its symlink) sources llvm_env.sh from
    # libexec/scripts/ where libexec.install placed it.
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
      opt-in via SEMANTIC_LEASES_CONTRACT_KEY (see docs/COMPILER_ABI.md).
      Metal execution requires an Apple Silicon Mac; other backends
      (CPU, near-memory model) work everywhere.
    EOS
  end
end

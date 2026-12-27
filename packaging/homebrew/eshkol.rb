# typed: false
# frozen_string_literal: true

# Homebrew formula for Eshkol
#
# Installs the prebuilt, self-contained Eshkol SDK for macOS (arm64/x86_64)
# and Linux (arm64/x86_64) from GitHub Releases so `brew install eshkol`
# finishes in seconds without pulling a 1.5 GB LLVM toolchain or compiling
# from source.
#
# This file is the canonical formula; it is mirrored to the
# tsotchke/homebrew-eshkol tap via scripts/update-homebrew-formula.sh.
#
# Usage:
#   brew tap tsotchke/eshkol
#   brew install eshkol
#
class Eshkol < Formula
  desc "Functional programming language with HoTT types and compiler-native autodiff"
  homepage "https://eshkol.ai"
  version "1.4.0"
  license "MIT"

  on_macos do
    on_arm do
      url "https://github.com/tsotchke/eshkol/releases/download/v1.4.0-connection/eshkol-v1.4.0-connection-macos-arm64-lite.tar.gz"
      sha256 "63dc32138bb78aeea15d6a2f99bca91dc4235605ee8870d0709ce3d11ecdc1f5"
    end

    on_intel do
      url "https://github.com/tsotchke/eshkol/releases/download/v1.4.0-connection/eshkol-v1.4.0-connection-macos-x64-lite.tar.gz"
      sha256 "5b597c41e124dd3af55b2d7e59156122167fa0eafe0b3da3c79974bd724255cd"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/tsotchke/eshkol/releases/download/v1.4.0-connection/eshkol-v1.4.0-connection-linux-arm64-lite.tar.gz"
      sha256 "2140b4f4bcd53ce9fb40fe41a14f9293b620423e495e8bdb9518903cb9d3277f"
    end

    on_intel do
      url "https://github.com/tsotchke/eshkol/releases/download/v1.4.0-connection/eshkol-v1.4.0-connection-linux-x64-lite.tar.gz"
      sha256 "fcbd5352cf0189e146cf0b635065ce364cef0f5bfd9f08d955a645a25efc3e7b"
    end
  end

  def install
    # Prebuilt SDK tarballs unpack with bin/, lib/, share/, and (v1.4.1+)
    # include/ + lib/pkgconfig/ at the archive root. Binaries carry
    # @executable_path/../lib/eshkol/runtime-deps ($ORIGIN/../lib/eshkol/runtime-deps
    # on Linux), so installing directly into prefix preserves full relocatability.
    bin.install Dir["bin/*"]
    lib.install Dir["lib/*"] if Dir.exist?("lib")
    share.install Dir["share/*"] if Dir.exist?("share")
    include.install Dir["include/*"] if Dir.exist?("include")

    %w[README.md LICENSE CHANGELOG.md RELEASE_NOTES.md THIRD_PARTY_NOTICES.md].each do |doc_file|
      doc.install doc_file if File.exist?(doc_file)
    end
    (doc/"licenses").install Dir["licenses/*"] if Dir.exist?("licenses")
  end

  def caveats
    <<~EOS
      Eshkol has been installed!

      To start the interactive REPL:
        eshkol-repl

      To compile and run a program:
        eshkol-run yourfile.esk

      Documentation: https://eshkol.ai/
    EOS
  end

  test do
    # Basic JIT execution.
    assert_equal "42", shell_output("#{bin}/eshkol-run -e '(display (+ 19 23))'").strip

    # Basic AOT compilation + execution.
    (testpath/"hello.esk").write('(display "Hello, World!")(newline)')
    system bin/"eshkol-run", "hello.esk"
    assert_path_exists testpath/"a.out"
    assert_equal "Hello, World!", shell_output("#{testpath}/a.out").strip

    # (require …) must resolve against the installed module tree, and the runtime
    # archive must link cleanly.
    (testpath/"mods.esk").write("(require stdlib)(display (length (list 1 2 3)))(newline)")
    system bin/"eshkol-run", "mods.esk", "-o", "mods"
    assert_equal "3", shell_output("#{testpath}/mods").strip
  end
end

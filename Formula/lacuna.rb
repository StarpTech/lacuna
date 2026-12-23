# Homebrew Formula Template for Lacuna
# After publishing to PyPI / GitHub Releases, update `url`, `sha256`, and `homepage`,
# then place this file inside your `homebrew-tap` repository under `Formula/lacuna.rb`.
class Lacuna < Formula
  include Language::Python::Virtualenv

  desc "100% pure-neural multilingual secret scanner & pipeable redactor CLI"
  homepage "https://github.com/leverage-computer/lacuna"
  url "https://files.pythonhosted.org/packages/source/l/lacuna-scanner/lacuna_scanner-1.0.2.tar.gz"
  sha256 "<REPLACE_WITH_SDIST_SHA256>"
  license "Apache-2.0"

  depends_on "python@3.12"

  def install
    virtualenv_create(libexec, "python3.12")
    system libexec/"bin/pip", "install", "--no-cache-dir", buildpath
    bin.install_symlink libexec/"bin/lacuna"
  end

  def caveats
    <<~EOS
      On first run, lacuna downloads the ~136 MB INT8 ONNX model from Hugging Face Hub
      into ~/.cache/lacuna/. To pre-download weights for offline use:
        lacuna download
    EOS
  end

  test do
    assert_match "lacuna", shell_output("#{bin}/lacuna --version")
  end
end

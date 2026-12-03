"""colab-dev: Local-feeling dev workflow over Google Colab runtimes."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("colab-dev")
except PackageNotFoundError:
    __version__ = "0.0.0+dev"

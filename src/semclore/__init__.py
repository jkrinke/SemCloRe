"""SemCloRe: extensible method/function and whole-file clone detection.

The package version is shared by the command line, report provenance and build
metadata. Importing the package performs no scanning, parser loading or network
access. Start with ``python -m semclore`` or the installed ``semclore`` command.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("semclore")
except PackageNotFoundError:
    __version__ = "1.1.0.dev0"

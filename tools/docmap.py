#!/usr/bin/env python3
"""Project map, code lookups and doc-health checks for agents and humans (stdlib only, Python >= 3.11).

Launcher for the docmap/ package that sits beside this file: copy both into a project (tools/docmap.py and tools/docmap/).
Run `python tools/docmap.py` for the commands; the usage text lives in docmap/cli.py.
"""
import importlib.util
import sys
from pathlib import Path

DOCMAP_VERSION = "6.2.2"  # the project-foundations release this copy came from; docmap/ctx.py carries the same (an eval checks)

_pkg = Path(__file__).resolve().parent / "docmap"
_spec = importlib.util.spec_from_file_location("_docmap", _pkg / "__init__.py", submodule_search_locations=[str(_pkg)])
package = importlib.util.module_from_spec(_spec)
sys.modules["_docmap"] = package  # a private name: this file is itself called docmap, so `import docmap` could find it
_spec.loader.exec_module(package)
from _docmap import *  # noqa: E402,F401,F403  re-export the package's names (evals load this file by path)

if __name__ == "__main__":
    package.main()

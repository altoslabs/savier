# Type stubs for CuPy

CuPy ships no type information (no `py.typed`; its core is compiled), and savier installs it only with the `gpu` extra.
These stubs give mypy the part of the CuPy and cupyx API that savier calls, with the signatures of CuPy 13 and 14, so mypy checks the GPU code with or without CuPy installed.
`[tool.mypy] mypy_path` in `pyproject.toml` points here; the wheel does not include this directory.
When savier calls more of CuPy, add the new names here.

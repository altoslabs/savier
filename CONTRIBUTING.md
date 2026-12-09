# Contributing to SAVIER

Thank you for your interest in SAVIER.
Bug reports, questions and pull requests are welcome.
Everyone who takes part follows the [Code of Conduct](https://github.com/altoslabs/savier/blob/main/CODE_OF_CONDUCT.md).

## Report a bug or ask a question

Open an issue at <https://github.com/altoslabs/savier/issues>.
Include the SAVIER version (`python -c "import savier; print(savier.__version__)"`), the command or code you ran, and the full error output.
Do not attach data that you are not allowed to share.

To report a security vulnerability, do not open a public issue.
Follow [SECURITY.md](SECURITY.md).

## Set up a development environment

```bash
git clone https://github.com/altoslabs/savier.git
cd savier
pip install -c .github/ci-constraints.txt -e '.[dev,all]'
```

The constraints file holds the exact versions of the checkers and stubs that CI uses.

## Run the checks

`.github/workflows/ci.yml` lists the checks that CI runs on each push to `main` and on each pull request.
Run the same commands before you push, for example the lint, type-check and test steps:

```bash
ruff check src tests typings
ruff format --check src tests typings
mypy src/savier tests
pytest -m "not gpu"
```

The CI job "Lowest direct dependency versions" runs the tests at the lowest versions that `pyproject.toml` allows.
Each CI job that runs mypy type-checks with the numpy minor version that the pinned `numpy-typing-compat` in `.github/ci-constraints.txt` allows.
The jobs "Type-check and tests" run the tests before they install the stubs, so the stubs do not limit the numpy version of the tests.
Dependabot (`.github/dependabot.yml`) proposes updates of the pinned actions and of `.github/ci-constraints.txt` each week.

## Run the GPU tests

CI runs on CPU only, so it runs none of the tests marked `gpu`.
A green CI run does not test the GPU path.
Run these tests by hand on a host with a CUDA device before you change a GPU path:

```bash
pip install -c .github/ci-constraints.txt -e '.[dev,all,gpu]'
pytest -m gpu
```

A test marked `gpu` needs CuPy and one CUDA device, and a test marked `gpu(devices=2)` needs two.
On a host with fewer devices, the test skips (`tests/conftest.py`).

## Make a pull request

1. Fork the repository and make a branch from `main`.
2. Add tests for each change in behaviour.
3. Use [Conventional Commits](https://www.conventionalcommits.org/) for commit messages, for example `fix(imageqc): ...` or `feat(moleculeqc): ...`.
4. Open the pull request against `main` and describe what changed and why.

## Set up the repository (maintainers)

GitHub settings are not in the source tree.
Do these steps one time, when you make the repository, before the first release:

1. Name the repository `altoslabs/savier`. The project URLs in `pyproject.toml`, `CITATION.cff`, `SECURITY.md`, this file and the owner check in `publish.yml` use this name, and PyPI cannot change the URLs of a version after its upload.
2. Protect `main` with a ruleset: a pull request is necessary, force pushes and deletion are blocked, and these CI checks must pass: `Lint`, `Type-check and tests (py3.11)`, `Type-check and tests (py3.12)`, `Type-check and tests (py3.13)`, `Type-check and tests (py3.14)`, `Lowest direct dependency versions (py3.11)`, `Import stays cheap without extras` and `Build and verify the wheel`. Give the ruleset no bypass actor, or only the maintainers, by name.
3. Protect the tags `v*` with a ruleset, so that only maintainers can push them. A tag push makes a release.
4. Make the environments `pypi` and `testpypi`. Add required reviewers to `pypi`.
5. Register `publish.yml` as the trusted publisher of the project on PyPI and on TestPyPI.
6. In Settings > Actions > General, set the default `GITHUB_TOKEN` permission to read-only, and turn off "Allow GitHub Actions to create and approve pull requests".
7. In Settings > Actions > General, require that each action is pinned to a full-length commit SHA. The workflows pin each action by SHA, and Dependabot updates the pins.
8. Turn on private vulnerability reporting. `SECURITY.md` and `CODE_OF_CONDUCT.md` tell reporters to use it.
9. Run `Publish` one time by hand (`gh workflow run publish.yml`) and make sure that the upload to TestPyPI is correct.

## Make a release (maintainers)

1. Set the same version in `src/savier/__init__.py` (`__version__`) and in `CITATION.cff` (`version`), and set the date of that version in `CHANGELOG.md`.
2. Merge that change to `main`.
3. Push a tag `v<version>`, for example `git tag v0.2.0 && git push origin v0.2.0`.
4. Make a GitHub Release from the tag, with the `CHANGELOG.md` section of that version as its notes, for example `gh release create v0.2.0 --title v0.2.0 --notes-file notes.md`. `publish.yml` makes no GitHub Release.

The `Publish` workflow runs CI, makes sure that the tag, the wheel and `CITATION.cff` have the same version, and uploads the wheel and sdist to PyPI.
A manual run of `Publish` (`gh workflow run publish.yml`) uploads to TestPyPI instead.

## Licence

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE).

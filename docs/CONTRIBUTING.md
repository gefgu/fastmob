# Contributing to Fastmob

Thank you for helping improve Fastkit-Mobility (`fastmob`)! Code, bug reports,
tests, documentation fixes and benchmark evidence are all welcome, and small,
focused pull requests are the fastest to review.

This page is the short version. Everything else lives in the
[**Development guide**](https://fastkit-mobility.github.io/fastmob/about/development/)
(source: [`docs/src/about/development.md`](src/about/development.md)), which is the
single place where the details are maintained.

## Reporting bugs

Open an [issue](https://github.com/Fastkit-Mobility/fastmob/issues) with your versions, the
dataframe backend, a minimal input, the expected and actual result, and the complete
error. See [Reporting bugs](src/about/development.md#reporting-bugs) for the exact
list.

## Enhancement requests

Open an issue first for new features and behaviour changes, and agree the approach
before writing code. Typos, test fixes and tightly scoped bug fixes can go straight to
a pull request. See [Enhancement requests](src/about/development.md#enhancement-requests).

## Contribute to the code

1. **Fork and clone**, then create a branch for one focused change.
   ([Git workflow](src/about/development.md#version-control-git-and-github))
2. **Set up the environment** with `bash scripts/setup_env.sh --python 3.12` and `maturin develop`.
   ([Development environment](src/about/development.md#setting-up-the-development-environment))
3. **Make the change** where it belongs (Python API, Rust kernel, or both) and follow
   the project conventions. ([Code structure](src/about/development.md#structure-of-the-code))
4. **Test and lint:** `bash scripts/run_correctness.sh` and `bash scripts/run_lint.sh`.
   ([Tests](src/about/development.md#tests),
   [Formatting and linting](src/about/development.md#formatting-and-linting))
5. **Push and open a pull request** against `main`.

If an AI tool wrote a meaningful part of a commit, add a `Co-Authored-By:` trailer
naming it, and review the full diff yourself.

## Update documentation

Notebooks under `docs/src/` are the source; never edit the generated Markdown or
`*_files/` folders. See [Update documentation](src/about/development.md#update-documentation)
for page types, build commands and writing rules.

## Pull request checklist

Keep each pull request to one purpose, and describe the problem, any API or
performance impact, the checks you ran (and any you did not), and the documentation
updates. The full list is in the
[pull request checklist](src/about/development.md#pull-request-checklist).

## Contact

Questions and ideas are welcome in the
[GitHub issues](https://github.com/Fastkit-Mobility/fastmob/issues).

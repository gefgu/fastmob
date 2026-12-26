# Development guide

Fastkit-Mobility (`fastmob`) is a Python library with compiled Rust kernels, and it is
developed in the open. Code, bug reports, tests, documentation fixes and benchmark
evidence are all welcome. This guide shows how to get from a fresh clone to a pull
request that is ready for review.

!!! note "Where to start"

    - Found a bug? See [Reporting bugs](#reporting-bugs).
    - Want a new feature? See [Enhancement requests](#enhancement-requests).
    - Ready to write code? Jump to [Contribute to the code](#contribute-to-the-code).
    - A condensed checklist lives in
      [`CONTRIBUTING.md`](https://github.com/Fastkit-Mobility/fastmob/blob/main/docs/CONTRIBUTING.md).

## Reporting bugs

Open an issue on [GitHub](https://github.com/Fastkit-Mobility/fastmob/issues) and include:

- the `fastmob` and Python versions
  (`python -c "import sys, importlib.metadata as m; print(sys.version, m.version('fastmob'))"`),
- the dataframe backend (pandas, Polars, ...),
- a minimal input that reproduces the problem,
- the expected result, the actual result, and the **complete** error message.

A failing regression test is the most useful report you can send.

## Enhancement requests

Open an issue describing the problem you want solved, who needs it, a small
example of how you would like to call it, and any compatibility concerns (for
instance, a matching function in scikit-mobility).

!!! tip "Discuss large changes first"

    New public functions, behaviour changes and anything touching the Rust/Python
    boundary should be agreed in an issue **before** you write the code. Typos, test
    fixes and tightly scoped bug fixes can go straight to a pull request.

## Contribute to the code

The rest of this guide covers the full path: the Git workflow, the development
environment, how the code is organised, tests, linting, benchmarks and
documentation.

### Version control, Git and GitHub

The code lives at [github.com/Fastkit-Mobility/fastmob](https://github.com/Fastkit-Mobility/fastmob). If
you are new to Git, the
[GitHub quickstart](https://docs.github.com/en/get-started/quickstart) is a good
primer.

1. **Fork** the repository with the *Fork* button on GitHub.

2. **Clone** your fork:

    ```bash
    git clone git@github.com:<your-username>/fastmob.git
    # or over HTTPS: git clone https://github.com/<your-username>/fastmob.git
    cd fastmob
    ```

3. **Create a branch** for one focused change:

    ```bash
    git switch -c fix/short-description
    ```

4. **Make changes and commit.** Keep commits readable and explain *why* a
   non-obvious decision was made.

    ```bash
    git add <files>
    git commit -m "Fix wrong distance for a single-point trajectory"
    ```

5. **Push** your branch and open a pull request against `main`:

    ```bash
    git push -u origin fix/short-description
    ```

To pick up changes from the main repository while your branch is open:

```bash
git remote add upstream https://github.com/Fastkit-Mobility/fastmob.git   # once
git fetch upstream
git merge upstream/main
```

!!! warning "AI-assisted code"

    If an AI tool wrote a meaningful part of a commit, add a trailer naming it, for
    example `Co-Authored-By: <tool name> <tool email>`. Review the whole diff,
    understand it, and be ready to answer review questions about it.

### Setting up the development environment

**Prerequisites:** Linux or macOS (on Windows, use WSL2: the setup scripts are Bash),
Git, [`uv`](https://docs.astral.sh/uv/), a recent stable [Rust toolchain](https://rustup.rs/) and a C compiler. Building the
documentation also needs Python 3.11 or newer (CI uses 3.12) and Node.js 20 or newer. Then:

```bash
bash scripts/setup_env.sh --python 3.12   # creates .venv, installs the dev group, builds once
source .venv/bin/activate
maturin develop                           # rebuild the extension in place after Rust changes
```

`setup_env.sh` accepts `--python 3.12` to pick an interpreter and `--docs` to also
install the documentation toolchain. The library supports
Python 3.9 and newer, but CI tests on Python 3.12 and the notebooks are recorded on
3.12 or newer, so prefer 3.12 for development. After `maturin develop` the compiled
extension sits directly in `fastmob/`, so the package is importable from the
repository root. **Re-run `maturin develop` after every change to Rust code.**

Check that it worked:

```bash
python -c "import fastmob._core, importlib.metadata as m; print(m.version('fastmob'))"
```

| Extra | Installs | Used by |
|---|---|---|
| `geo` | GeoPandas, Shapely, PyProj | geospatial data conversion and tessellation (H3 is native Rust) |
| `vis` | `fastmob-vis` | `fastmob.vis` interactive and SVG charts |

Libraries that Fastkit-Mobility is compared against (scikit-mobility, MovingPandas,
...) have dependency stacks that conflict with a modern environment, so they live in
**separate environments** that you only create when you need them. The recipes and
pins are kept in the [`fastmob_benchmarks`](https://github.com/Fastkit-Mobility/fastmob_benchmarks)
repository. For the scikit-mobility comparison tests, create that environment
(Python 3.10, for example `bash scripts/setup_benchmark_env.sh skmob --python 3.10`
from that repository) as `.venv-skmob` in this repository's root, then build the
extension into it with `bash scripts/rebuild_extension.sh .venv-skmob`.

### Structure of the code

Data flows through four layers:

1. A public Python function receives any eager dataframe (pandas, Polars, ...).
2. [Narwhals](https://narwhals-dev.github.io/narwhals/) wraps it so the same code
   works for every backend, and column names are auto-detected.
3. Arrow-compatible data crosses into the PyO3 extension `fastmob._core`
   (`fastmob-py`), which calls the pure-Rust kernels of the
   [`fastmob-core`](https://github.com/Fastkit-Mobility/fastmob-core) crate.
4. The result is rebuilt in the caller's original backend.

```text
fastmob/
├── fastmob/              Python package (public API, re-exported in __init__.py)
│   ├── core/             TrajDataFrame, Staypoints, Triplegs, Trips, ... + dispatch
│   ├── measures/         individual/, collective/, evaluation/, fitting/
│   ├── preprocessing/    filter, compress, segment, cluster, stay locations, ...
│   ├── models/           epr, sts_epr, geosim, gravity, radiation, markov diary, ...
│   ├── network/  social/  privacy/  trajectory/  tessellation/  integration/
│   ├── io/  data/        readers/writers and dataset loaders (GeoLife, ...)
│   ├── utils/            shared helpers
│   └── vis.py            stable facade over the optional fastmob-vis package
├── fastmob-py/           PyO3 bindings -> module fastmob._core (version lives here)
├── tests/                correctness/ (by subpackage), docs/, shared/ (reference data)
├── docs/                 documentation sources (docs/src/) and CONTRIBUTING.md
├── scripts/              setup, test, lint, docs and release helpers
├── binder/               requirements for the notebook Binder environment
└── licenses/             third-party notices shipped in the Python distribution
```

The rest of the ecosystem lives in separate repositories:

- [`fastmob-core`](https://github.com/Fastkit-Mobility/fastmob-core): the pure-Rust kernels,
  used here as a crates.io dependency pinned in `fastmob-py/Cargo.toml`.
- [`fastmob-rs`](https://github.com/Fastkit-Mobility/fastmob-rs): the Polars-based Rust API.
- [`fastmob-vis`](https://github.com/Fastkit-Mobility/fastmob-vis): the optional chart package
  behind the `vis` extra.
- [`fastmob_benchmarks`](https://github.com/Fastkit-Mobility/fastmob_benchmarks): performance
  workloads, profiling, comparison environments and published results.

**Where does my change go?**

- **Python API or dataframe behaviour:** keep public functions backend-agnostic
  through Narwhals. Add pandas coverage, and Polars coverage when the change touches
  dispatch, schema, nulls, ordering or return types.
- **Rust kernel:** change the kernel in the `fastmob-core` repository, then update the
  binding in `fastmob-py/` and the `fastmob-core` version pin in
  `fastmob-py/Cargo.toml`. Keep inputs Arrow-compatible and rebuild with
  `maturin develop`. To try an unreleased kernel, point a `[patch.crates-io]` entry at
  your local `fastmob-core` checkout, and do not commit it.
- **Public behaviour:** add a regression test in the closest existing module. Test
  the user-visible contract (columns, units, ordering, errors, edge cases), not only a
  private helper.

**Code conventions**

- **One feature per file, with a mirrored test.** `jump_lengths` lives in its own
  module, and its tests in a matching file under `tests/correctness/` (the test folders
  are flatter than the package, for example `tests/correctness/individual/test_jump_lengths.py`).
- **Narwhals only.** Do not add `import pandas` or `import polars` to `fastmob/`
  (a few older spots in `fastmob/core/` and `fastmob/utils/` still do; new ones need maintainer approval).
  Accept input with `nw.from_native(df, eager_only=True)`, return the caller's backend
  (`backend=df.implementation`), and use `.to_native()` at the edge.
- **Python stays out of the hot loop.** Python detects columns, prepares arrays and
  assembles the result. Per-row work, grouping and validation belong in one batched
  Rust call, not in per-user Python loops.
- **Arrow at the Rust boundary.** Dense numeric arrays (coordinates, timestamps) are
  passed to Rust as Arrow via `.to_arrow()`, and the binding takes
  `pyo3_arrow::PyArray`. Do not add NumPy-vs-Arrow branching. Null rows are handled
  inside the kernel (`as_nullable_f64_array` and `arrow_valid_rows`), so do not drop
  nulls globally on the default path.
- **Reference implementations** to copy: `fastmob/measures/individual/` (for
  example `radius_of_gyration` and `jump_lengths`) with
  `fastmob-py/src/measures/individual/`, and `fastmob/preprocessing/_filter.py`.
- **Adding a measure:** write the kernel in the `fastmob-core` repository, expose it
  in `fastmob-py/`, rebuild with `maturin develop`, add the Python wrapper, re-export it
  from the subpackage `__init__.py` and `fastmob/__init__.py`, add a mirrored
  correctness test (pandas and Polars) and a docstring example, and add it to the
  matching `docs/src/reference/` page.

### Tests

Tests live in `tests/correctness/`, organised like the package, plus
`test_public_api.py`, `test_docstring_examples.py` (every docstring example must
run) and `test_optional_dependencies.py`. Documentation consistency checks are in
`tests/docs/`.

```bash
# One focused test while developing
pytest tests/correctness/preprocessing/test_stay_locations.py -q

# The normal correctness suite (rebuilds the extension, skips skmob comparisons)
bash scripts/run_correctness.sh
```

The Rust kernels have their own unit tests, which run in the `fastmob-core` repository.

CI runs the correctness tests as `pytest --ignore=tests/docs`. A bare `pytest` also
collects `tests/docs`, which needs the documentation toolchain and the converted
notebooks (see [Update documentation](#update-documentation)).

Some tests compare results with other libraries. The scikit-mobility comparisons
(marker `skmob`) must **not** run in the normal `.venv`: scikit-mobility cannot be
imported next to a modern Shapely. Build the extension into the comparison
environment and run them there. The other comparisons read reference results
committed under `tests/shared/` (for example MovingPandas) or skip themselves when
their library is missing, so they need no separate environment.

```bash
bash scripts/rebuild_extension.sh .venv-skmob
.venv-skmob/bin/python -m pytest tests/correctness -m skmob -vv
```

The GeoLife-backed skmob checks use a small slice of the dataset by default; pass
`--geolife-mode=full` for the full run.

When comparing with another implementation, state the tolerance you expect.
Mobility libraries differ at edge cases, so do not claim exact parity unless the
function's contract guarantees it.

Every pull request is checked by GitHub Actions (`.github/workflows/CI.yml`: build,
`cargo machete` for unused Rust dependencies (advisory only), `ruff check`, `pytest`) and is expected to pass before
it is merged into `main`. The documentation workflow (`docs.yml`) also runs on every
pull request.

### Formatting and linting

1. **Ruff** lints and formats Python (target Python 3.9, line length 120).
   `run_lint.sh` checks both; CI runs `ruff check` only.
2. **Clippy** lints the Rust bindings with warnings denied (`-D warnings`). The project bans
   `std::collections::HashMap`/`HashSet` in favour of `FxHashMap`/`FxHashSet`.
3. **Run both with one command:**

    ```bash
    bash scripts/run_lint.sh          # check only
    bash scripts/run_lint.sh --fix    # apply Ruff and Clippy fixes and formatting
    ```

4. **Pre-commit hooks** run `ruff check --fix` on Python and notebook files, Clippy when Rust files
   change, and regenerate `docs/API_COVERAGE.md` (using `.venv`) when `fastmob/*.py`
   changes:

    ```bash
    bash scripts/install_git_hooks.sh
    ```

    Hooks can modify files. Stage the changes and commit again. The hooks are a
    convenience, not a substitute for `run_lint.sh`: run it before you push. If its
    format check flags a file you did not touch, say so in your pull request instead of
    reformatting it. Rust formatting (`cargo fmt`) is not enforced by CI.

5. **Let the formatter decide on the lines you touch**, even when it rewrites nearby
   lines. Do not reformat unrelated code in a feature pull request; if a repository-wide
   reformat is needed, send it as its own pull request.
6. **Docstrings** use the NumPy style and document units, input and output schemas,
   and optional-extra requirements. Examples in docstrings are executed by the test suite.
7. **Run CI locally** (needs Docker and [`act`](https://github.com/nektos/act)):

    ```bash
    bash scripts/act_test.sh
    ```

### Benchmarks

If you claim a speed-up, make it reproducible: add or extend a benchmark and record
the dataset, command, hardware, library versions, timing method and what the result
means. Never present one machine's result as a universal guarantee.

Performance workloads, profiling and figures live in the separate
[`fastmob_benchmarks`](https://github.com/Fastkit-Mobility/fastmob_benchmarks) repository, so add
or update benchmarks there rather than here. Its `METHODOLOGY.md` defines the protocol
(fresh process per case, untimed warm-up, peak memory, output digests that catch
disagreeing results).

## Update documentation

The documentation is Markdown built with [Zensical](https://zensical.org/) from
`docs/src/`, with API pages generated from docstrings.

```bash
bash scripts/build_docs.sh --strict   # one command: installs the docs group, regenerates notebook pages, builds ./site
bash scripts/serve_docs.sh            # live preview with reload on http://127.0.0.1:5178
pytest tests/docs -q                  # docs checks CI also runs
```

You need `uv`, a Rust toolchain and Node.js. Rust is needed because the docs import the compiled extension, so the
first run compiles it and takes several minutes; Node.js draws the `fastmob-vis` charts. `--strict` makes warnings
errors, as in CI. Zensical caches its work, so pass `--clean` if a change does not show up. Use Python 3.11 or newer
for the docs environment.

Choose the smallest page type that fits the reader's need:

- **Recipe:** one task, prerequisites, a minimal deterministic example,
  interpretation, and a link to the API reference.
- **Reference page:** a compact overview plus generated docstrings. Do not
  reproduce every parameter in prose.
- **Release note:** user-visible `Added`, `Changed`, `Fixed`, `Deprecated` or
  `Removed` entries, with migration guidance for public API changes.

State the user outcome first, and document units, schemas and backend requirements.
Use relative Markdown links and useful image alt text, and keep a diagram's source
next to its rendered asset. For a visual you intend to add later, leave a
`<!-- Visual placeholder: ... -->` comment rather than unfinished text in the published
page. Documentation checks reject published pages that contain the uppercase to-do keyword.
Docstrings use the NumPy style.

!!! warning "Do not edit generated files"

    Notebooks under `docs/src/` are the source. The Markdown and `*_files/` folders
    created from them are git-ignored build output, and the same goes for generated
    reference tables. After changing a notebook, regenerate with
    `scripts/build_notebook_docs.py`. Keep embedded visualisation output compact
    (`scripts/compact_vis_outputs.py`; every saved output must stay under 400 KB).
    Drawing the charts as images needs Node.js 20 or newer on your `PATH`.

## Releases (maintainers)

Contributors do not need to bump versions or write release pages. Maintainers cut
releases like this:

1. **Validate locally** so the tag-triggered run succeeds first time:
   `bash scripts/act_test.sh` (or `bash scripts/run_lint.sh` and
   `bash scripts/run_correctness.sh`), then `bash scripts/build_release_wheels.sh`
   for the Linux wheels and sdist (it needs Docker and `zig`). macOS and Windows wheels
   are built by CI only.
2. **Bump the version** in `fastmob-py/Cargo.toml`. It is the single source of truth;
   `pyproject.toml` reads it.
3. **Add the release to the docs:** a new first row, with the release date, in
   `docs/src/release_notes/index.md`, update that page's "Latest release" box by hand, and
   add a `docs/src/release_notes/vX.Y.Z.md` page. Then run `python scripts/sync_docs_version.py`, which copies the version and date
   into the site footer and the About page (`pytest tests/docs` fails when they are
   stale). Also bump the `fastmob[vis]>=X.Y.Z` pin in `binder/requirements.txt` and the
   `fastmob>=X.Y.Z` pin in the first cell of each notebook.
4. **Tag and push:** `git tag fastmob-vX.Y.Z`, then push `main` first, check it was
   accepted, and push the tag. The tag must be `fastmob-vX.Y.Z`; a bare `vX.Y.Z` tag
   triggers nothing.
5. **CI does the rest:** the tag builds the wheel matrix (manylinux, musllinux, macOS,
   Windows, sdist), creates artifact attestations and the GitHub release, and publishes
   to PyPI through trusted publishing (no stored token).

## Pull request checklist

Keep each pull request to one purpose: avoid bundling unrelated refactors, formatting
churn or generated benchmark results with a functional change. Include:

- the problem and the user-facing outcome,
- any API, schema, performance, compatibility or migration impact,
- the tests and checks you ran, and anything you intentionally did not run,
- documentation updates, or why they are unnecessary, and a one-line release-note suggestion (maintainers write the release pages),
- reproduction details for bug fixes and benchmark claims.

Respond to review feedback with context, and update tests and documentation when
the reviewed behaviour changes.

## Contact

Questions and ideas are welcome in the
[GitHub issues](https://github.com/Fastkit-Mobility/fastmob/issues).

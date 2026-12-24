## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

When the user types `/graphify`, use the installed graphify skill or instructions before doing anything else.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- Dirty graphify-out/ files are expected after hooks or incremental updates; dirty graph files are not a reason to skip graphify. Only skip graphify if the task is about stale or incorrect graph output, or the user explicitly says not to use it.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).

## Git operations

The workspace permits edits to the working tree but exposes `.git` as read-only
inside the sandbox. For user-requested staging, commits, or other Git metadata
writes, request elevated permission directly before running the Git command;
do not first attempt the command in the sandbox.

## The AI folder (outside the repo)

The critic, implementer, loop and agent prompts (such as `docs_audit/*.md` and
`docs_audit/learn_reference/*.md`) and their run records live in `../AI/`, a sibling
folder outside this repository. Nothing from that folder is pushed to GitHub.
Do not copy it back into the repository, stage it, or include it in commits, pull requests or
merges to `main`.

## Documentation notebooks

Documentation notebooks under `docs/src/` are source files. Convert them to
normal Markdown pages, including code blocks and saved outputs, with:

```bash
uv run --group docs python scripts/build_notebook_docs.py
```

The generated `.md` files and `*_files/` output directories are ignored build
artifacts. Run the conversion before documentation tests or a local Zensical
build. Each generated page includes Colab and Binder badges linking to the original
notebook on `main`.

To serve the docs locally and regenerate notebook pages automatically on port
5178, run `bash scripts/serve_docs.sh`. Override the address with
`DOCS_DEV_ADDR=127.0.0.1:8000` when needed.

Run and record notebooks on a recent Python, 3.12 or newer (`scripts/run_notebook_isolated.sh`
defaults to 3.12; set `PYTHON=3.13` for the newest supported). Do not record runs on 3.10 or older.
Notebooks already recorded on 3.10 are re-run on the next pass.

Charts from `fastmob-vis` are saved in a notebook as an `<iframe>` page that embeds ECharts (1.2 MB each).
After running a notebook with charts, shrink it with `uv run python scripts/compact_vis_outputs.py NOTEBOOK`;
`scripts/build_notebook_docs.py` then draws each chart as a static SVG with Node.js
(`scripts/render_echarts_widget.js`), so building the docs needs Node.js and `fastmob-vis`.
Reference catalogues are grouped by task in `docs/reference_groups.json`;
`scripts/update_reference_tables.py` fails when the groups and a page's `:::` entries differ.

## Repository boundaries

This repository owns the Python API, its PyO3 extension in `fastmob-py/`, and
the ecosystem documentation. Kernels live in
[fastmob-core](https://github.com/gefgu/fastmob-core). The Polars API lives in
[fastmob-rs](https://github.com/gefgu/fastmob-rs). The optional chart implementation
lives in [fastmob-vis](https://github.com/gefgu/fastmob-vis).
[fastmob_benchmarks](https://github.com/gefgu/fastmob_benchmarks) owns performance
workloads, profiling, figures generated from benchmark results, and comparison
environments. Python correctness tests and their reference fixtures live here.

Keep `.cargo/config.toml` for builds that enable NumKong and retain the notices
under `licenses/fastmob-core/` in Python distributions. Keep
`binder/requirements.txt` aligned with the dependencies needed to open the
published notebooks, including `fastmob[vis]`.

## Profiling with StageTimer

To find where a function spends its time, you may add `fastmob.utils._profiling.StageTimer`
to it temporarily (usage is in the class docstring): call `checkpoint(name)` after each stage,
`emit()` at the end, and run with the environment variable you passed set.

Remove it before committing. No committed module under `fastmob/` may import it: ruff's
`TID251` banned-api rule (in `pyproject.toml`) fails `bash scripts/run_lint.sh`, the
pre-commit hook and CI if one does. Do not silence the rule with `noqa`.

## Development and release

Use `uv` for Python environments. See [the development guide](docs/src/about/development.md)
for setup and verification. Run `bash scripts/rebuild_extension.sh` to rebuild the
native extension in an existing `.venv`, or pass `.venv-skmob` for the isolated
scikit-mobility correctness environment.

The Python distribution version comes from `fastmob-py/Cargo.toml`. When preparing
a release, update the release notes and run `uv run python scripts/sync_docs_version.py`.
Tags named `fastmob-vX.Y.Z` trigger the wheel and source distribution workflow.
Use `scripts/build_release_wheels.sh` to reproduce supported Linux jobs locally.

## DataFrame and binding conventions

- Use Narwhals for DataFrame operations in `fastmob/`. Preserve the caller's backend
  when assembling results. Keep pandas and Polars imports in tests and examples.
- For new trajectory kernels, follow the dispatch in
  `fastmob/measures/individual/jump_lengths.py`: take columns as Arrow with
  `fastmob.utils._common._as_arrow`, build the per-user ranges with
  `fastmob.utils._user_ranges._build_user_ranges_auto`, and call the presorted
  kernel when it returns `indices=None`, the indexed one otherwise. Preserve
  row validity through the indexed Rust path.
- Prefer Arrow for dense numeric buffers. Reuse existing PyO3 adapters and
  register new extension functions in `fastmob-py/src/lib.rs`.
- Add Python correctness coverage in the matching subtree under
  `tests/correctness/`. Add or update performance workloads in the benchmark repo.

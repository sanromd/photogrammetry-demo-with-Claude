# Rules for this repository

- Units: SI. Lengths in metres in code; focal length and sensor size in millimetres, named `_mm`.
- Every paragraph in Markdown is a single line.
- Each stage is one script in `scripts/`, runnable alone with argparse, and driven by `run_all.sh` with values from `config.toml`.
- Generated data goes to `work/` (ignored by git). Small results go to `results/`.
- The scene stays procedural. Add a third-party asset only with a licence that allows redistribution, and credit it in the README.
- `NOTES.md` holds the state: a handoff section at the top and dated journal entries below.

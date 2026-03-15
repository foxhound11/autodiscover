# autodiscover

Cheap local learning lab for `SkyDiscover`-style search with an `autoresearch` vibe.

This repo gives you a tiny benchmark that is small enough to run on CPU, easy enough to read in one sitting, and structured so you can plug it into a discovery framework later.

## What is in here

- `benchmarks/tiny_char_mlp/initial_solution.py`
  - A tiny char-level language model in NumPy.
  - The `SEARCH_SPACE` block is the first thing to mutate.
- `benchmarks/tiny_char_mlp/evaluator.py`
  - Loads a candidate program, runs it on multiple seeds, and returns a combined score.
  - Penalizes unstable, slow, or bloated candidates.
- `scripts/local_mutation_loop.py`
  - Cheap local hillclimber that mutates the `SEARCH_SPACE` block without any API calls.
- `benchmarks/tiny_char_mlp/research_brief.md`
  - The research brief you can hand to an LLM or adapt for SkyDiscover.
- `benchmarks/tiny_char_mlp/skydiscover_template.yaml`
  - A template config file that keeps the important paths and objectives together.

## Why this setup

The goal is learning, not leaderboard gaming:

- CPU only
- one small file to understand
- real train/val split
- multi-seed evaluation
- explicit penalties for runtime and parameter count

That means you learn the hard parts first:

- how search interacts with evaluation
- how models overfit tiny benchmarks
- why robust metrics matter
- how to turn a research idea into a repeatable loop

## Quick start

Create a Python environment, then install the single dependency:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run the baseline candidate:

```powershell
python benchmarks/tiny_char_mlp/evaluator.py benchmarks/tiny_char_mlp/initial_solution.py --seeds 0 1
```

Run a cheap local search loop:

```powershell
python scripts/local_mutation_loop.py --iterations 12 --seeds 0 1
```

Artifacts land in `runs/local_search/`.

## How this connects to SkyDiscover

SkyDiscover works best when you already have:

- a mutable candidate program
- an evaluator that returns a score
- a clear research brief

This repo gives you exactly those three pieces.

The file `benchmarks/tiny_char_mlp/skydiscover_template.yaml` is a starting point for wiring this benchmark into the current upstream SkyDiscover CLI and config schema. Their interface may change, but the benchmark contract here is stable:

- candidate program path
- evaluator path
- objective: maximize `combined_score`
- research prompt: `research_brief.md`

## Good first experiments

- Change only `SEARCH_SPACE` for the first 20 runs.
- Add a third seed in the evaluator and watch which "wins" disappear.
- Replace the corpus with your own notes, lyrics, code comments, or essays.
- Add a penalty for peak memory or a reward for lower parameter count.
- Let an LLM edit architecture after you understand the hyperparameter-only baseline.

## Push to GitHub

If you want to publish from a fresh folder:

```powershell
git init -b main
git add .
git commit -m "Initial mini research lab"
git remote add origin https://github.com/foxhound11/autodiscover.git
git push -u origin main
```


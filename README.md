# autoresearch-rag

*RAG research, autonomously. This is the RAG equivalent of [autoresearch](https://github.com/karpathy/autoresearch) - instead of experimenting with LLM training, we experiment with Retrieval-Augmented Generation systems.*

> Status: experimental research scaffold. This repository is intended for rapid iteration and learning, not production deployment.

## What it does

The idea: give an AI agent a RAG system and let it experiment autonomously to optimize retrieval and generation quality. It modifies the code, runs evaluation, checks whether the result improved, keeps or discards, and repeats.

**Key difference from autoresearch**: While autoresearch optimizes `val_bpb` (lower is better) for model training, this optimizes `combined_score` (higher is better) for RAG systems. The combined score balances retrieval relevance with generation latency.

## How it works

The repo is deliberately kept small and only really has three files that matter:

- **`prepare.py`** — fixed constants, one-time document preparation, embedding utilities, and evaluation harness. Not modified.
- **`rag.py`** — the single file the agent edits. Contains embedding models, retrieval strategies, reranking methods, and generation approaches. **This file is edited and iterated on by the agent.**
- **`program.md`** — baseline instructions for one agent. Point your agent here and let it go. **This file is edited and iterated on by the human.**

By design, evaluation uses fixed data and fixed scoring. The primary metric is **`combined_score`** — higher is better.

```
combined_score = relevance_score - (avg_latency_ms / 1000)
```

This balances retrieval quality (higher relevance) with latency (lower is better).

## Quick start

**Requirements:** Python 3.10+, PyTorch, NumPy.

```bash
# 1. Install package dependencies
pip install -e .

# 2. Generate documents and evaluation questions (one-time, ~30 seconds)
python prepare.py

# 3. Run a single evaluation
python rag.py
```

If the above commands all work ok, your setup is working and you can go into autonomous research mode.

## Running the agent

Spin up your preferred coding agent in this repo, then prompt something like:

```
Hi have a look at program.md and let's kick off a new experiment! let's do the setup first.
```

The `program.md` file is a lightweight instruction set for iterative RAG experimentation.

For bounded unattended runs, you can also use:

```bash
python auto_research.py
```

This runs for a fixed duration configured in `auto_research.py`.

## Project structure

```
prepare.py    — constants, document prep, evaluation (do not modify)
rag.py        — embedding, retrieval, reranking, generation (agent modifies this)
program.md    — agent instructions
README.md     — this file
```

## Design choices

- **Single file to modify.** The agent only touches `rag.py`. This keeps the scope manageable and diffs reviewable.
- **Fixed evaluation budget.** Evaluation runs for a fixed amount of time regardless of your specific platform, making experiments directly comparable.
- **Self-contained.** No external dependencies beyond PyTorch and standard ML libraries. No complex configs. One file, one metric.
- **Synthetic dataset.** Uses generated documents and questions for reproducible testing. In production, you'd replace this with real data.

## Safety and scope

- This repository uses synthetic local data under `~/.cache/autoresearch-rag`.
- Do not run autonomous loops against paid APIs or private datasets without explicit guards.
- Keep autonomous runs time-bounded (for example, fixed hours or fixed experiment count).
- This repository intentionally avoids external network calls in the core evaluation loop.

## The metric

**`combined_score`** is the primary optimization target:

- **`relevance_score`**: Measures how well retrieved documents match the query (0-10 scale, higher is better)
- **`avg_latency_ms`**: Average time per query in milliseconds
- **`generation_success_rate`**: Percentage of successful answer generations

The combined score penalizes latency: 1 second of latency = 1 point penalty. This encourages finding the right balance between quality and speed.

## Experiment loop

```
Modify rag.py → git commit → run evaluation → log results →
if combined_score improved: keep commit
else: git reset → repeat
```

Each experiment is logged to `results.tsv` with:
- Commit hash
- Combined score
- Relevance score
- Status (keep/discard/crash)
- Description of what was tried

## Example workflow

```bash
# Initial setup
python prepare.py  # Generate synthetic data

# Start experimentation branch
git checkout -b autoresearch-rag/mar13

# Point your AI agent to program.md and let it run
# It will:
# 1. Read the code
# 2. Try modifications to rag.py
# 3. Run evaluations
# 4. Log results to results.tsv
# 5. Keep what works, discard what doesn't

# Check progress
cat results.tsv
```

## License

MIT

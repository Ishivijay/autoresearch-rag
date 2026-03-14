# autoresearch-rag

This is an experiment to have the LLM do its own research on RAG (Retrieval-Augmented Generation) systems. Just like autoresearch experiments with model architectures for training, this system experiments with different RAG strategies to optimize retrieval and generation quality.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar13`). The branch `autoresearch-rag/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch-rag/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, document preparation, evaluation metrics. Do not modify.
   - `rag.py` — the file you modify. Embedding, retrieval, reranking, generation strategies.
4. **Verify data exists**: Check that `~/.cache/autoresearch-rag/` contains documents and evaluation questions. If not, tell the human to run `python prepare.py`.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs with a **fixed time budget of 5 minutes** (wall clock evaluation time, including component initialization). You launch it simply as: `python rag.py`.

**What you CAN do:**
- Modify `rag.py` — this is the only file you edit. Everything is fair game:
  - **Embedding strategies**: Different embedding models, dimensions, chunking approaches
  - **Retrieval algorithms**: Dense/sparse/hybrid retrieval, query expansion, fusion
  - **Reranking methods**: Cross-encoder, list-wise reranking, learning-to-rank
  - **Generation approaches**: Different decoding strategies, context utilization, prompt engineering
  - **Hyperparameters**: All the tunable knobs at the top of the file

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation, document loading, and training constants (time budget, evaluation metrics, etc).
- Install new packages or add dependencies. You can only use what's already available.
- Modify the evaluation harness. The `evaluate_rag_system` function in `prepare.py` is the ground truth metric.

**The goal is simple: maximize combined_score.** This metric balances relevance (higher is better) with latency (lower is better). Since the time budget is fixed, you don't need to worry about total evaluation time — it's always limited. Everything is fair game: change the embedding architecture, retrieval strategy, reranking approach, generation method, chunking strategy, etc.

**MEMORY** is a soft constraint. Some increase is acceptable for meaningful combined_score gains, but it should not blow up dramatically.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome — that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude.

**The first run**: Your very first run should always be to establish the baseline, so you will run the script as is.

## Output format

Once the script finishes it prints a summary like this:

```
============================================================
RESULTS
============================================================
relevance_score:     3.2456
avg_latency_ms:      45.23
generation_success:  85.00%
combined_score:      2.7933
============================================================

eval_seconds:        125.4
total_seconds:       128.2
num_documents:       500
num_questions:       50
embedding_dim:       128
```

Note that the script is configured to stop after evaluating all questions. The combined_score is the primary metric:
- `combined_score = relevance_score - (avg_latency_ms / 1000)`

You can extract the key metric from the log file:

```
grep "^combined_score:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 5 columns:

```
commit	combined_score	relevance_score	status	description
```

1. git commit hash (short, 7 chars)
2. combined_score achieved (e.g. 2.7933) — use -1.0000 for crashes
3. relevance_score (e.g. 3.2456) — use 0.0000 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	combined_score	relevance_score	status	description
a1b2c3d	2.7933	3.2456	keep	baseline
b2c3d4e	2.8521	3.3124	keep	add query expansion
c3d4e5f	2.6543	3.1000	discard	switch to sparse retrieval only
d4e5f6g	-1.0000	0.0000	crash	OOM on large embedding model
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch-rag/mar13`).

Run the loop for a bounded budget (time or experiment count). For example, run for at most 2-12 hours or a fixed number of experiments, then stop and summarize.

1. Look at the git state: the current branch/commit we're on
2. Tune `rag.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment: `python rag.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results: `grep "^combined_score:\|^relevance_score:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
7. Record the results in the tsv (NOTE: do not commit the results.tsv file, leave it untracked by git)
8. If combined_score improved (higher), you "advance" the branch, keeping the git commit
9. If combined_score is equal or worse, you git reset back to where you started

The idea is that you are an autonomous researcher trying things out within clear safety limits. If they work, keep. If they don't, discard. Advance the branch only when there is a measurable improvement.

**Timeout**: Each experiment should take ~2 minutes total. If a run exceeds 10 minutes, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes (OOM, bug, etc.), use your judgment: If it's something dumb and easy to fix (typo, missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**Always bounded**: Never run indefinitely. Always stop when the configured budget is reached and provide a summary of best score, best config, and key failures.

## Safety constraints

- Do not modify files outside this repository.
- Do not install new packages unless explicitly allowed by the human.
- Do not run destructive git commands that lose history or unrelated work.
- Keep all output logs local and do not commit runtime logs by default.

## Ideas to experiment with

Here are some directions to explore (not exhaustive):

**Embedding:**
- Increase/decrease embedding dimension
- Use different pooling strategies (mean, max, CLS-style)
- Experiment with chunking (chunk size, overlap, sliding window)
- Try hybrid embeddings (dense + sparse/BM25)

**Retrieval:**
- Query expansion (add synonyms, related terms)
- Fusion retrieval (dense + sparse)
- Adjust top-k for retrieval
- Try approximate nearest neighbor methods
- Experiment with document chunking vs. whole document

**Reranking:**
- Enable/disable reranking
- Adjust reranker architecture
- Try different features for scoring
- Experiment with list-wise reranking

**Generation:**
- Adjust temperature for sampling
- Use different context combination strategies
- Try different decoding methods (greedy, beam, sampling)
- Adjust how many retrieved docs to use

**System-level:**
- Trade off latency vs. quality
- Experiment with caching embeddings
- Try different batch sizes for efficiency

Remember: the goal is to maximize `combined_score = relevance_score - latency_penalty`. A small relevance gain that adds huge latency might not be worth it!

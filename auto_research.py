#!/usr/bin/env python3
"""
Autonomous RAG Research Runner.
Runs experiments for a specified duration, trying different configurations.
"""

import os
import sys
import time
import json
import subprocess
import random
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Any
import hashlib

# Configuration
RUN_DURATION_HOURS = 12
TIME_BUDGET_SECONDS = 300  # 5 minutes per experiment
RESULTS_FILE = "results.tsv"
LOG_FILE = "auto_research.log"

# Experiment space
EMBEDDING_DIMS = [64, 128, 256, 512]
CHUNK_SIZES = [256, 512, 1024]
RETRIEVAL_TOP_KS = [5, 10, 20]
USE_RERANKING_OPTIONS = [True, False]
USE_GENERATION_OPTIONS = [True, False]
USE_LEARNED_EMBEDDINGS_OPTIONS = [True, False]
QUERY_EXPANSION_OPTIONS = [True, False]
RERANK_TOP_NS = [3, 5, 10]
TEMPERATURES = [0.3, 0.5, 0.7, 1.0]


class ExperimentRunner:
    def __init__(self, duration_hours: int):
        self.start_time = time.time()
        self.end_time = self.start_time + (duration_hours * 3600)
        self.experiments_run = 0
        self.best_score = float('-inf')
        self.best_config = None
        self.results = []

        # Change to script directory
        os.chdir(Path(__file__).parent)

    def log(self, message: str):
        """Log message with timestamp."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_msg = f"[{timestamp}] {message}"
        print(log_msg, flush=True)
        with open(LOG_FILE, "a") as f:
            f.write(log_msg + "\n")

    def generate_config(self, iteration: int) -> Dict[str, Any]:
        """Generate a new experiment configuration."""
        # Use iteration to guide exploration, with some randomness
        if iteration < 10:
            # First 10: systematic exploration of key dimensions
            embedding_dim = EMBEDDING_DIMS[iteration % len(EMBEDDING_DIMS)]
            use_learned = True
            use_rerank = True
            use_gen = True
            query_exp = False
        elif iteration < 20:
            # Next 10: vary chunk sizes
            chunk_size = CHUNK_SIZES[(iteration - 10) % len(CHUNK_SIZES)]
            embedding_dim = 128
            use_learned = True
            use_rerank = True
            use_gen = True
            query_exp = False
        elif iteration < 30:
            # Next 10: vary retrieval top-k
            top_k = RETRIEVAL_TOP_KS[(iteration - 20) % len(RETRIEVAL_TOP_KS)]
            embedding_dim = 128
            chunk_size = 512
            use_learned = True
            use_rerank = True
            use_gen = True
            query_exp = False
        else:
            # After 30: random exploration guided by prior results
            if self.best_config:
                # Mutate best config
                config = self.best_config.copy()
                if random.random() < 0.3:
                    config["embedding_dim"] = random.choice(EMBEDDING_DIMS)
                if random.random() < 0.3:
                    config["chunk_size"] = random.choice(CHUNK_SIZES)
                if random.random() < 0.3:
                    config["retrieval_top_k"] = random.choice(RETRIEVAL_TOP_KS)
                if random.random() < 0.3:
                    config["use_reranking"] = random.choice(USE_RERANKING_OPTIONS)
                if random.random() < 0.3:
                    config["use_query_expansion"] = random.choice(QUERY_EXPANSION_OPTIONS)
                if random.random() < 0.3:
                    config["temperature"] = random.choice(TEMPERATURES)
                return config
            else:
                # Random config
                embedding_dim = random.choice(EMBEDDING_DIMS)
                chunk_size = random.choice(CHUNK_SIZES)
                top_k = random.choice(RETRIEVAL_TOP_KS)
                use_learned = random.choice(USE_LEARNED_EMBEDDINGS_OPTIONS)
                use_rerank = random.choice(USE_RERANKING_OPTIONS)
                use_gen = random.choice(USE_GENERATION_OPTIONS)
                query_exp = random.choice(QUERY_EXPANSION_OPTIONS)
                rerank_n = random.choice(RERANK_TOP_NS)
                temp = random.choice(TEMPERATURES)

                return {
                    "embedding_dim": embedding_dim,
                    "chunk_size": chunk_size,
                    "retrieval_top_k": top_k,
                    "use_learned_embeddings": use_learned,
                    "use_reranking": use_rerank,
                    "use_generation": use_gen,
                    "use_query_expansion": query_exp,
                    "rerank_top_n": rerank_n,
                    "temperature": temp,
                }

        return {
            "embedding_dim": embedding_dim if iteration < 20 else 128,
            "chunk_size": chunk_size if iteration >= 10 else 512,
            "retrieval_top_k": top_k if iteration >= 20 else 10,
            "use_learned_embeddings": use_learned,
            "use_reranking": use_rerank,
            "use_generation": use_gen,
            "use_query_expansion": query_exp,
            "rerank_top_n": 5,
            "temperature": 0.7,
        }

    def modify_rag_py(self, config: Dict[str, Any]) -> str:
        """Modify rag.py with the given configuration."""
        # Read current rag.py
        with open("rag.py", "r") as f:
            content = f.read()

        # Modify hyperparameters section
        replacements = {
            "EMBEDDING_DIM = ": f"EMBEDDING_DIM = {config['embedding_dim']}",
            "CHUNK_SIZE = ": f"CHUNK_SIZE = {config['chunk_size']}",
            "RETRIEVAL_TOP_K = ": f"RETRIEVAL_TOP_K = {config['retrieval_top_k']}",
            "USE_LEARNED_EMBEDDINGS = ": f"USE_LEARNED_EMBEDDINGS = {config['use_learned_embeddings']}",
            "USE_RERANKING = ": f"USE_RERANKING = {config['use_reranking']}",
            "USE_GENERATION = ": f"USE_GENERATION = {config['use_generation']}",
            "USE_QUERY_EXPANSION = ": f"USE_QUERY_EXPANSION = {config['use_query_expansion']}",
            "RERANK_TOP_N = ": f"RERANK_TOP_N = {config['rerank_top_n']}",
            "TEMPERATURE = ": f"TEMPERATURE = {config['temperature']}",
        }

        for old_pattern, new_line in replacements.items():
            for line_idx, line in enumerate(content.split('\n')):
                if old_pattern in line and '=' in line:
                    old_line = line
                    content = content.replace(old_line, new_line)
                    break

        # Write modified rag.py
        with open("rag.py", "w") as f:
            f.write(content)

        # Generate description
        desc_parts = []
        if config.get("use_learned_embeddings"):
            desc_parts.append(f"embed_{config['embedding_dim']}d")
        else:
            desc_parts.append("tfidf_embed")
        desc_parts.append(f"top{config['retrieval_top_k']}")
        if config.get("use_query_expansion"):
            desc_parts.append("qexp")
        if config.get("use_reranking"):
            desc_parts.append(f"rerank{config['rerank_top_n']}")
        if config.get("use_generation"):
            desc_parts.append(f"temp{config['temperature']}")

        return "_".join(desc_parts)

    def run_experiment(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Run a single experiment."""
        description = self.modify_rag_py(config)

        self.log(f"Running experiment: {description}")
        self.log(f"Config: {json.dumps(config, indent=2)}")

        # Run the experiment
        start = time.time()
        try:
            result = subprocess.run(
                ["python", "rag.py"],
                capture_output=True,
                text=True,
                timeout=TIME_BUDGET_SECONDS + 60  # Extra buffer
            )

            output = result.stdout + result.stderr
            elapsed = time.time() - start

            # Parse results
            combined_score = None
            relevance_score = None
            latency = None

            for line in output.split('\n'):
                if 'combined_score:' in line:
                    try:
                        combined_score = float(line.split(':')[1].strip())
                    except:
                        pass
                elif 'relevance_score:' in line:
                    try:
                        relevance_score = float(line.split(':')[1].strip())
                    except:
                        pass
                elif 'avg_latency_ms:' in line:
                    try:
                        latency = float(line.split(':')[1].strip())
                    except:
                        pass

            if combined_score is not None:
                status = "success"
                self.log(f"Result: combined_score={combined_score:.4f}, relevance={relevance_score:.4f}, latency={latency:.2f}ms")

                # Check if new best
                if combined_score > self.best_score:
                    self.best_score = combined_score
                    self.best_config = config.copy()
                    self.log(f"🎉 NEW BEST! combined_score={combined_score:.4f}")

            else:
                status = "parse_error"
                self.log(f"Warning: Could not parse results from output")
                combined_score = -999.0
                relevance_score = 0.0

        except subprocess.TimeoutExpired:
            status = "timeout"
            elapsed = time.time() - start
            self.log(f"Experiment timed out after {elapsed:.1f}s")
            combined_score = -999.0
            relevance_score = 0.0

        except Exception as e:
            status = "error"
            elapsed = time.time() - start
            self.log(f"Experiment failed: {e}")
            combined_score = -999.0
            relevance_score = 0.0

        return {
            "combined_score": combined_score,
            "relevance_score": relevance_score or 0.0,
            "status": status,
            "description": description,
            "elapsed_seconds": elapsed,
            "config": config.copy()
        }

    def save_result(self, result: Dict[str, Any]):
        """Save result to results.tsv and internal tracking."""
        # Get git commit
        try:
            commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                            text=True).strip()
        except:
            commit = "unknown"

        # Save to TSV
        tsv_line = f"{commit}\t{result['combined_score']:.4f}\t{result['relevance_score']:.4f}\t{result['status']}\t{result['description']}\n"

        with open(RESULTS_FILE, "a") as f:
            f.write(tsv_line)

        # Track internally
        self.results.append(result)

    def should_continue(self) -> bool:
        """Check if we should continue running experiments."""
        if time.time() >= self.end_time:
            return False
        return True

    def print_summary(self):
        """Print summary of all experiments."""
        elapsed = time.time() - self.start_time
        hours = elapsed / 3600

        self.log("\n" + "="*60)
        self.log("AUTONOMOUS RAG RESEARCH SUMMARY")
        self.log("="*60)
        self.log(f"Total runtime: {hours:.2f} hours")
        self.log(f"Experiments run: {self.experiments_run}")
        self.log(f"Best combined_score: {self.best_score:.4f}")
        if self.best_config:
            self.log(f"Best config: {json.dumps(self.best_config, indent=2)}")

        # Count by status
        success_count = sum(1 for r in self.results if r['status'] == 'success')
        error_count = sum(1 for r in self.results if r['status'] == 'error')
        timeout_count = sum(1 for r in self.results if r['status'] == 'timeout')

        self.log(f"\nStatus breakdown:")
        self.log(f"  Success:  {success_count}")
        self.log(f"  Errors:   {error_count}")
        self.log(f"  Timeouts: {timeout_count}")

        # Top 5 results
        sorted_results = sorted([r for r in self.results if r['status'] == 'success'],
                               key=lambda x: x['combined_score'], reverse=True)[:5]

        self.log(f"\nTop 5 configurations:")
        for i, r in enumerate(sorted_results, 1):
            self.log(f"  {i}. {r['description']}: {r['combined_score']:.4f}")

        self.log("="*60)

    def run(self):
        """Main experiment loop."""
        self.log(f"Starting autonomous RAG research for {RUN_DURATION_HOURS} hours")
        self.log(f"End time: {datetime.fromtimestamp(self.end_time)}")
        self.log(f"Results will be saved to {RESULTS_FILE}")
        self.log("")

        iteration = 0
        while self.should_continue():
            iteration += 1
            self.log(f"\n--- Experiment {iteration} ---")

            # Generate config
            config = self.generate_config(iteration)

            # Run experiment
            result = self.run_experiment(config)
            self.experiments_run += 1

            # Save result
            self.save_result(result)

            # Small delay between experiments
            if self.should_continue():
                time.sleep(2)

        # Final summary
        self.print_summary()


if __name__ == "__main__":
    # Ensure we're in the right directory
    os.chdir(Path(__file__).parent)

    # Run autonomous research
    runner = ExperimentRunner(duration_hours=RUN_DURATION_HOURS)
    try:
        runner.run()
    except KeyboardInterrupt:
        runner.log("\nInterrupted by user")
        runner.print_summary()

"""
One-time document preparation for RAG autoresearch experiments.
Downloads sample documents, prepares questions, and provides evaluation utilities.

Usage:
    python prepare.py                  # full prep (download + index)
    python prepare.py --num-docs 100   # download only 100 docs (for testing)

Documents and index are stored in ~/.cache/autoresearch-rag/.
"""

import os
import sys
import time
import hashlib
import argparse
import json
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from pathlib import Path

# Optional ML dependencies
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

TIME_BUDGET = 300        # experiment time budget in seconds (5 minutes)
NUM_EVAL_QUESTIONS = 50  # number of questions for evaluation
MAX_CONTEXT_LENGTH = 4096  # max tokens for context
TOP_K_RETRIEVE = 10      # default number of docs to retrieve

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CACHE_DIR = Path(os.path.join(os.path.expanduser("~"), ".cache", "autoresearch-rag"))
DOCS_DIR = CACHE_DIR / "documents"
QUESTIONS_DIR = CACHE_DIR / "questions"

# For testing, we'll generate synthetic documents
SYNTHETIC_DOCS = True


# ---------------------------------------------------------------------------
# Data download and generation
# ---------------------------------------------------------------------------

def generate_synthetic_documents(num_docs=500):
    """Generate synthetic documents for testing."""
    os.makedirs(DOCS_DIR, exist_ok=True)

    topics = [
        "machine learning", "deep learning", "neural networks", "transformers",
        "attention mechanisms", "gradient descent", "backpropagation", "optimization",
        "computer vision", "natural language processing", "reinforcement learning",
        "generative models", "large language models", "embedding techniques",
        "retrieval systems", "vector databases", "semantic search", "information retrieval",
        "question answering", "document understanding", "text classification",
        "sequence modeling", "language models", "tokenization", "attention heads",
        "positional encoding", "layer normalization", "residual connections", "activation functions"
    ]

    templates = [
        "{topic} is a fundamental concept in modern artificial intelligence.",
        "The history of {topic} dates back to the early days of computer science.",
        "Recent advances in {topic} have revolutionized the field of AI.",
        "Understanding {topic} is essential for building intelligent systems.",
        "{topic} has applications in various domains including healthcare, finance, and technology.",
        "Researchers have made significant progress in {topic} over the past decade.",
        "The mathematical foundations of {topic} are based on linear algebra and calculus.",
        "Practical implementations of {topic} require careful consideration of computational efficiency.",
        "{topic} can be combined with other techniques to achieve better performance.",
        "Future directions in {topic} include scaling to larger models and datasets."
    ]

    existing = len(list(DOCS_DIR.glob("*.txt")))
    if existing >= num_docs:
        print(f"Documents: {existing} documents already exist at {DOCS_DIR}")
        return

    print(f"Documents: generating {num_docs - existing} synthetic documents...")

    for i in range(existing, num_docs):
        topic = topics[i % len(topics)]
        variant = (i // len(topics)) % len(templates)

        # Create document with multiple sentences
        sentences = []
        for j in range(5 + (i % 10)):
            t = topics[(i + j) % len(topics)]
            template = templates[(variant + j) % len(templates)]
            sentences.append(template.format(topic=t))

        content = " ".join(sentences)

        # Add some specific facts for retrieval
        facts = [
            f"The key innovation in {topic} involves learning hierarchical representations.",
            f"Performance of {topic} systems is measured using accuracy, precision, and recall.",
            f"Computational complexity of {topic} algorithms is typically O(n²) or worse.",
            f"State-of-the-art {topic} models use billions of parameters."
        ]
        content += " " + facts[i % len(facts)]

        filepath = DOCS_DIR / f"doc_{i:04d}.txt"
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"Document {i}\n\n{content}")

    print(f"Documents: {num_docs} documents ready at {DOCS_DIR}")


def generate_evaluation_questions(num_questions=50):
    """Generate evaluation questions with ground truth answers."""
    os.makedirs(QUESTIONS_DIR, exist_ok=True)

    filepath = QUESTIONS_DIR / "eval_questions.jsonl"
    if os.path.exists(filepath):
        print(f"Questions: evaluation questions already exist at {filepath}")
        return

    print(f"Questions: generating {num_questions} evaluation questions...")

    questions = []
    for i in range(num_questions):
        topic_idx = i % 28
        topic = [
            "machine learning", "deep learning", "neural networks", "transformers",
            "attention mechanisms", "gradient descent", "backpropagation", "optimization",
            "computer vision", "natural language processing", "reinforcement learning",
            "generative models", "large language models", "embedding techniques",
            "retrieval systems", "vector databases", "semantic search", "information retrieval",
            "question answering", "document understanding", "text classification",
            "sequence modeling", "language models", "tokenization", "attention heads",
            "positional encoding", "layer normalization", "residual connections", "activation functions"
        ][topic_idx]

        q_types = [
            f"What is {topic}?",
            f"Explain the history of {topic}.",
            f"What are the applications of {topic}?",
            f"Describe the mathematical foundations of {topic}.",
            f"What are recent advances in {topic}?",
        ]

        question = q_types[i % len(q_types)]
        best_doc_id = topic_idx + (i // 28) * 28

        questions.append({
            "question_id": i,
            "question": question,
            "answer_topic": topic,
            "best_doc_id": best_doc_id,
            "relevant_doc_range": [max(0, best_doc_id - 2), min(499, best_doc_id + 2)]
        })

    with open(filepath, "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")

    print(f"Questions: {num_questions} questions saved to {filepath}")


# ---------------------------------------------------------------------------
# Document loading and utilities (imported by rag.py)
# ---------------------------------------------------------------------------

@dataclass
class Document:
    doc_id: int
    content: str
    filepath: str


def load_documents(num_docs: int = None) -> List[Document]:
    """Load all documents from the documents directory."""
    doc_files = sorted(DOCS_DIR.glob("*.txt"))
    if num_docs is not None:
        doc_files = doc_files[:num_docs]

    documents = []
    for filepath in doc_files:
        doc_id = int(filepath.stem.split("_")[1])
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        documents.append(Document(doc_id=doc_id, content=content, filepath=str(filepath)))

    return documents


def load_evaluation_questions() -> List[Dict[str, Any]]:
    """Load evaluation questions from file."""
    filepath = QUESTIONS_DIR / "eval_questions.jsonl"
    questions = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            questions.append(json.loads(line))
    return questions


def chunk_document(content: str, chunk_size: int = 512, overlap: int = 50) -> List[str]:
    """
    Split a document into overlapping chunks.
    This is a utility that can be used by rag.py for chunking strategies.
    """
    chunks = []
    start = 0
    while start < len(content):
        end = start + chunk_size
        chunk = content[start:end]
        chunks.append(chunk)
        start = end - overlap if end < len(content) else end
    return chunks


# ---------------------------------------------------------------------------
# Evaluation metrics (DO NOT CHANGE — these are the fixed metrics)
# ---------------------------------------------------------------------------

def compute_relevance_score(retrieved_docs: List[Document], question: Dict[str, Any]) -> float:
    """
    Compute relevance score based on whether retrieved documents contain the answer topic.
    Higher is better.
    """
    answer_topic = question["answer_topic"].lower()
    relevant_range = question["relevant_doc_range"]

    score = 0.0
    for i, doc in enumerate(retrieved_docs):
        # Check if doc is in the relevant range
        if relevant_range[0] <= doc.doc_id <= relevant_range[1]:
            # Higher score for earlier retrieval
            score += 1.0 / (i + 1)

        # Check if content contains the topic
        if answer_topic in doc.content.lower():
            score += 0.5 / (i + 1)

    return min(score, 10.0)  # Cap at 10


def evaluate_rag_system(embed_func, retrieve_func, rerank_func, generate_func,
                        questions: List[Dict[str, Any]], batch_size: int = 10) -> Dict[str, float]:
    """
    Fixed evaluation harness for RAG systems.
    Returns a dictionary of metrics.

    DO NOT MODIFY — this is the ground truth evaluation.
    """
    documents = load_documents()

    total_relevance = 0.0
    total_latency = 0.0
    total_retrieved = 0
    successful_generations = 0

    for q in questions[:NUM_EVAL_QUESTIONS]:
        t0 = time.time()

        # Retrieve
        retrieved = retrieve_func(q["question"], documents, embed_func, top_k=TOP_K_RETRIEVE)

        # Rerank (if provided)
        if rerank_func is not None:
            retrieved = rerank_func(q["question"], retrieved)

        # Generate (if provided)
        if generate_func is not None:
            try:
                answer = generate_func(q["question"], retrieved)
                if answer and len(answer) > 10:
                    successful_generations += 1
            except Exception:
                pass

        t1 = time.time()

        # Score
        relevance = compute_relevance_score(retrieved, q)
        total_relevance += relevance
        total_latency += (t1 - t0)
        total_retrieved += len(retrieved)

    avg_relevance = total_relevance / len(questions[:NUM_EVAL_QUESTIONS])
    avg_latency_ms = (total_latency / len(questions[:NUM_EVAL_QUESTIONS])) * 1000
    generation_success_rate = successful_generations / len(questions[:NUM_EVAL_QUESTIONS])

    # Combined score: higher relevance is better, but we also care about latency
    # Score = relevance - latency_penalty
    latency_penalty = avg_latency_ms / 1000.0  # 1 second of latency = 1 point penalty
    combined_score = avg_relevance - latency_penalty

    return {
        "relevance_score": avg_relevance,
        "avg_latency_ms": avg_latency_ms,
        "generation_success_rate": generation_success_rate,
        "combined_score": combined_score,
    }


# ---------------------------------------------------------------------------
# Simple embedding baseline (can be used by rag.py)
# ---------------------------------------------------------------------------

class SimpleEmbedder:
    """Simple TF-IDF style embedding for baseline."""

    def __init__(self):
        self.word_to_idx = {}
        self.document_frequencies = {}
        self.num_docs = 0
        self.fitted = False

    def fit(self, documents: List[Document]):
        """Build vocabulary and document frequencies."""
        if not HAS_NUMPY:
            raise ImportError("numpy is required for embeddings. Install with: pip install numpy")

        for doc in documents:
            self.num_docs += 1
            words = set(self._tokenize(doc.content.lower()))
            for word in words:
                self.document_frequencies[word] = self.document_frequencies.get(word, 0) + 1

        # Build vocabulary
        vocab = sorted(self.document_frequencies.keys())
        self.word_to_idx = {w: i for i, w in enumerate(vocab)}
        self.fitted = True

    def _tokenize(self, text: str) -> List[str]:
        """Simple whitespace tokenizer."""
        return text.split()

    def embed(self, text: str):
        """Create TF-IDF style embedding."""
        if not HAS_NUMPY:
            raise ImportError("numpy is required for embeddings. Install with: pip install numpy")
        if not self.fitted:
            raise ValueError("Embedder must be fitted before use")

        words = self._tokenize(text.lower())
        embedding = np.zeros(len(self.word_to_idx))

        word_counts = {}
        for word in words:
            word_counts[word] = word_counts.get(word, 0) + 1
        for word, count in word_counts.items():
            if word in self.word_to_idx:
                # TF-IDF style weighting
                tf = count / len(words)
                idf = np.log(self.num_docs / (1 + self.document_frequencies.get(word, 1)))
                embedding[self.word_to_idx[word]] = tf * idf

        # L2 normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding

    def embed_batch(self, texts: List[str]):
        """Embed multiple texts."""
        if not HAS_NUMPY:
            raise ImportError("numpy is required for embeddings. Install with: pip install numpy")
        return np.array([self.embed(text) for text in texts])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare documents and questions for RAG autoresearch")
    parser.add_argument("--num-docs", type=int, default=500, help="Number of documents to generate")
    parser.add_argument("--num-questions", type=int, default=50, help="Number of evaluation questions")
    args = parser.parse_args()

    print(f"Cache directory: {CACHE_DIR}")
    print()

    # Step 1: Generate documents
    generate_synthetic_documents(args.num_docs)
    print()

    # Step 2: Generate evaluation questions
    generate_evaluation_questions(args.num_questions)
    print()

    print("Done! Ready for RAG experiments.")
    if not HAS_NUMPY:
        print("Note: numpy is not installed. Install with: pip install numpy")
    if not HAS_TORCH:
        print("Note: torch is not installed. Install with: pip install torch")

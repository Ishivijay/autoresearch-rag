"""
RAG autoresearch script. Single-file implementation.
The agent modifies this file to experiment with different RAG strategies.

Usage: python rag.py
"""

import os
import sys
import time
import math
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare import (
    TIME_BUDGET, NUM_EVAL_QUESTIONS, TOP_K_RETRIEVE,
    load_documents, load_evaluation_questions, evaluate_rag_system,
    SimpleEmbedder, Document, chunk_document
)

# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly, no CLI flags needed)
# ---------------------------------------------------------------------------

# Embedding settings
EMBEDDING_DIM = 64              # dimension of embeddings
USE_LEARNED_EMBEDDINGS = True   # use neural embeddings vs. SimpleEmbedder baseline

# Chunking strategy
CHUNK_SIZE = 1024               # characters per chunk
CHUNK_OVERLAP = 50         # overlap between chunks

# Retrieval settings
RETRIEVAL_TOP_K = 10             # number of documents to retrieve
USE_QUERY_EXPANSION = False      # expand query with simple variants

# Reranking settings
USE_RERANKING = True             # use cross-encoder reranking
RERANK_TOP_N = 5                 # number of docs kept after reranking

# Generation settings
USE_GENERATION = True            # enable answer generation
GENERATION_MAX_LENGTH = 100  # max tokens in generated answer
TEMPERATURE = 0.7                # sampling temperature


# ---------------------------------------------------------------------------
# Embedding Models
# ---------------------------------------------------------------------------

class LearnedEmbedder(nn.Module):
    """Neural network-based embedder using a simple transformer architecture."""

    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.embed_dim = embed_dim

        # Token embedding
        self.token_embed = nn.Embedding(vocab_size, embed_dim)

        # Positional encoding
        self.pos_embed = nn.Parameter(torch.randn(512, embed_dim) * 0.02)

        # Simple transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4,
            dim_feedforward=hidden_dim,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim)
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        token_ids: (batch, seq_len) or (seq_len,) for single example
        Returns: (batch, embed_dim) or (embed_dim,)
        """
        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(0)

        batch_size, seq_len = token_ids.shape
        seq_len = min(seq_len, 512)

        # Token embeddings
        x = self.token_embed(token_ids[:, :seq_len])

        # Add positional encoding
        x = x + self.pos_embed[:seq_len]

        # Transformer encoding
        x = self.transformer(x)

        # Pooling (mean)
        mask = (token_ids[:, :seq_len] > 0).float().unsqueeze(-1)
        pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        # Output projection
        output = self.output_proj(pooled)

        # L2 normalize
        output = F.normalize(output, p=2, dim=-1)

        return output.squeeze(0) if batch_size == 1 else output


class SimpleTokenizer:
    """Simple character-level tokenizer for the learned embedder."""

    def __init__(self):
        self.char_to_idx = {"<pad>": 0, "<unk>": 1}
        self.idx_to_char = {0: "<pad>", 1: "<unk>"}
        self.vocab_size = 2

    def fit(self, texts: List[str]):
        """Build vocabulary from texts."""
        for text in texts:
            for char in text:
                if char not in self.char_to_idx:
                    self.char_to_idx[char] = self.vocab_size
                    self.idx_to_char[self.vocab_size] = char
                    self.vocab_size += 1

    def encode(self, text: str, max_len: int = 512) -> torch.Tensor:
        """Encode text to token IDs."""
        ids = [self.char_to_idx.get(c, 1) for c in text[:max_len]]
        if len(ids) < max_len:
            ids = ids + [0] * (max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def batch_encode(self, texts: List[str], max_len: int = 512) -> torch.Tensor:
        """Encode multiple texts."""
        return torch.stack([self.encode(text, max_len) for text in texts])


# ---------------------------------------------------------------------------
# Reranking Models
# ---------------------------------------------------------------------------

class CrossEncoderReranker(nn.Module):
    """Cross-encoder reranker for scoring query-document pairs."""

    def __init__(self, embed_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.embed_dim = embed_dim

        self.scoring = nn.Sequential(
            nn.Linear(embed_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, query_emb: torch.Tensor, doc_emb: torch.Tensor) -> torch.Tensor:
        """
        Score query-document pair.
        query_emb: (embed_dim,) or (batch, embed_dim)
        doc_emb: (embed_dim,) or (batch, embed_dim)
        Returns: score tensor
        """
        if query_emb.dim() == 1:
            query_emb = query_emb.unsqueeze(0)
        if doc_emb.dim() == 1:
            doc_emb = doc_emb.unsqueeze(0)

        # Features: query, doc, query*doc interaction
        interaction = query_emb * doc_emb
        features = torch.cat([query_emb, doc_emb, interaction], dim=-1)

        score = self.scoring(features)
        return score.squeeze(-1)


# ---------------------------------------------------------------------------
# Generation Model
# ---------------------------------------------------------------------------

class SimpleGenerator(nn.Module):
    """Simple answer generator using retrieved context."""

    def __init__(self, embed_dim: int, vocab_size: int, hidden_dim: int = 256):
        super().__init__()
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size

        # Context encoding
        self.context_proj = nn.Linear(embed_dim, hidden_dim)

        # Generation decoder (simple GRU)
        self.decoder = nn.GRU(hidden_dim + vocab_size, hidden_dim, batch_first=True)

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, vocab_size)

    def forward(self, context_emb: torch.Tensor, max_length: int = 100,
                temperature: float = 0.7) -> str:
        """
        Generate answer from context embedding.
        context_emb: (embed_dim,)
        Returns: generated text
        """
        with torch.no_grad():
            # Project context
            hidden = self.context_proj(context_emb).unsqueeze(0)  # (1, 1, hidden)

            # Start with unknown token
            input_tok = torch.zeros(1, 1, self.vocab_size)
            input_tok[0, 0, 1] = 1.0  # <unk> token

            generated_ids = []

            for _ in range(max_length):
                # Decode step
                output, hidden = self.decoder(input_tok, hidden)
                logits = self.output_proj(output)

                # Sample
                probs = F.softmax(logits / temperature, dim=-1)
                next_token = torch.multinomial(probs[0, 0], 1).item()

                if next_token == 0:  # <pad>
                    break

                generated_ids.append(next_token)

                # Next input
                input_tok = torch.zeros(1, 1, self.vocab_size)
                input_tok[0, 0, next_token] = 1.0

            return " ".join([f"token_{i}" for i in generated_ids])


# ---------------------------------------------------------------------------
# RAG System Functions (these are what get modified by the agent)
# ---------------------------------------------------------------------------

def create_embedding_function(documents: List[Document]):
    """
    Create the embedding function. This is a key component to experiment with.
    Returns a function that takes text and returns an embedding.
    """
    if not USE_LEARNED_EMBEDDINGS:
        # Use simple TF-IDF embedder
        embedder = SimpleEmbedder()
        embedder.fit(documents)

        def embed_fn(text: str) -> np.ndarray:
            return embedder.embed(text)

        return embed_fn, None

    else:
        # Use learned neural embedder
        tokenizer = SimpleTokenizer()
        all_texts = [doc.content for doc in documents]
        tokenizer.fit(all_texts)

        embedder = LearnedEmbedder(
            vocab_size=tokenizer.vocab_size,
            embed_dim=EMBEDDING_DIM
        )

        # Initialize with simple pretrained weights (random init for now)
        # In a real system, you might load pretrained embeddings here

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        embedder = embedder.to(device)
        embedder.eval()

        def embed_fn(text: str) -> np.ndarray:
            tokens = tokenizer.encode(text).unsqueeze(0).to(device)
            with torch.no_grad():
                emb = embedder(tokens)
            return emb.cpu().numpy()

        return embed_fn, embedder


def create_reranker(embed_dim: int):
    """Create the reranking model."""
    if not USE_RERANKING:
        return None

    reranker = CrossEncoderReranker(embed_dim=embed_dim)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reranker = reranker.to(device)
    reranker.eval()

    return reranker


def retrieve_function(query: str, documents: List[Document],
                     embed_fn: Callable[[str], np.ndarray],
                     top_k: int = RETRIEVAL_TOP_K) -> List[Document]:
    """
    Retrieve top-k documents for a query.
    This is a key function to experiment with.
    """
    # Query expansion (if enabled)
    queries = [query]
    if USE_QUERY_EXPANSION:
        # Simple expansion: add lowercase and variants
        queries.append(query.lower())
        words = query.split()
        if len(words) > 1:
            queries.append(" ".join(words[:-1]))  # without last word

    # Compute query embedding
    query_emb = np.mean([embed_fn(q) for q in queries], axis=0)

    # Compute all document embeddings
    doc_embeddings = np.array([embed_fn(doc.content) for doc in documents])

    # Compute similarities
    similarities = np.dot(doc_embeddings, query_emb)

    # Get top-k
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    top_indices = top_indices.tolist()

    # Handle scalar case
    if isinstance(top_indices, (int, np.integer)):
        top_indices = [int(top_indices)]

    return [documents[i] for i in top_indices]


def rerank_function(query: str, retrieved_docs: List[Document],
                   embed_fn: Callable[[str], np.ndarray],
                   reranker: Optional[nn.Module] = None) -> List[Document]:
    """
    Rerank retrieved documents.
    This is another key function to experiment with.
    """
    if reranker is None or not USE_RERANKING:
        return retrieved_docs[:RERANK_TOP_N]

    device = next(reranker.parameters()).device
    query_emb = torch.from_numpy(embed_fn(query)).float().to(device)

    # Score each document
    scores = []
    for doc in retrieved_docs:
        doc_emb = torch.from_numpy(embed_fn(doc.content)).float().to(device)
        with torch.no_grad():
            score = reranker(query_emb, doc_emb)
        scores.append(score.item())

    # Sort by score
    sorted_docs = [d for _, d in sorted(zip(scores, retrieved_docs), key=lambda x: -x[0])]

    return sorted_docs[:RERANK_TOP_N]


def create_generator(embed_dim: int, vocab_size: int):
    """Create the answer generation model."""
    if not USE_GENERATION:
        return None

    generator = SimpleGenerator(embed_dim=embed_dim, vocab_size=vocab_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = generator.to(device)
    generator.eval()

    return generator


def generate_function(query: str, retrieved_docs: List[Document],
                     embed_fn: Callable[[str], np.ndarray],
                     generator: Optional[nn.Module] = None,
                     tokenizer: Optional[SimpleTokenizer] = None) -> str:
    """
    Generate an answer from retrieved documents.
    This is the final component to experiment with.
    """
    if generator is None or not USE_GENERATION:
        # Simple baseline: concatenate top documents
        return " ".join([d.content[:200] for d in retrieved_docs[:3]])

    device = next(generator.parameters()).device

    # Combine query and document contexts
    contexts = [query] + [d.content for d in retrieved_docs[:3]]
    context_emb = np.mean([embed_fn(c) for c in contexts], axis=0)
    context_emb = torch.from_numpy(context_emb).float().to(device)

    with torch.no_grad():
        answer = generator(context_emb, max_length=GENERATION_MAX_LENGTH,
                          temperature=TEMPERATURE)

    return answer


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("RAG Autoresearch - Experiment Runner")
    print("=" * 60)

    t_start = time.time()

    # Load data
    print("\n[1/5] Loading documents...")
    documents = load_documents()
    print(f"      Loaded {len(documents)} documents")

    print("\n[2/5] Loading evaluation questions...")
    questions = load_evaluation_questions()
    print(f"      Loaded {len(questions)} questions")

    # Create components
    print("\n[3/5] Creating embedding function...")
    embed_fn, embedder_model = create_embedding_function(documents)
    embed_dim = EMBEDDING_DIM
    print(f"      Embedding dimension: {embed_dim}")
    print(f"      Learned embeddings: {USE_LEARNED_EMBEDDINGS}")

    print("\n[4/5] Creating reranker...")
    reranker = create_reranker(embed_dim)
    print(f"      Reranking enabled: {USE_RERANKING}")

    print("\n[5/5] Creating generator...")
    vocab_size = 128  # For simple tokenizer
    generator = create_generator(embed_dim, vocab_size)
    print(f"      Generation enabled: {USE_GENERATION}")

    # Prepare functions for evaluation
    def eval_retrieve_fn(query, docs, embed_fn, top_k):
        return retrieve_function(query, docs, embed_fn, top_k)

    def eval_rerank_fn(query, retrieved_docs):
        return rerank_function(query, retrieved_docs, embed_fn, reranker)

    def eval_generate_fn(query, retrieved_docs):
        return generate_function(query, retrieved_docs, embed_fn, generator)

    # Run evaluation
    print("\n" + "=" * 60)
    print("Running evaluation...")
    print("=" * 60)

    t_eval_start = time.time()

    results = evaluate_rag_system(
        embed_func=embed_fn,
        retrieve_func=eval_retrieve_fn,
        rerank_func=eval_rerank_fn if USE_RERANKING else None,
        generate_func=eval_generate_fn if USE_GENERATION else None,
        questions=questions,
        batch_size=10
    )

    t_eval_end = time.time()
    eval_time = t_eval_end - t_eval_start

    # Print results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"relevance_score:     {results['relevance_score']:.4f}")
    print(f"avg_latency_ms:      {results['avg_latency_ms']:.2f}")
    print(f"generation_success:  {results['generation_success_rate']:.2%}")
    print(f"combined_score:      {results['combined_score']:.4f}")
    print("=" * 60)

    t_end = time.time()
    total_time = t_end - t_start

    print(f"\neval_seconds:        {eval_time:.1f}")
    print(f"total_seconds:       {total_time:.1f}")
    print(f"num_documents:       {len(documents)}")
    print(f"num_questions:       {min(NUM_EVAL_QUESTIONS, len(questions))}")
    print(f"embedding_dim:       {embed_dim}")

    return results


if __name__ == "__main__":
    main()

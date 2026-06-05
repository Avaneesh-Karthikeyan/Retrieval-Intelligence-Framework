# Retrieval Benchmark Framework

A comprehensive, multi-paradigm Retrieval-Augmented Generation (RAG) framework designed to rigorously evaluate and visualize different indexing, retrieval, and generation strategies against a cross-domain corpus.

This framework goes beyond standard vector search by implementing and benchmarking 4 completely different retrieval paradigms: Dense, Lexical, Structural, and Conceptual.

---

## Architectural Paradigms

The platform evaluates 6 distinct pipelines across 4 underlying retrieval philosophies:

### 1. Dense Retrieval (Semantic)
Embedding-based semantic search using vector similarity (L2/Cosine).
* Semantic RAG (FAISS)
* Chroma RAG (ChromaDB)
* Overlap RAG (Sliding Window Context)

### 2. Lexical Retrieval (Keyword)
Keyword-driven retrieval using traditional probabilistic text matching.
* BM25 RAG (Sparse Keyword Matching)

### 3. Structural Retrieval (Hierarchical)
Document-aware retrieval preserving physical layout hierarchy and boundaries.
* PageTree RAG (Structural Traversal)

### 4. Conceptual Retrieval (Knowledge Graph)
Graph-based retrieval using extracted semantic ontologies and entity relationships.
* KnowledgeTree RAG (Semantic Graph Nodes)

---

## Folder Structure

Based on the latest project architecture:

```text
rag-benchmark/
├── assets/                 # Static assets for the dashboard
├── configs/                # YAML configuration files
│   └── benchmark_config.yaml
├── data/
│   ├── processed/          # Pre-built vector indexes, DBs, and benchmark metrics
│   │   ├── bm25_index/
│   │   ├── chroma_db/
│   │   ├── dashboard_metrics/
│   │   ├── faiss_index/
│   │   └── knowledge_tree/
│   └── raw/                # The multi-domain PDF corpus
├── src/                    # Core source code
│   ├── core/               # Logging and foundational utilities
│   ├── features/           # Main business logic
│   │   ├── benchmark/      # Automated evaluation runner
│   │   ├── dashboard/      # Streamlit Analytics Dashboard
│   │   ├── ingestion/      # Document parsing and chunking
│   │   └── rag/            # 6 RAG pipeline implementations
│   ├── infrastructure/     # External integrations (LLM, Embeddings)
│   └── shared/             # Shared document models
├── tests/                  # Unit tests for chunking, retrievers, and pipelines
├── README.md               # Project overview
├── SETUP_GUIDE.md          # Step-by-step installation instructions
└── requirements.txt        # Python dependencies
```

---

## Interactive Dashboard

The platform includes a premium analytics dashboard built with Streamlit and Plotly.

The dashboard features:
* Pipeline Explorer: Deep-dive into the architectural mechanics of all 6 pipelines.
* Benchmark Analytics: Interactive data storytelling, featuring Efficiency Frontier scatter plots and Dumbbell comparison charts.
* KnowledgeTree Explorer: A visual interface for exploring the semantic graph nodes and entity relationships.

For instructions on how to install dependencies and launch the dashboard locally, please see the [SETUP_GUIDE.md](SETUP_GUIDE.md).

---

## Future Roadmap

* Hybrid Retrieval (RRF): Implement Reciprocal Rank Fusion to combine Semantic FAISS and Sparse BM25 scores.
* Cross-Encoder Reranking: Inject a dedicated reranker (e.g., bge-reranker-base) into the pipeline.
* LLM-as-a-Judge: Replace lexical hallucination heuristics with true semantic evaluation via frameworks like RAGAS or TruLens.

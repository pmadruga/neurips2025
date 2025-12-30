# NeurIPS 2025 - Information Retrieval Papers

Feynman Technique analyses of 14 Information Retrieval papers from NeurIPS 2025 covering retrieval-augmented generation (RAG), document ranking, search systems, and graph-based retrieval.

## Overview

This repository contains in-depth analyses of state-of-the-art Information Retrieval research from NeurIPS 2025. Each paper is analyzed using the **Feynman Technique** - explaining complex concepts in simple terms with analogies and practical examples.

Papers were discovered using [NeurIPS Zero Entropy Search](https://neurips.zeroentropy.dev/).

## Papers

### Iterative Search & Reasoning
1. **ExSearch** - Iterative Self-Incentivization for multi-hop search (+7.8% F1)
2. **InForage** - Search-enhanced reasoning with information foraging (74.1% success)

### Ranking & Efficiency
3. **BlockRank** - Scalable ranking via structured sparse attention (4-5x faster)
4. **AcuRank** - Uncertainty-aware adaptive reranking (25% fewer calls)
5. **Adaptive Beam Search** - Distance-based termination for ANN search (10-50% fewer computations)

### Graph-Based RAG
6. **RAG4GFM** - Graph RAG for foundation models (7x faster updates, 60% less memory)
7. **GraphFlow** - Flow-based KG retrieval with diversity (~10% over GPT-4o)
8. **HyperGraphRAG** - N-ary relationship modeling (+7.45 F1 improvement)
9. **GFM-RAG** - Graph foundation model with zero-shot transfer (87.1% recall)
10. **CoRGII** - Graph tokenization for inverted indices (50% retrieval reduction)

### Evaluation & Benchmarking
11. **FreshStack** - Realistic benchmarks from Stack Overflow + GitHub
12. **HawkBench** - 4-level RAG evaluation framework
13. **CoopRAG** - [Note: directory contains HawkBench duplicate]

### System Design
14. **RAGRouter** - Document-aware LLM routing (+3.61% accuracy)

## Repository Structure

```
neurips2025/
├── papers_synthesis.md          # Cross-paper insights and connections
├── paper1_exsearch/
│   ├── paper.pdf
│   └── feynman_analysis.md
├── paper2_blockrank/
│   ├── paper.pdf
│   └── feynman_analysis.md
├── paper3_inforage/
│   ├── paper.pdf
│   └── feynman_analysis.md
└── ... (14 papers total)
```

## Key Insights

The papers share a common theme: **"Focus computational resources where uncertainty is highest and skip operations where confidence is already high"**

Main themes emerge:
- **Iterative Search** (Papers 1, 2): Multi-hop reasoning and information foraging
- **Ranking Efficiency** (Papers 3, 4, 5): Sparse attention, adaptive reranking, and beam search
- **Graph-Based RAG** (Papers 6-10): Foundation models, flow networks, hypergraphs, and tokenization
- **Evaluation & Benchmarking** (Papers 11, 12): Realistic datasets and multi-level frameworks
- **System Design** (Paper 14): Intelligent routing and adaptive architectures

See [`papers_synthesis.md`](papers_synthesis.md) for detailed cross-paper analysis.

## What's in Each Analysis

Each `feynman_analysis.md` includes:
- Simple explanations with real-world analogies
- Problem context and motivation
- Step-by-step method explanations
- Technical deep dives with formulas
- Results and key takeaways
- Self-test questions

## Quick Start

**For quick understanding**: Read any paper's `feynman_analysis.md` sections 1-3

**For research context**: Start with [`papers_synthesis.md`](papers_synthesis.md)

**Recommended order**: Paper 11 → 12 → 1 → 2 → 9 → 7 → 8 → 6 → 10 → 3 → 4 → 5 → 14 → Synthesis

## The Feynman Technique

These analyses follow Richard Feynman's learning method:
1. Explain concepts in simple terms
2. Identify gaps in understanding
3. Use analogies to clarify
4. Simplify until crystal clear

This ensures deep understanding rather than superficial memorization.

---

## ⚠️ Disclaimer & Contributions

**Important**: This repository may not include all relevant Information Retrieval papers from NeurIPS 2025. The papers included here were discovered through [NeurIPS Zero Entropy Search](https://neurips.zeroentropy.dev/), but there's a chance that other relevant papers exist.

**Found a missing paper?** Contributions are welcome! If you notice any missing papers or have suggestions for additional analyses, please:
- Open a Pull Request with the paper and analysis (following the Feynman Technique format)
- Or open an Issue at https://github.com/pmadruga/neurips2025

Your contributions help make this a more comprehensive resource for the community!

---

**Last Updated**: December 29, 2025

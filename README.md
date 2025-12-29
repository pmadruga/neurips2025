# NeurIPS 2025 - Information Retrieval Papers

Feynman Technique analyses of 8 Information Retrieval papers from NeurIPS 2025 covering retrieval-augmented generation (RAG), document ranking, and search systems.

## Overview

This repository contains in-depth analyses of state-of-the-art Information Retrieval research from NeurIPS 2025. Each paper is analyzed using the **Feynman Technique** - explaining complex concepts in simple terms with analogies and practical examples.

## Papers

1. **ExSearch** - Iterative Self-Incentivization for multi-hop search (+7.8% F1)
2. **BlockRank** - Scalable ranking via structured sparse attention (4-5x faster)
3. **InForage** - Search-enhanced reasoning with information foraging (74.1% success)
4. **FreshStack** - Realistic benchmarks from Stack Overflow + GitHub
5. **AcuRank** - Uncertainty-aware adaptive reranking (25% fewer calls)
6. **HawkBench** - 4-level RAG evaluation framework
7. **CoopRAG** - [Note: directory contains HawkBench duplicate]
8. **RAGRouter** - Document-aware LLM routing (+3.61% accuracy)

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
└── ... (8 papers total)
```

## Key Insights

The papers share a common theme: **"Focus computational resources where uncertainty is highest and skip operations where confidence is already high"**

Three main pillars emerge:
- **Retrieval Strategy** (Papers 1, 3): Iterative search vs single-pass retrieval
- **Ranking Efficiency** (Papers 2, 5): Sparse attention and adaptive reranking
- **System Design** (Papers 4, 6, 8): Evaluation frameworks and intelligent routing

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

**Recommended order**: Paper 4 → 6 → 1 → 3 → 2 → 5 → 8 → Synthesis

## The Feynman Technique

These analyses follow Richard Feynman's learning method:
1. Explain concepts in simple terms
2. Identify gaps in understanding
3. Use analogies to clarify
4. Simplify until crystal clear

This ensures deep understanding rather than superficial memorization.

---

**Last Updated**: December 12, 2024

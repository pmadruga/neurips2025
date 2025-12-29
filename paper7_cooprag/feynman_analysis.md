# Feynman Technique Analysis: HawkBench

## Paper: "HawkBench: Investigating Resilience of RAG Methods on Stratified Information-Seeking Tasks"

**Note**: This directory is named "cooprag" but contains the HawkBench paper.

---

## 1. The Big Idea (Explain it Simply)

**What is this paper about?**

Imagine you're testing different search assistants (like asking ChatGPT to search the web for answers). Some questions are easy ("What's the capital of France?"), while others are hard ("Explain how climate change affects ocean currents"). You'd want to know: which assistant handles ALL types of questions well, not just the easy ones?

HawkBench is like a comprehensive driving test for AI search systems (called RAG systems). Instead of just testing highway driving, it tests:
- **Easy factoid questions** (like asking for a specific address)
- **Tricky factoid questions** (where you need to figure out what they're asking first)
- **Explanation questions** (like asking for driving directions with landmarks)
- **Complex synthesis questions** (like "how has urban planning affected traffic in major cities?")

The big finding: **No single RAG method is good at everything**. Systems that excel at simple lookups struggle with complex reasoning, and vice versa.

---

## 2. The Problem Being Solved

### Why does this matter?

Modern AI systems like ChatGPT use **Retrieval-Augmented Generation (RAG)**: they search external documents and use that information to answer your questions. But existing ways to test these systems have major flaws:

**Current Benchmark Problems:**

1. **Fragmented Testing**: Each benchmark tests only ONE type of question (like only testing parallel parking, never highway driving)
   - LegalBench-RAG: Only legal questions
   - MultiHop-RAG: Only multi-step reasoning
   - CRAG: Only factual questions

2. **Unfair Playing Field**: Different benchmarks use different knowledge sources (Wikipedia vs. web snippets), making comparisons impossible
   - It's like comparing cars tested on different road conditions

3. **Knowledge Leakage**: LLMs are often trained on the same sources (like Wikipedia) used in tests, so they're partially memorizing, not retrieving
   - Like students having seen the test questions before

4. **Limited Diversity**: Most benchmarks focus on simple factoid questions ("When was X born?") and ignore complex reasoning questions

**The Gap**: We have NO comprehensive benchmark that tests RAG systems across diverse question types using the same knowledge base.

---

## 3. How HawkBench Works (The Solution)

### Core Innovation: Stratified Task Levels

HawkBench categorizes information-seeking tasks along **two dimensions**:

#### Dimension 1: Referencing (How Hard to Find?)
- **Explicit Intent**: Question clearly states what it wants
  - "What is OpenAI's most recent AI model?"
- **Implicit Intent**: Question requires inference
  - "Has the company that proposed MLA made any recent advancements?" (You need to figure out: MLA → DeepSeek → Search for DeepSeek)

#### Dimension 2: Reasoning (How Hard to Answer?)
- **Factoid Query**: Answer can be directly extracted
  - Like copying an address from a document
- **Rationale Query**: Answer requires synthesizing multiple pieces
  - Like explaining "why" something works

### The Four Levels

**Level 1: Explicit Factoid** (Easiest)
- Clear question, direct answer
- Example: "What is OpenAI's most recent AI model?"
- Answer in text: "OpenAI announced GPT-o3 in Dec. 2024"
- **Challenge**: Precise retrieval needed

**Level 2: Implicit Factoid**
- Hidden intent, direct answer once you find it
- Example: "Has the company that proposed MLA made any recent advancements?"
- Steps: Infer (MLA → DeepSeek) → Retrieve → Extract answer
- **Challenge**: Query understanding + retrieval

**Level 3: Explicit Rationale**
- Clear question, but answer requires synthesis
- Example: "How do recent techniques enhance long-context processing in LLMs?"
- Answer spread across multiple documents
- **Challenge**: Broad retrieval + information integration

**Level 4: Implicit Rationale** (Hardest)
- Hidden intent + requires synthesis
- Example: "How have recent LLM techniques impacted the NLP community?"
- Steps: Infer intent → Retrieve broadly → Synthesize global explanation
- **Challenge**: Everything - query understanding, global retrieval, complex reasoning

### Mathematical Framework

HawkBench models RAG as an information-refinement process:

```
Knowledge Base (X) → Retrieved Docs (Z) → Answer (Y)
```

**Ideal retrieval**: `I(X,Z) = I(Y,Z)`
- Z contains all info needed for Y, nothing more
- In reality: Hard to achieve due to biases in retrieval and generation

**Two inequalities show the tradeoffs:**
- More referencing: `I(X,Z)` increases (retrieving more context)
- More reasoning: `I(Z,Y)` decreases (larger gap between retrieved and answer)

---

## 4. Dataset Construction

### Domain Thoroughness

**229 domain-specific texts** across 8 domains:
- Technology, Art, Humanities, Science (textbooks)
- Academic papers (arXiv)
- Financial reports
- Legal contracts
- Novels

**Why domain-specific?** LLMs already know general knowledge (from Wikipedia in training). Real challenge is specialized knowledge.

### Annotation Process

**Three-step pipeline:**

1. **Configuration**: Select target level (1-4) and domain
2. **QA Generation**:
   - GPT-4o or DeepSeek-V3 generates question-answer pairs
   - L1: Sample 1K tokens context
   - L2: Generate L1 query, retrieve passages, transform to implicit
   - L3/L4: Sample up to 120K tokens for aggregation queries
3. **Quality Control**:
   - Expert annotators (PhD students) review
   - Discard invalid questions (~6-29% depending on level)
   - Manually edit answers (~40-48% need editing)

**Annotation costs:**
- 3 annotators × 1 week full-time
- ~$3,000 in salaries
- $597 GPT-4o API + $278 DeepSeek-V3 API

### Final Dataset

- **1,600 test samples**
- 400 per level, 50 per domain per level
- Evenly distributed
- Only 26MB compressed
- Apache License 2.0

---

## 5. Key Experimental Findings

### Methods Tested

**Standard RAG**: Retrieve top-k passages, generate answer

**Enhanced RAG**:
- HyDE: Generate hypothetical document first
- RQRAG: Rewrite query into sub-queries

**Global RAG** (use structured representations):
- MemoRAG: Memory-based indexing
- GraphRAG: Graph-based knowledge structure

**Long-context LLMs**: Process entire knowledge base
- Vanilla LLMs
- Lingua-2 (prompt compression)
- MInference (accelerated attention)

### Main Results

| Method | Level 1 | Level 2 | Level 3 | Level 4 |
|--------|---------|---------|---------|---------|
| **Standard RAG** | ✅ 57.5 | ✅ 38.6 | ❌ 27.3 | ❌ 18.3 |
| **HyDE (Enhanced)** | ✅✅ **73.5** | ✅✅ **44.5** | ✅ 28.0 | ❌ 18.4 |
| **MemoRAG (Global)** | ❌ 50.2 | ❌ 37.3 | ✅✅ **34.1** | ✅✅ **35.0** |
| **GraphRAG (Global)** | ❌ 57.4 | ❌ 37.0 | ✅ 32.5 | ✅ 28.7 |
| **Long LLMs** | ❌ 12.9 | ❌ 11.5 | ✅ 24.0 | ✅ 33.2 |

*(Scores are F1/S-F1 metrics)*

**Key Insights:**

1. **No Universal Winner**:
   - Enhanced RAG dominates L1-L2 (factoid queries)
   - Global RAG dominates L3-L4 (rationale queries)
   - NO method works well across all levels

2. **Factoid vs. Rationale Tradeoff**:
   - Global methods HURT performance on simple factoids (over-referencing adds noise)
   - But HELP performance on complex rationales (broad context aids synthesis)

3. **Long LLMs Underperform**:
   - Bad at factoids (too much noise in long context)
   - Good at rationales (strong reasoning over long context)
   - But: Highest latency, not practical

4. **Top-k Sweet Spot Varies**:
   - Factoid queries: Low k (5) is optimal (precision > recall)
   - Rationale queries: High k (50) is better (recall > precision)

### Domain-Specific Patterns

- **Structured domains** (Finance, Legal): All methods perform well on factoids (clear, precise text)
- **Explanatory domains** (Papers): Global RAG excels (explicit reasoning to aggregate)
- **Narrative domains** (Novels, Art, Humanities): Global RAG better at L4 (handling ambiguity)

---

## 6. Analogies to Understand HawkBench

### Analogy 1: Restaurant Critics

Imagine testing food critics across 4 types of reviews:

**L1 (Explicit Factoid)**: "What is the address of Le Bernardin?"
- Clear question, factual answer

**L2 (Implicit Factoid)**: "Where is the 3-Michelin-star French seafood restaurant in NYC?"
- Must infer: 3-star French seafood NYC → Le Bernardin → Give address

**L3 (Explicit Rationale)**: "What makes French seafood restaurants successful in NYC?"
- Synthesize multiple restaurant reviews to explain patterns

**L4 (Implicit Rationale)**: "How has French cuisine influenced fine dining in major US cities?"
- Infer scope (French cuisine → fine dining → US cities) + Global synthesis

**HawkBench finding**: A critic who's great at finding addresses struggles with trend analysis, and vice versa!

### Analogy 2: Library Research

**L1**: "Find me the book 'Thinking, Fast and Slow'"
- Catalog search → Done

**L2**: "Find me the book about two systems of thinking by the Nobel laureate psychologist"
- Figure out: Nobel psychologist + two systems → Kahneman → "Thinking, Fast and Slow"

**L3**: "Summarize the main theories about cognitive biases in psychology"
- Retrieve multiple books → Synthesize common themes

**L4**: "How has behavioral economics changed our understanding of human decision-making?"
- Infer scope (behavioral economics → decision-making) → Read broadly → Synthesize history

**HawkBench**: Tests if your research assistant can handle ALL these task types, not just catalog lookups!

### Analogy 3: Medical Diagnosis

**L1**: "What is the patient's blood pressure reading?"
- Look at chart → Answer

**L2**: "What is the reading from the standard circulation test?"
- Infer: standard circulation test → blood pressure → Answer

**L3**: "Explain the patient's cardiovascular risk factors"
- Integrate: blood pressure + cholesterol + family history + smoking → Comprehensive assessment

**L4**: "How do lifestyle factors interact with genetic predisposition in cardiovascular disease?"
- Understand complex question → Research across patient data → Synthesize patterns

---

## 7. Why Existing RAG Methods Fail

### The Resilience Problem

Current RAG methods are **specialists, not generalists**:

**Standard RAG**: Tuned for factoid retrieval
- ✅ Works when answer is in 1-2 passages
- ❌ Fails when need to synthesize across documents

**Global RAG**: Tuned for comprehensive synthesis
- ✅ Works when need holistic understanding
- ❌ Fails on simple lookups (overcomplicates + adds noise)

**Long LLMs**: Can process everything
- ✅ Strong reasoning over long context
- ❌ Too much noise for factoids
- ❌ Impractical latency (52.1 queries/sec → 1.7 queries/sec)

### The Core Issues

1. **No Dynamic Task Understanding**:
   - Methods don't adapt strategy based on question type
   - A one-size-fits-all approach doesn't work

2. **Inefficient Global Awareness**:
   - GraphRAG requires tens of minutes to build graph
   - Global methods needed for L3-L4 but too slow

3. **Lack of Query Interpretation**:
   - Most methods take query at face value
   - No mechanism to infer implicit intent (L2, L4)

---

## 8. Technical Deep Dive

### Information-Theoretic View

**RAG as Markov Chain**: `X → Z → Y`

Where:
- X = Full knowledge base
- Z = Retrieved documents
- Y = Final answer

**Mutual Information Properties**:
- `I(X,Z)` = Referencing complexity (how much to retrieve)
- `I(Z,Y)` = Reasoning complexity (how hard to generate answer)
- **Ideal**: `I(X,Z) = I(Y,Z)` (Z contains exactly what's needed)

**The Four Levels in Info-Theoretic Terms**:

| Level | I(X,Z) | I(Z,Y) | Explanation |
|-------|--------|--------|-------------|
| L1 | Low | High | Retrieve little, minimal reasoning |
| L2 | Medium | High | Retrieve more (resolve ref), minimal reasoning |
| L3 | High | Medium | Retrieve broadly, moderate reasoning |
| L4 | Very High | Low | Retrieve globally, complex reasoning |

### Evaluation Metrics

**For Factoid Queries (L1-L2)**:
- Rouge-L: Longest common subsequence
- Lexical F1: Token overlap

**For Rationale Queries (L3-L4)**:
- S-F1 (Sentence-level Semantic F1): New metric!

```
S-F1 = (1/2) × [% gold sentences supported by prediction]
       + (1/2) × [% prediction sentences supported by gold]
```

Uses LLM to judge semantic equivalence (better than lexical overlap for explanations)

### Latency Analysis

GraphRAG bottleneck: Graph construction
- Uses GPT-4o to build knowledge graph
- Can take **30+ minutes** (hence "+∞" in paper)
- Once built: Efficient (3.5 queries/sec)

Trade-off: **Construction time vs. query performance**
- One-time cost but prohibitive for real-time systems

---

## 9. Limitations and Future Work

### Current Limitations

1. **Dataset Bias**: 229 texts across 8 domains may not cover all specialized knowledge
2. **Annotation Errors**: LLM + human annotations may contain mistakes
3. **Incomplete Method Coverage**: Didn't test all RAG methods or commercial solutions
4. **Static Benchmark**: Can't test closed-source systems that change over time

### Future Directions

1. **Adaptive RAG Systems**:
   - Route queries to different methods based on detected level
   - Level 1-2 → Enhanced RAG
   - Level 3-4 → Global RAG

2. **Efficient Global Construction**:
   - Faster graph building for GraphRAG
   - Streaming memory formation for MemoRAG
   - Amortize construction cost over multiple queries

3. **Dynamic Query Understanding**:
   - Automatically detect: explicit vs. implicit intent
   - Automatically detect: factoid vs. rationale
   - Adjust retrieval and generation strategy accordingly

4. **Agentic Information-Seeking**:
   - Systems that autonomously plan multi-step information gathering
   - Combine retrieval, reasoning, and synthesis
   - Like OpenAI's "Deep Research" agent

---

## 10. Key Takeaways (The Essence)

### If you remember nothing else:

1. **Core Problem**: Current RAG benchmarks test narrow slices; we need comprehensive evaluation

2. **HawkBench Solution**: 4-level stratification covering explicit/implicit × factoid/rationale queries

3. **Main Finding**: **NO RAG method is resilient across all task types**
   - Enhanced RAG: Great at L1-L2, poor at L3-L4
   - Global RAG: Great at L3-L4, poor at L1-L2
   - Long LLMs: Decent at L3-L4, terrible at L1-L2, impractical latency

4. **Why It Matters**: Real users ask diverse questions; systems need to handle ALL levels

5. **Path Forward**: Dynamic, adaptive RAG that routes queries to appropriate methods

### The One-Sentence Summary:

**HawkBench reveals that current RAG methods lack resilience across diverse information-seeking tasks (factoid vs. rationale, explicit vs. implicit), demonstrating the need for adaptive systems that dynamically adjust retrieval and reasoning strategies based on query type.**

---

## 11. Testing Your Understanding

### Can you answer these?

1. What are the two dimensions used to stratify tasks in HawkBench?
   - *(Referencing: explicit vs. implicit intent; Reasoning: factoid vs. rationale)*

2. Why does Global RAG hurt performance on Level 1 tasks?
   - *(Over-referencing: broad context adds noise for simple factoid lookups)*

3. What's the difference between Level 2 and Level 4?
   - *(Both have implicit intent, but L2 needs factoid extraction while L4 needs global synthesis)*

4. Why is "knowledge leakage" a problem in existing benchmarks?
   - *(LLMs trained on Wikipedia, benchmarks use Wikipedia → memorization, not genuine retrieval)*

5. What makes HawkBench different from CRAG or MultiHop-RAG?
   - *(Systematic stratification across ALL task types using unified knowledge base)*

### Can you explain to someone else?

Try explaining HawkBench to a friend:
- Why do we need better RAG benchmarks?
- What are the 4 levels and why do they matter?
- What did the experiments reveal?

---

## 12. Connection to Broader Ideas

### Where else do we see stratified evaluation?

- **Education**: Bloom's Taxonomy (remember → understand → apply → analyze → evaluate → create)
- **Medicine**: Disease severity staging (Stage I → Stage IV)
- **Security**: Vulnerability scores (CVSS: Low → Medium → High → Critical)
- **Games**: Difficulty levels (Easy → Normal → Hard → Expert)

**Common principle**: Different levels require different strategies

### Related ML Concepts

- **Multi-task Learning**: Single model for diverse tasks (HawkBench tests this for RAG)
- **Domain Adaptation**: Transferring knowledge across domains (HawkBench tests cross-domain resilience)
- **Few-shot Learning**: Learning from limited examples (L2, L4 require inference like few-shot)
- **Active Learning**: Adaptively choosing what to learn (Future RAG should adaptively choose strategy)

### The Meta-Lesson

**Specialization vs. Generalization Trade-off**

- Specialist systems excel at narrow tasks
- Generalist systems handle diverse scenarios
- **Challenge**: Build generalists without sacrificing specialist performance

HawkBench quantifies this trade-off for RAG systems.

---

## Final Reflection

HawkBench makes three key contributions:

1. **Conceptual**: Stratifying information-seeking tasks along referencing and reasoning dimensions
2. **Empirical**: Demonstrating that current RAG methods lack resilience (specialists, not generalists)
3. **Practical**: Providing a unified benchmark for fair comparison across diverse task types

**The bigger picture**: As AI systems move toward general-purpose agents (like ChatGPT with web search, or autonomous research agents), we need benchmarks that test **resilience** across diverse real-world scenarios, not just peak performance on narrow tasks.

HawkBench is a step toward measuring and improving that resilience.

**The path forward**: Next-generation RAG systems will need:
- **Dynamic task understanding**: Detect query type
- **Adaptive retrieval**: Adjust strategy (local vs. global)
- **Flexible reasoning**: Scale from simple extraction to complex synthesis
- **Efficient implementation**: Balance accuracy and latency

Only then will RAG systems truly be ready for general-purpose information-seeking.

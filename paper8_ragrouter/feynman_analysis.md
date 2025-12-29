# Feynman Technique Analysis: RAGRouter

## Paper: "RAGRouter: Learning to Route Queries to Multiple Retrieval-Augmented Language Models"

---

## 1. The Big Idea (Explain it Simply)

**What is this paper about?**

Imagine you have multiple AI assistants, each with different strengths. When you ask a question with some reference documents, some assistants are great at using those documents, while others get confused by them. How do you pick the best assistant for each question?

RAGRouter is like a smart dispatcher that:
- **Sees how documents change each assistant's ability** to answer questions
- **Learns which assistant is best** at using specific types of documents
- **Routes each question to the most capable assistant** for that particular query-document combination

**The key insight**: When you give AI models external documents (RAG = Retrieval-Augmented Generation), their performance changes in different ways. Some models improve dramatically, others get worse. Existing routing systems ignore this and just route based on the question alone—**they don't look at the documents at all**!

**The result**: RAGRouter outperforms the best single model and beats existing routing methods by 1.67%-9.33%.

---

## 2. The Problem Being Solved

### Why does this matter?

We have many LLMs (GPT-4, Llama, Qwen, etc.) with different strengths. In RAG systems:
1. You retrieve relevant documents for a query
2. You feed query + documents to an LLM
3. The LLM generates an answer

**The challenge**: Different LLMs utilize retrieved documents very differently!

### The Static Knowledge Assumption (The Core Problem)

**Existing routing methods assume**:
- Each LLM has fixed knowledge
- Route based on: "Does this LLM know the answer to this query?"
- **Completely ignore the retrieved documents!**

**Why this fails in RAG**:

As shown in Figure 1 of the paper, for the query **"Who is the father of Moses?"**:

**Without RAG**:
- Llama: "Aaron" ✓ (Correct!)
- Qwen: Unable to answer ✗

**With RAG** (same document given to both):
- Llama: "Jacob" ✗ (Gets confused by document, now WRONG!)
- Qwen: "Amram" ✓ (Document helps, now CORRECT!)

**The document completely reversed which model performs better!**

Existing routers would pick Llama (better without RAG) → **routing fails** ✗

RAGRouter picks Qwen (better with this document) → **routing succeeds** ✓

### Two Critical Missing Pieces

1. **Missing Doc Interaction**: Existing methods focus on query-model compatibility, ignoring document features
2. **Ignoring RAG Capability**: Prior work captures static knowledge, neglecting LLMs' ability to leverage documents

---

## 3. How RAGRouter Works (The Solution)

### Core Innovation: Modeling Knowledge Shifts

**Conceptual Framework**:

In non-RAG settings:
- Each LLM has a knowledge representation: **v_k**
- Query representation: **v_q**
- Routing metric: **sim(v_q, v_k)** — "Does the model know the answer?"

In RAG settings:
- LLM knowledge shifts due to documents!
- New knowledge representation: **v'_k = v_k + v_f**
  - v_k = original parametric knowledge
  - v_f = **fused knowledge from documents**
- Routing metric: **sim(v_q, v'_k)** — "Can the model answer WITH these documents?"

### Architecture Components

RAGRouter has 5 key embedding modules:

#### 1. **Query Encoder** (ϕ_Q)
- Encodes query q → v_q
- Represents: "What information is needed?"

#### 2. **LLM Knowledge Embedding Layer** (ϕ_K)
- Maps each LLM → v_k
- Represents: "What does this LLM know inherently?"

#### 3. **Document Encoder** (ϕ_D)
- Encodes document d → v_d
- Represents: "What knowledge does the document provide?"

#### 4. **RAG Capability Embedding Layer** (ϕ_R) — **KEY INNOVATION**
- Maps each LLM → v_r
- Represents: "How good is this LLM at using retrieved documents?"
- **Learned parameter capturing extraction and noise robustness**

#### 5. **Cross Encoder** (ϕ_C)
- Processes (query, document) pair → v_c
- Represents: "How does the document interact with this query?"

### Fusion and Routing

**Step 1: Compute fused knowledge**
```
v_f = Attention(v_r, v_d, v_c)
```
Uses multi-head attention to integrate:
- RAG capability (v_r)
- Document content (v_d)
- Query-document interaction (v_c)

**Step 2: Update knowledge representation**
```
v'_k = v_k + v_f
```

**Step 3: Route based on similarity**
```
R(q, d) = argmax_i { sim(v_q, v'_ki) }
```
Pick the LLM whose updated knowledge best matches the query!

---

## 4. Training: Contrastive Learning with Knowledge Shifts

### The Challenge

How do you train a router when retrieved documents cause dramatic performance reversals?

**Answer**: Contrastive learning that explicitly models these shifts!

### Two Key Mechanisms

#### **Cross-Setting Contrast (CSC)**

Models representation differences **between non-RAG and RAG settings**.

Example:
- Query: "Who plays Mary Jane in Spider-Man 2?"
- Llama w/o RAG: Correct ✓ → **Positive sample**
- Llama w/ RAG: Incorrect ✗ → **Negative sample**

**What this learns**: "This document hurts Llama's performance on this query"

#### **Intra-Setting Contrast (ISC)**

Models representation differences **within the same setting**.

Example with RAG:
- Llama w/ RAG: Correct ✓ → **Positive sample**
- Qwen w/ RAG: Incorrect ✗ → **Negative sample**

**What this learns**: "Llama is better than Qwen at using this document"

### Combined Contrastive Loss

For a query q:
```
Positive samples V+ = {
  vk_i | LLM i correct w/o RAG,
  v'k_j | LLM j correct w/ RAG
}

Negative samples V- = {
  vk_i | LLM i incorrect w/o RAG,
  v'k_j | LLM j incorrect w/ RAG
}
```

Contrastive loss pulls query closer to positive samples, pushes away from negatives.

**Result**: Router learns to:
1. Distinguish which LLMs benefit from documents (CSC)
2. Compare LLM capabilities within each setting (ISC)

---

## 5. Key Experimental Findings

### Setup

**Tasks**: 5 knowledge-intensive benchmarks
- PopQA, MedMCQA, Natural Questions, WebQuestions, TriviaQA

**LLMs**: 15 open-source models (0.5B to 72B parameters)
- Plus closed-source: GPT-4o, Qwen2.5-Max, DeepSeek-R1

**Retrieval Settings**:
- Local: Wikipedia with BGE retriever
- Online: DuckDuckGo web search
- Noisy: Artificially injected noise (relevant, irrelevant, counterfactual)

### Main Results

| Method | Avg Accuracy | vs Best Single LLM | vs Non-RAG Routers |
|--------|-------------|-------------------|-------------------|
| **Best Single LLM** (Llama-3.3-70B) | 60.85% | baseline | - |
| **Oracle Single Best** (per dataset) | 61.22% | +0.37% | - |
| GraphRouter (non-RAG-aware) | 61.17% | +0.32% | - |
| MF (non-RAG-aware) | 60.25% | -0.60% | - |
| KNN Router (non-RAG-aware) | 60.44% | -0.41% | - |
| RouterDC (non-RAG-aware) | 56.71% | -4.14% | - |
| **RAGRouter** | **64.46%** | **+3.61%** | **+3.29% vs best** |

**Key insights**:

1. **RAGRouter beats the best single LLM by 3.61%**
   - Demonstrates effective multi-model integration in RAG

2. **RAGRouter beats Oracle Single Best by 3.24%**
   - Oracle picks best single model per dataset
   - RAGRouter leverages complementary strengths query-by-query

3. **Massive gap vs non-RAG-aware methods**
   - +3.29% vs GraphRouter (best non-RAG baseline)
   - +7.75% vs RouterDC
   - **Validates the importance of modeling document impact**

### Performance with Closed-Source LLMs

Testing on NQ and WebQ with GPT-4o, Qwen2.5-Max, DeepSeek-R1:

| Method | NQ | WQ | Avg |
|--------|----|----|-----|
| **GPT-4o** (strongest individual) | 58.33 | 57.08 | 57.71 |
| Qwen2.5-Max | 51.25 | 52.08 | 51.67 |
| DeepSeek-R1 | 56.67 | 53.75 | 55.21 |
| KNN Router | 58.75 | 51.67 | 55.21 |
| MF | 57.50 | 55.42 | 56.46 |
| **RAGRouter** | **59.58** | **59.17** | **59.38** |

**RAGRouter beats GPT-4o by +1.67%** while only invoking it 44.79% of the time!

**Efficiency gain**: Better performance + 55.21% cost savings

---

## 6. Analogies to Understand RAGRouter

### Analogy 1: The Medical Specialist Dispatcher

You're a hospital dispatcher with multiple doctors, each with different specialties. When a patient arrives with their medical records:

**Traditional Dispatcher** (non-RAG routing):
- Looks at patient symptoms only
- Assigns based on: "Which doctor typically handles these symptoms?"
- **Ignores the medical records completely!**

**RAGRouter Dispatcher**:
- Looks at both symptoms AND medical records
- Knows: "Dr. Smith is great at reading complex imaging" (RAG capability)
- Knows: "Dr. Jones gets confused by rare conditions in records"
- Assigns based on: "Which doctor can best use THESE records for THIS patient?"

**Example**:
- Symptoms: Chest pain
- Records: Complex cardiac imaging
- Traditional: Assigns Dr. Jones (better at chest pain generally)
- But Dr. Jones struggles with imaging interpretation → misdiagnosis
- RAGRouter: Assigns Dr. Smith (great at using imaging) → correct diagnosis

### Analogy 2: The Restaurant Critic Team

You have 3 food critics reviewing restaurants, each with reference materials:

**Critic A**: Great food knowledge, but gets distracted by irrelevant info in reviews
**Critic B**: Limited knowledge, but excellent at extracting key facts from reviews
**Critic C**: Moderate knowledge, handles noisy reviews well

**Task**: Review a new Italian restaurant using Yelp reviews

**Non-RAG-aware assignment**:
- Picks Critic A (most food knowledge)
- But Yelp reviews are noisy
- Critic A gets distracted, poor review quality

**RAGRouter assignment**:
- Sees: Yelp reviews are noisy
- Knows: Critic C handles noise well
- Picks Critic C → high-quality review

**The key**: It's not about who knows the most, it's about **who can best use the provided information**.

### Analogy 3: The Lawyer Selection Problem

You're assigning cases to lawyers, each case comes with evidence:

**Lawyer 1**: Brilliant legal mind, works best from memory
**Lawyer 2**: Good lawyer, excellent at analyzing complex documents
**Lawyer 3**: Expert in precedent, easily overwhelmed by evidence volume

**Case**: Murder trial with 500 pages of forensic reports

**Static routing** (non-RAG):
- "Lawyer 1 has won the most cases" → Assign Lawyer 1
- But Lawyer 1 struggles with document-heavy cases
- **Loses the case**

**RAGRouter**:
- Sees: Massive document volume, needs analysis
- Knows: Lawyer 2 has high "document utilization capability"
- Assigns Lawyer 2 → **Wins the case**

---

## 7. Why Existing Routing Methods Fail

### The Static Knowledge Trap

**What they assume**:
```
Performance = f(Query, LLM_Knowledge)
```

**Reality in RAG**:
```
Performance = f(Query, LLM_Knowledge, Documents, RAG_Capability)
```

**Missing factors**: Documents and RAG Capability!

### Empirical Evidence of Failure

The paper shows **knowledge reversals** are extremely common:

**Positive Gain Rate** (avg 30.86%):
- % of queries: Unanswerable → Answerable after RAG
- Example: Qwen gets 17.57% improvement on MedMCQA

**Negative Interference Rate** (avg 31.46%):
- % of queries: Answerable → Unanswerable after RAG
- Example: Some models' accuracy drops 50%+ on MedMCQA

**Conclusion**: ~31% of the time, documents reverse performance!

### Specific Failure Modes

1. **Cannot detect when RAG hurts**:
   - Llama is good without RAG
   - Document confuses Llama
   - Non-RAG router still picks Llama → **Fail**

2. **Cannot detect when RAG helps unexpected models**:
   - Small model (Qwen-0.5B) bad without RAG
   - Document helps small model dramatically
   - Non-RAG router never picks it → **Miss opportunity**

3. **Treats all documents equally**:
   - Clean document vs noisy document
   - Different LLMs have different noise robustness
   - Non-RAG router can't distinguish → **Suboptimal**

---

## 8. Technical Deep Dive

### Architecture Details

**Router size**: ~136M parameters
- Query/Document encoder: all-mpnet-base-v2 (109M)
- Cross encoder: ms-marco-MiniLM-L12-v2 (27M)
- Knowledge embeddings: 15 LLMs × 768 dim
- RAG capability embeddings: 15 LLMs × 768 dim

**Key design choice**: Freeze most encoder layers, only fine-tune last 2
- Prevents overfitting
- Maintains pre-trained semantic representations

**Inference speed**: 0.011 seconds per query
- 270 instances in 3 seconds (batch size 64)
- Peak GPU memory: 4147 MiB
- **Routing overhead is negligible!**

### Mathematical Formulation

**Problem definition**:
```
max_R E_q [ σ(M_R(q,d), q, d) ]
```
Where:
- R: routing policy
- σ: oracle scoring function (1 if correct, 0 if incorrect)
- Goal: Maximize expected routing performance

**Knowledge update equation**:
```
v'_k = v_k + v_f
where v_f = Attention(v_r, v_d, v_c)
```

**Routing decision**:
```
R(q,d) = argmax_i { cos_sim(v_q, v'_ki) }
```

### Loss Function Components

**1. Contrastive Loss**:
```
L_CT = Σ_{v+ ∈ V+} -log[ exp(sim(vq, v+)/τ) /
                          (exp(sim(vq, v+)/τ) + Σ_{v- ∈ V-} exp(sim(vq, v-)/τ)) ]
```

**2. Classification Loss**:
```
L_CLS = -Σ_M [y_M log(s_M) + (1-y_M) log(1-s_M)]
where s_M = Sigmoid(sim(vk, vq))
```

**3. Total Loss**:
```
L = L_CT + λ * L_CLS
```
- λ = 2.0 (found via hyperparameter search)
- τ = 0.2 (temperature for contrastive learning)

---

## 9. Latency-Aware Extension

### The Performance-Efficiency Trade-off

**Problem**: Sometimes you want faster responses, even if slightly less accurate.

**Solution**: Score-threshold-based routing

**How it works**:

1. Pre-sort LLMs by efficiency: [M1, M2, ..., MN]
   - M1 = fastest (e.g., 0.5B model)
   - MN = slowest (e.g., 70B model)

2. RAGRouter predicts best LLM: Mi (highest score)

3. **Instead of routing to Mi directly**:
   - Traverse list from M1 to Mi
   - Pick first Mj where: score(Mi) - score(Mj) ≤ θ
   - θ = user-defined tolerance threshold

**Example**:
- RAGRouter picks Llama-70B (score = 0.95)
- Qwen-7B has score = 0.92
- If θ = 0.05: Pick Qwen-7B instead
- **Result**: 10x faster, only 3% accuracy drop

### Experimental Results

**Metrics**:
- **Area**: Proportion under accuracy-latency curve (higher = better trade-off)
- **Peak Acc**: Highest accuracy within 1 second
- **Latency Gap**: How much faster to match best single LLM

**MedMCQA (Online) Results**:

| Method | Area ↑ | Peak Acc ↑ | Latency Gap ↑ |
|--------|--------|-----------|---------------|
| RouterDC | 57.77 | 65.56 | - |
| MF | 54.85 | 65.56 | 0.45s |
| GraphRouter | 57.82 | 64.67 | 0.32s |
| KNN Router | 60.18 | 66.10 | 0.33s |
| **RAGRouter** | **63.12** | **67.78** | **0.51s** |

**RAGRouter dominates**:
- Highest area (best overall trade-off)
- Highest peak accuracy
- Largest latency gap (most efficient)

---

## 10. Ablation Studies

### Component Importance

| Configuration | Avg Acc | Δ |
|---------------|---------|---|
| **Full RAGRouter** | **64.46%** | **0.00** |
| w/o Cross Encoder | 63.48% | -0.98% |
| w/o RAG Capability Embedding | 63.70% | -0.76% |

**Insights**:
1. **Cross Encoder (-0.98%)**: Query-document interaction matters
2. **RAG Capability (-0.76%)**: Explicit modeling of document utilization ability is crucial

### Contrastive Learning Mechanisms

| ISC | CSC | Avg Acc | Δ |
|-----|-----|---------|---|
| ✓ | ✓ | **64.46%** | **0.00** |
| ✓ | ✗ | 63.49% | -0.97% |
| ✗ | ✓ | 63.82% | -0.64% |
| ✗ | ✗ | 62.28% | -2.18% |

**Insights**:
1. **CSC is critical (-0.97%)**: Must model cross-setting knowledge shifts
2. **ISC is important (-0.64%)**: Must distinguish LLMs within same setting
3. **Both together are essential (-2.18% without both)**

### Hyperparameter Sensitivity

**Embedding dimension**:
- Best: 768
- Too small (128): Insufficient representation capacity
- Too large (1024): Overfitting

**Loss weight λ**:
- Best: 2.0
- Too small (0): Only contrastive, lacks discriminative power
- Too large (3.0): Classification dominates, loses contrastive benefits

---

## 11. Key Takeaways (The Essence)

### If you remember nothing else:

1. **Core Problem**: Existing LLM routers assume static knowledge, but retrieved documents **dynamically change** LLM capabilities

2. **Key Insight**: Different LLMs have different **RAG capabilities**—some excel at using documents, others get confused

3. **RAGRouter Solution**: Model knowledge shifts explicitly via:
   - RAG capability embeddings (learnable per-LLM)
   - Document-aware representations
   - Contrastive learning across settings

4. **Main Results**:
   - +3.61% vs best single LLM
   - +3.29% vs best non-RAG router
   - Works with both open and closed-source models
   - Superior performance-efficiency trade-offs

5. **Why It Works**: First routing method to explicitly model the **interaction between LLMs and retrieved documents**

### The One-Sentence Summary:

**RAGRouter learns to route queries in RAG systems by explicitly modeling how retrieved documents dynamically shift each LLM's knowledge representation through contrastive learning with RAG capability embeddings, achieving superior performance by matching queries to the LLM best capable of utilizing the specific retrieved documents.**

---

## 12. Testing Your Understanding

### Can you answer these?

1. What is the "Static Knowledge Assumption" and why does it fail in RAG?
   - *(Assumes LLM capabilities are fixed; ignores that documents change performance)*

2. What do "RAG capability embeddings" represent?
   - *(Learnable vectors capturing each LLM's ability to extract and use retrieved information)*

3. What is Cross-Setting Contrast (CSC) vs Intra-Setting Contrast (ISC)?
   - *(CSC: Compares same LLM with/without RAG; ISC: Compares different LLMs in same setting)*

4. Why can't you just pick the strongest LLM for all queries in RAG?
   - *(Strong LLMs may get confused by documents; weaker LLMs may improve more with documents)*

5. How does RAGRouter achieve better performance AND lower latency?
   - *(Routes to smaller models when they're capable enough; uses large models only when necessary)*

### Can you explain to someone else?

Try explaining RAGRouter:
- Why do we need special routing for RAG?
- What makes RAGRouter different from regular LLM routers?
- How does contrastive learning help?

---

## 13. Connection to Broader Ideas

### Where else do we see adaptive routing?

- **Network routing**: Route packets based on current network conditions, not static topology
- **Load balancing**: Assign tasks based on current server load, not fixed capacity
- **Mixture of Experts**: Route tokens to experts based on input, not static assignment
- **Ensemble learning**: Weight models based on input characteristics, not fixed weights

**Common principle**: **Adaptive routing based on dynamic state, not static assumptions**

### Related ML Concepts

**1. Mixture of Experts (MoE)**:
- RAGRouter is like MoE for LLMs
- But: Experts change based on retrieved documents!

**2. Meta-Learning**:
- RAGRouter learns "which LLM learns best from this document"
- Meta-level: Learning about learning

**3. Contextual Bandits**:
- Context = query + document
- Action = LLM selection
- Reward = answer quality

**4. Transfer Learning**:
- RAGRouter generalizes across domains (Appendix F)
- Learns transferable "RAG capability" representations

### The Meta-Lesson

**Context-Dependent Competence**

- An expert in context A may be novice in context B
- **Context in RAG = retrieved documents**
- Must evaluate: "Who's best given THIS context?"

RAGRouter quantifies this for LLMs.

---

## 14. Limitations and Future Work

### Current Limitations

1. **Training data requirements**: Needs responses from all LLMs on all queries
   - Expensive for large LLM pools
   - Future: Active learning to reduce annotation

2. **Discrete routing**: Routes to single LLM
   - Future: Soft routing / ensemble weights

3. **Fixed candidate set**: Requires retraining when adding new LLMs
   - Future: Meta-learning for zero-shot LLM integration

4. **Query-level routing**: One LLM per entire response
   - Future: Token-level routing (like MoE)

### Promising Extensions

1. **Online learning**: Update router based on user feedback
   - Adapt to new LLMs without full retraining

2. **Multi-stage routing**:
   - First stage: Pick document retrieval strategy
   - Second stage: Pick LLM based on retrieved docs

3. **Cost-aware routing**:
   - Balance accuracy, latency, AND cost
   - Important for API-based LLMs

4. **Uncertainty-aware routing**:
   - Output confidence scores
   - Route to multiple LLMs when uncertain

5. **Task-specific routing**:
   - Different routers for QA, summarization, reasoning
   - Or: Single universal router

---

## 15. Experimental Highlights

### The Document Reversal Phenomenon

**Quantitative evidence** that documents change rankings:

**Positive Gain Rate** (unanswerable → answerable):
- Small models benefit most: Qwen-0.5B gains 17.57% on MedMCQA
- Large models benefit least: Llama-70B gains only 0.88%
- **Average: 30.86% of queries improve with RAG**

**Negative Interference Rate** (answerable → unanswerable):
- Some queries: 50-70% of LLMs get WORSE with documents
- Varies by task: High on MedMCQA, lower on TriviaQA
- **Average: 31.46% of queries degrade with RAG**

**Implication**: ~31% of queries experience performance reversal!

### Cross-Domain Generalization

**Test**: Train on one domain, test on different domain

**Setting 1**: Train on MedMCQA → Test on HotpotQA
- MF: 20.20%
- KNN Router: 18.60%
- **RAGRouter: 21.20%** (+1.00%)

**Setting 2**: Train on NQ → Test on MedMCQA
- MF: 58.89%
- KNN Router: 63.33%
- **RAGRouter: 68.89%** (+5.56%)

**Conclusion**: RAG capabilities transfer across domains!

### Robustness to Noisy Retrieval

**Test**: 4 types of noise in TriviaQA

| Noise Type | GraphRouter | MF | RAGRouter |
|------------|-------------|-----|-----------|
| Golden Context | 95.00 | 95.00 | **98.33** |
| Relevant Noise | 83.33 | 76.67 | **86.67** |
| Irrelevant Noise | **90.00** | 80.00 | **90.00** |
| Counterfactual | 83.33 | 80.00 | **88.33** |
| **Average** | 87.92 | 82.92 | **90.83** |

**RAGRouter excels with noise**: +2.91% vs best baseline

**Why**: Explicitly models LLMs' noise robustness via RAG capability embeddings

---

## Final Reflection

RAGRouter makes three key contributions:

1. **Problem formulation**: First to explicitly define routing in RAG settings
   - Incorporates documents into routing decision
   - Formal objective: max E[σ(M_R(q,d), q, d)]

2. **Method innovation**: RAG-aware routing architecture
   - RAG capability embeddings
   - Document-aware representations
   - Cross-setting contrastive learning

3. **Empirical validation**: Comprehensive experiments
   - 5 tasks × multiple retrieval settings
   - 15 open-source + 3 closed-source LLMs
   - Strong performance-efficiency trade-offs

**The bigger picture**: As we move toward multi-LLM ecosystems, **intelligent routing becomes critical**. RAGRouter shows that:
- Static routing based on benchmarks is insufficient
- Must model **dynamic interactions** between models and context
- Context-aware routing enables:
  - Better performance (leverage complementary strengths)
  - Lower costs (use cheaper models when sufficient)
  - Improved efficiency (faster models when possible)

**Future direction**: RAGRouter opens the path to **adaptive, context-aware LLM orchestration** that goes beyond simple capability matching to understand how external information reshapes model competencies in real-time.

**The meta-insight**: **Capability is not fixed—it's contextual.** What matters isn't just "what does this model know?" but "how well can this model USE what it's given?"

# Feynman Technique Analysis: Scent of Knowledge - Optimizing Search-Enhanced Reasoning with Information Foraging (InForage)

## 1. The Core Concept (Explain Simply)

**What is this paper about?**

Imagine you're writing a research paper and need to find specific information. You don't just Google once and call it done. Instead, you:
- Search for one piece of information
- Read what you find and think about what you still need
- Search again based on what you learned
- Repeat until you have everything

This paper teaches AI to do exactly that. The key insight: humans follow "information scent" (like a detective following clues) to find what they need. **InForage** trains AI models to behave the same way by:
- Rewarding them when they find useful information (not just when they get the final answer right)
- Penalizing them for taking too long
- Teaching them to adaptively search and reason together

The revolutionary idea: **retrieval should happen DURING reasoning, not BEFORE it**, and the model should learn what makes good search behavior.

## 2. The Problem Being Solved

**Why is this needed?**

Traditional retrieval-augmented generation (RAG) works like this:
1. User asks a question
2. System retrieves documents once
3. System generates answer from those documents
4. Done

This is called "static, pre-inference retrieval" and it has major problems:

**Problem 1: Complex Questions Need Multiple Steps**
- Question: "I'm attending NeurIPS. Do I need a visa?"
- This requires knowing:
  - Where NeurIPS is being held (requires search #1)
  - What country you're from (user information)
  - Visa requirements for that country (requires search #2)
- A single retrieval can't get all this information

**Problem 2: Information is Scattered**
- Each search retrieves only a partial "information patch"
- You need multiple patches to answer complex questions
- Traditional RAG can't iteratively build up knowledge

**Problem 3: No Learning Signal for Retrieval Quality**
- Existing methods only reward correct final answers
- They don't reward good intermediate searches
- The model doesn't learn what makes a good search query

**Real-world impact:** Questions requiring multi-hop reasoning, ambiguous queries, or evolving information needs are poorly handled by static RAG.

## 3. The Solution: InForage Framework

**How does it work?**

InForage is inspired by **Information Foraging Theory** from cognitive science, which explains how humans search for information:
- **Information Scent**: Cues that suggest where valuable information might be
- **Information Patches**: Partial pieces of knowledge obtained from each search
- **Foraging Strategy**: Balancing the value of information against the cost of obtaining it

### The InForage Process:

**Step 1: Think**
- Model generates reasoning about what it needs to know
- Example: `<think>First, I need to find where NeurIPS 2025 will be held</think>`

**Step 2: Search**
- Model generates a sub-query based on its reasoning
- Example: `<search>Where is NeurIPS 2025 being held?</search>`

**Step 3: Record (Retrieve)**
- External search engine retrieves relevant documents
- Information is presented in `<info>` blocks
- Example: `<info>NeurIPS 2025 will be held in San Diego, California</info>`

**Step 4: Repeat**
- Model thinks about what else it needs
- Issues another search if necessary
- Continues until it has enough information

**Step 5: Answer**
- Model provides final answer
- Example: `<answer>Yes, check US visa requirements for your nationality</answer>`

The complete trajectory looks like:
```
<think>...</think> <search>...</search> <info>...</info>
<think>...</think> <search>...</search> <info>...</info>
...
<answer>...</answer>
```

## 4. The Training Method: Multi-Faceted Rewards

**How does the model learn?**

InForage uses **Reinforcement Learning (PPO)** with three types of rewards:

### Reward 1: Outcome Reward
**What**: Did the final answer match the ground truth?
**Formula**: `R_outcome = S(Y_answer)` (e.g., Exact Match or F1 score)
**Purpose**: Ensures the model eventually gets the right answer

### Reward 2: Information Gain Reward (The Innovation!)
**What**: Did the model retrieve relevant information during reasoning?
**Formula**: `R_gain = max coverage of retrieved documents vs. expected documents`
**Purpose**: Rewards good intermediate searches even if final answer is wrong
**Key insight**: A trajectory that finds 3 out of 4 needed pieces of information is valuable, even if the final answer is incorrect

### Reward 3: Efficiency Penalty
**What**: Did the model take too many steps?
**Formula**: `R_efficiency = ²^(T-2)` where T = number of steps, ² < 1
**Purpose**: Encourages concise reasoning
**Note**: Minimum 2 steps (one search, one answer), so penalty starts after that

### Final Combined Reward:
```
R = R_efficiency × (R_outcome + ± × R_gain)
```

Where ± balances outcome vs. information gain (typically ± = 0.2)

This is **fundamentally different** from prior work:
- Most RL methods only reward final answer correctness
- InForage explicitly rewards the process of information gathering
- This provides denser training signals and teaches better search behavior

## 5. Key Results

**How well does it work?**

### Overall Performance (Average across 8 benchmarks):
- **InForage**: 41.0% Exact Match
- **Search-R1-GRPO**: 35.6% (previous best)
- **+5.4 percentage points improvement**

### Specific Benchmarks:

**Natural Questions (NQ):**
- InForage: 42.1% vs. Search-R1: 40.9%

**TriviaQA:**
- InForage: 59.7% vs. Search-R1: 55.2%

**HotpotQA (multi-hop):**
- InForage: 40.9% vs. Search-R1: 34.5%
- Shows particular strength on complex multi-hop questions

**MuSiQue (very complex multi-hop):**
- InForage: 17.2% vs. Search-R1: 15.4%

**Self-Constructed Real-Time Web QA:**
- InForage: 44.1% vs. Search-R1: 29.2%
- **+14.9 points** on real-world complex tasks

### Why the Improvement?
1. Information Gain Reward teaches better intermediate searches
2. Efficiency Penalty prevents over-searching
3. Dynamic retrieval adapts to evolving information needs
4. Training on human-guided trajectories provides strong supervision

## 6. Technical Innovation

### Theoretical Foundation: Information Foraging Theory

**Optimization Objective:**
```
maximize: Answer_Correctness + ± × Coverage(Retrieved, Expected) × ²^Steps
```

This formalizes the intuition:
- Get the right answer
- Retrieve all necessary information patches
- Do it efficiently

### Three-Stage Training:

**Stage 1: Data Collection**
- Human annotators browse the web starting from seed claims
- Iteratively search and extract bridge claims
- Each example requires e3 information hops
- Results in 20,000 training examples with full trajectories

**Stage 2: Supervised Fine-Tuning**
- Use human trajectories to teach basic search-reasoning format
- Model learns the `<think><search><info><answer>` structure
- Provides strong initialization for RL

**Stage 3: Reinforcement Learning**
- PPO optimization with structured rewards
- 300 training steps with lr=1e-6
- Gradient updates only on model-generated tokens (not retrieved content)

### Novel Dataset Construction

**Key innovations:**
1. **Open-ended browsing**: Annotators start with seed claims and explore
2. **Real-time web content**: Only pages from Jan-Mar 2025 (prevents memorization)
3. **Multi-hop requirement**: Each question needs e3 connected pieces of information
4. **Golden URLs**: Records exact sources, enabling Information Gain Reward
5. **Diverse domains**: Science, tech, health, culture, general knowledge

## 7. Gaps and Questions

**What's still unclear or could be better?**

1. **Limited Model Scale:**
   - Only tested on 3B and 7B models
   - Would larger models (70B+) benefit even more?
   - How does it compare to GPT-4 or Claude with search?

2. **Short-Form Answers Only:**
   - Dataset focuses on questions with short answers
   - Needed for rule-based reward evaluation
   - What about long-form synthesis, reports, or summaries?

3. **Fixed Action Space:**
   - Always follows `<think><search><info><answer>` pattern
   - Can't decide "I don't need to search"
   - Can't adaptively choose between different tools

4. **Reward Design Sensitivity:**
   - ± and ² hyperparameters need tuning
   - Efficiency penalty doesn't help on very complex tasks
   - No clear guidance on setting these values

5. **Cold Start Problem:**
   - Requires supervised fine-tuning first
   - Can't start from pure RL
   - How much SFT data is actually needed?

6. **Search Engine Dependency:**
   - Quality depends on underlying search system
   - No learned retrieval component
   - What if search results are poor?

7. **Evaluation Metrics:**
   - Uses Exact Match as primary metric
   - Doesn't capture answer quality nuances
   - May miss partially correct answers

8. **Coverage Computation:**
   - How exactly is "expected document set D*" determined?
   - Depends on having golden URLs in dataset
   - Hard to apply to new domains without annotation

## 8. Practical Implications

**Why should we care?**

1. **Matches Human Behavior:**
   - Iterative search mirrors how humans research
   - More natural and interpretable
   - Builds trust through transparent reasoning paths

2. **Handles Complex Questions:**
   - Particularly strong on multi-hop reasoning
   - Adapts to ambiguous or evolving information needs
   - Can gather information from multiple sources

3. **Learning Signal Innovation:**
   - First to explicitly reward intermediate retrieval quality
   - Provides dense training signals
   - Models learn what makes good searches, not just good answers

4. **Cost-Effective:**
   - Uses small models (3B-7B parameters)
   - Achieves competitive performance with efficient search
   - Efficiency penalty encourages concise solutions

5. **Extensible Framework:**
   - Not limited to search tools
   - Could work with calculators, databases, APIs, code execution
   - Framework for general tool-augmented reasoning

6. **Dataset Methodology:**
   - Provides replicable process for building search-reasoning datasets
   - Scales through LLM-assisted annotation
   - Captures real human information-seeking behavior

## 9. Comparison with Related Work

**How is this different from other approaches?**

### vs. Traditional RAG:
- Traditional: Retrieve once before reasoning
- InForage: Retrieve iteratively during reasoning
- Advantage: Adapts to evolving information needs

### vs. Self-RAG:
- Self-RAG: Model decides when to retrieve using reflection tokens
- InForage: Learns through RL with explicit information gain rewards
- Advantage: Stronger learning signal, better search behavior

### vs. Search-R1:
- Search-R1: Uses PPO with only outcome rewards
- InForage: Adds information gain reward and efficiency penalty
- Results: InForage outperforms by 5.4 points on average

### vs. Search-o1:
- Search-o1: Prompting-based approach with agentic retrieval
- InForage: Learns through RL, modifies model weights
- Advantage: Improves base model capabilities, not just prompting

### vs. IRCoT (Interleaving Retrieval with CoT):
- IRCoT: Alternates retrieval and reasoning in fixed pattern
- InForage: Learns when and how to search through RL
- Advantage: Adaptive rather than rule-based

### vs. RQRAG (Query Refinement):
- RQRAG: Rewrites queries before retrieval
- InForage: Generates adaptive sub-queries during reasoning
- Advantage: Context-aware query generation

## 10. Real-World Application Example

**A concrete case from the paper:**

**Question:** "Which tennis player with more than ten major titles has excelled at a recent top Florida tournament and achieved a significant ranking milestone?"

### Traditional RAG Approach:
1. Retrieves top-k documents for the full query
2. Gets generic results about tennis players with many titles
3. Misses the connection between all constraints
4. **Result:** Incorrect answer (Sofia Kenin)

### InForage Process:

**Step 1:** Think ’ "First identify players with 10+ Grand Slam titles"
**Search 1:** "Which tennis players have more than ten Grand Slam titles?"
**Info 1:** "Novak Djokovic, Rafael Nadal, Roger Federer... have each won 10+ titles"

**Step 2:** Think ’ "Determine a top Florida tournament"
**Search 2:** "What is a major tennis tournament held in Florida?"
**Info 2:** "The Miami Open is a high-profile annual tournament in Florida"

**Step 3:** Think ’ "Check which shortlisted players recently won at Miami Open"
**Search 3:** "Who among Djokovic, Nadal... has recently recorded wins at Miami Open?"
**Info 3:** "Novak Djokovic has recently won matches at the Miami Open"

**Step 4:** Think ’ "Confirm notable ranking milestone"
**Search 4:** "Has Novak Djokovic reached any major career ranking milestones?"
**Info 4:** "Novak Djokovic has surpassed 1000 weeks ranked in the top 100"

**Final Answer:** "Novak Djokovic" 

### Why InForage Succeeds:
- Decomposes complex query into manageable sub-queries
- Each search narrows down the answer space
- Information accumulates across steps
- Final answer requires integrating all pieces

## 11. The "Aha!" Moments

**Key insights that make this work:**

1. **Information Scent as Reasoning:** The model's intermediate thoughts and sub-queries ARE the information scent - they guide the search process toward valuable information

2. **Partial Success Has Value:** A trajectory that retrieves 3 out of 4 needed documents is much better than one that retrieves 0, even if both get the final answer wrong

3. **Process Matters, Not Just Outcomes:** By rewarding good intermediate searches, the model learns effective search strategies rather than just memorizing answer patterns

4. **Cognitive Science Meets RL:** Information Foraging Theory provides principled motivation for the reward structure - humans balance information value against search costs

5. **Dense Supervision from Sparse Labels:** Even with only QA pairs, the golden URLs enable rich supervision over the entire reasoning trajectory

6. **Human Trajectories as Initialization:** SFT on human search behavior provides strong prior before RL exploration

## 12. Limitations to Remember

1. **Dataset Requirements:**
   - Requires golden URLs for information gain reward
   - Expensive human annotation phase (500 manual examples)
   - Limited to domains with web search

2. **Reward Engineering:**
   - Hyperparameters (±, ²) need task-specific tuning
   - Coverage computation requires knowing expected documents
   - May not generalize to all retrieval scenarios

3. **Model Scale:**
   - Only tested on small models (3B-7B)
   - Unclear if insights hold for 70B+ models
   - May hit different bottlenecks at scale

4. **Task Scope:**
   - Focused on short-answer QA
   - Not evaluated on generation, summarization, or synthesis
   - May need different reward structures for other tasks

5. **Computational Cost:**
   - RL training requires 300 steps with multiple rollouts
   - Each rollout involves multiple search API calls
   - More expensive than pure supervised training

6. **Search Dependency:**
   - Quality bounded by search engine quality
   - No learned retrieval component
   - Can't improve retrieval itself, only query formulation

## 13. Mathematical Foundations

**Core optimization objective:**

```
max E[S(Y_answer) + ± · C(* K_t, D*)] · ²^T
```

Where:
- S(Y_answer): Score of final answer (EM or F1)
- C(* K_t, D*): Coverage of retrieved docs vs. expected docs
- ²^T: Exponential decay penalty for trajectory length
- ±: Balance between outcome and information gain

**PPO training objective:**

```
L_PPO(¸) = E_t[min(r_t A_t, clip(r_t, 1-µ, 1+µ) A_t)]

where r_t = À_¸(Y_t | Y_{<t}, K_{<t}) / À_{¸_old}(Y_t | Y_{<t}, K_{<t})
```

- À_¸: Current policy
- À_{¸_old}: Old policy from previous iteration
- A_t: Advantage estimate (GAE)
- µ: Clipping parameter (prevents large updates)

**Information Gain Reward computation:**

```
R_gain = max_{t=1,...,T} C(*_{Ä=1}^t K_Ä, D*)
```

Takes the maximum coverage achieved at any point in the trajectory (not final coverage).

## 14. Key Experimental Insights

**What the experiments revealed:**

1. **Ablation Studies Show:**
   - Removing information gain reward: -3 to -5 points across benchmarks
   - Removing efficiency penalty: mixed results (helps on some tasks, hurts on others)
   - Using GRPO instead of PPO: slightly worse performance
   - Scaling to 7B model: consistent improvements

2. **Multi-Hop Tasks Benefit Most:**
   - HotpotQA: +6.4 points vs. Search-R1
   - 2WikiMultihopQA: +5.9 points
   - Simple QA sees smaller gains (+1-2 points)

3. **Real-Time Web QA:**
   - Largest improvement (+14.9 points)
   - Shows InForage excels on complex, realistic tasks
   - Suggests methodology transfers to real-world scenarios

4. **Training Data Importance:**
   - Using self-constructed dataset crucial for best performance
   - SFT initialization important (without it: -10+ points)
   - Quality > Quantity for trajectory data

5. **Efficiency Penalty Trade-offs:**
   - Helps on simple tasks (prevents over-searching)
   - May hurt on very complex tasks (premature stopping)
   - Task-dependent tuning needed

## Summary in One Sentence

InForage teaches AI models to search and reason like humans by explicitly rewarding them for gathering useful information patches during multi-step reasoning, using principles from Information Foraging Theory to balance answer correctness, information gain, and efficiency.

## Why This Paper Matters

**The broader impact:**

1. **Paradigm Shift in RAG:**
   - Moves from static to dynamic retrieval
   - Integrates search into reasoning loop
   - Opens path for truly adaptive information systems

2. **Learning Signal Innovation:**
   - First to reward intermediate retrieval quality explicitly
   - Provides template for training other tool-using agents
   - Shows process rewards matter beyond outcomes

3. **Cognitive Science Meets AI:**
   - Applies human information-seeking principles to AI
   - Information Foraging Theory provides principled framework
   - Bridges cognitive psychology and machine learning

4. **Practical Methodology:**
   - Complete pipeline from data collection to training
   - Replicable dataset construction process
   - Scales through LLM-assisted annotation

5. **Foundation for Tool-Using Agents:**
   - Framework extends beyond search to any tool
   - Could apply to code execution, calculators, databases
   - Paves way for general-purpose reasoning agents

6. **Addresses Real Limitations:**
   - Solves concrete problems with static RAG
   - Validated on challenging real-world tasks
   - Shows clear path to production systems

**Future directions this enables:**
- Multi-tool reasoning agents
- Adaptive long-form content generation
- Interactive research assistants
- Dynamic knowledge curation systems
- Personalized information foraging

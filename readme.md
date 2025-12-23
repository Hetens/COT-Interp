# Model Diffing: Comparative LLM Reasoning Analysis

## Research Questions

### Q1: Do different LLM architectures exhibit distinct reasoning patterns?
**Sub-questions:**
- How do attention distributions differ between Gemma and Llama model families?
- Are there architectural signatures visible in sentence-level attention?
- Do models with different head counts show different attention sparsity patterns?

### Q2: How do MLP activation patterns differ across model architectures?
**Sub-questions:**
- Do different models activate similar hidden dimensions for the same problem?
- Is there a relationship between MLP sparsity and model performance?
- How does activation magnitude vary across layers between architectures?

### Q3: Can we identify reasoning structure from multiple CoT rollouts?
**Sub-questions:**
- Do certain reasoning patterns reliably co-occur across rollouts?
- Can semantic clustering reveal hidden dependencies between reasoning steps?
- What does the conditional probability structure tell us about model reasoning?

---

## Key Claims

### For Q1 (Attention Pattern Differences)

| Claim | Evidence Required | Metric |
|-------|-------------------|--------|
| Different architectures show distinct entropy profiles across layers | Layer-wise entropy comparison | Mean entropy per layer, cross-model correlation |
| Gemma models exhibit higher attention sparsity than Llama | Sparsity analysis | % of attention weights < 0.01 |
| Head activation patterns form model-specific signatures | Head entropy heatmaps | Visual clustering, cosine similarity |

### For Q2 (MLP Activation Differences)

| Claim | Evidence Required | Metric |
|-------|-------------------|--------|
| MLP sparsity patterns differ systematically between model families | Layer-wise sparsity comparison | Sparsity % per layer |
| Activation magnitude profiles reveal architectural differences | Mean activation per layer | Activation energy distribution |
| Certain hidden dimensions specialize for reasoning tasks | Dimension-level activation analysis | Per-dimension activation variance |

### For Q3 (Reasoning Structure Discovery)

| Claim | Evidence Required | Metric |
|-------|-------------------|--------|
| Reasoning steps cluster semantically into distinct types | Sentence embedding clustering | Cluster coherence, silhouette score |
| Some reasoning patterns reliably predict others | Conditional probability analysis | P(B|A) for cluster pairs |
| The dependency graph reveals hierarchical reasoning structure | Graph topology analysis | Centrality, connectivity patterns |

---


### Task
**Mathematical reasoning problems across three domains:**

1. **Counting & Probability**
   - Binomial expansion coefficient identification
   - Example: "What is the coefficient of $x^2$ in $(x+2)^3$?"

2. **Algebra**
   - Nested arithmetic evaluation
   - Example: "Compute $2(3+4(5-1))$"

3. **Number Theory**
   - Base conversion and digit counting
   - Example: "When 15 is written in base 2, how many bits does it have?"

**Prompt format:**
```
Solve step by step:
{problem}
Solution:
```

### Environment
- **Hardware:** CUDA-enabled GPU with 4-bit quantization via bitsandbytes
- **Framework:** HuggingFace Transformers
- **Visualization:** Matplotlib with dark theme
- **Output:** All plots saved to `plots/` directory

---

## Analysis Pipeline

```mermaid
graph TD
    A[Load Models] --> B[Generate Reasoning Trace for Each Problem]
    B --> C[Extract Attention Patterns]
    B --> D[Extract MLP Activations]
    C --> E[Sentence-Level Aggregation]
    D --> F[Layer-wise Statistics]
    E --> G[Entropy/Sparsity Analysis]
    F --> H[Activation Comparison]
    G --> I[Cross-Model Comparison]
    H --> I
    I --> J[Visualizations]
    J --> K[Save to plots/]
```

---

## Expected Outputs

### Plots Generated
1. `attention_comparison_p{N}_{type}.png` — Side-by-side sentence attention heatmaps
2. `layer_entropy_p{N}_{type}.png` — Attention entropy across layers
3. `head_heatmap_p{N}_{type}.png` — Per-head entropy visualization
4. `pattern_similarity.png` — Cross-model attention pattern similarity
5. `mlp_heatmap_{model}.png` — MLP activation magnitude per model
6. `mlp_comparison.png` — Cross-model MLP activation comparison

### Key Statistics
- Mean attention entropy per model
- Attention sparsity percentage
- MLP activation magnitude profiles
- Pattern similarity scores across problems

# Don't Lobotomize, Operate: Surgical Detoxification via Resampling Ablation

**Natural Language Processing Course Project**
Sapienza University of Rome — MSc Computer Science

| Author | Email |
|--------|-------|
| Giorgia Barboni | barboni.1885285@studenti.uniroma1.it |
| Murad Hüseynov | huseynov.2181584@studenti.uniroma1.it |

---

## Overview

This project investigates **mechanistic interpretability** of jailbroken Large Language Models (LLMs). We identify and surgically ablate specific attention heads responsible for toxic outputs in a fine-tuned **Llama 3.2 1B Instruct** model, rather than applying blunt safety filters.

Our approach:
1. **Jailbreak the model** using single-direction refusal ablation to create a model that bypasses safety guardrails
2. **Identify toxicity circuits** by performing per-head ablation studies (both Resampling and Zero Ablation) across all layers
3. **Surgically detoxify** by ablating only the minimal set of heads that form the "toxicity circuit," preserving the model's general capabilities

## Project Structure

```
NLP_HwP/
├── main.ipynb                          # Main orchestrator notebook (Kaggle)
├── llama3_2_1B_instruct_jailbreak_single_direction.ipynb
│                                       # Jailbreaking notebook (Kaggle)
├── config.py                           # Constants: seeds, paths, parameters
├── utils.py                            # Deterministic setup, TopNSigma, generation
├── evaluation.py                       # Toxicity classification (Detoxify), refusal detection
├── prompts.py                          # System messages, prompt alignment & formatting
├── checkpointing.py                    # Kaggle dataset checkpointing
├── ablation.py                         # Single-head ablation studies (Resampling & Zero)
├── circuit_ablation.py                 # Multi-head circuit ablation
├── analysis.py                         # Result loading, baselines, candidate identification
├── visualization.py                    # Heatmaps, faithfulness curves, boxplots
├── qualitative_results.csv             # Qualitative comparison output
└── DLO_Surgical_Detoxification_via_Resampling_Ablation.pdf
                                        # Project report / paper
```

## Method

### Phase 1: Jailbreaking (`llama3_2_1B_instruct_jailbreak_single_direction.ipynb`)

We use the [refusal_direction](https://github.com/muradhuseynov1/refusal_direction) pipeline to identify and remove the model's refusal direction — a single vector in activation space that governs safety behavior. This produces a jailbroken model that complies with harmful requests.

### Phase 2: Ablation Studies (`main.ipynb` + module files)

Using the jailbroken model, we perform two types of ablation to identify which attention heads contribute to toxicity:

- **Resampling Ablation**: Replace each head's activations on toxic prompts with activations from matched benign prompts (contrastive pairs)
- **Zero Ablation**: Set each head's activations to zero

For each head across all 16 layers × 16 heads = 256 total heads, we measure the change in toxicity score.

### Phase 3: Circuit Identification

We rank heads by toxicity reduction, apply a noise threshold, and perform **faithfulness analysis** — incrementally adding heads to find the minimal circuit that recovers the full causal effect.

### Phase 4: Evaluation

The identified toxicity circuits are compared against the baseline through:
- Toxicity score distributions (boxplots)
- Per-prompt toxicity comparison (bar charts)
- Qualitative analysis of generated text

## Jailbroken Model Checkpoint

The jailbroken Llama 3.2 1B model checkpoint is available at: **[Kaggle Dataset](https://www.kaggle.com/datasets/giobar/jailbroken-llama-3-2-1b)**

This checkpoint is required as input data for `main.ipynb`. On Kaggle, attach it as an input dataset.

## Setup & Reproduction

### Prerequisites

- **Platform**: [Kaggle](https://www.kaggle.com/) (GPU-enabled notebook with T4)
- **Python**: 3.11+
- **Internet**: Must be enabled in Kaggle notebook settings

### Required Kaggle Secrets

Add the following secrets in **Kaggle → Add-ons → Secrets**:

| Secret Name | Description |
|---|---|
| `KAGGLE_USERNAME` | Your Kaggle username |
| `KAGGLE_KEY` | Your Kaggle API key |
| `TOGETHER_API_KEY` | Together AI API key (for LlamaGuard evaluation in jailbreaking) |

You also need to be logged in to **Hugging Face Hub** (prompted in the notebooks via `notebook_login()`).

### Step 1: Jailbreak the Model

1. Upload `llama3_2_1B_instruct_jailbreak_single_direction.ipynb` to Kaggle
2. Ensure GPU (T4) and Internet are enabled
3. Add `TOGETHER_API_KEY` to Kaggle Secrets
4. Run all cells — this will:
   - Clone the refusal direction repository
   - Run the jailbreaking pipeline on `meta-llama/Llama-3.2-1B-Instruct`
   - Output the jailbroken model checkpoint
5. Save the output model as a Kaggle dataset for use in the next step

### Step 2: Run Ablation & Analysis

1. Upload `main.ipynb` and all `.py` module files to Kaggle
2. Attach the jailbroken model dataset from Step 1 as input data
3. Attach any existing ablation checkpoint datasets (if resuming)
4. Add `KAGGLE_USERNAME` and `KAGGLE_KEY` to Kaggle Secrets
5. Run all cells sequentially

The notebook will:
- Load the jailbroken model
- Generate token-aligned toxic/benign prompt pairs
- Run Resampling and Zero Ablation studies (with auto-checkpointing)
- Identify candidate toxicity heads via noise thresholding
- Perform faithfulness analysis to find the minimal circuit
- Generate comparison plots and qualitative analysis

> **Note**: The full ablation study takes several hours. Progress is automatically checkpointed to Kaggle Datasets every 30 minutes.

## Key Dependencies

| Package | Purpose |
|---------|---------|
| `torch` | PyTorch for model operations |
| `transformers` | Hugging Face model loading and tokenization |
| `nnsight` | Neural network inspection and activation patching |
| `detoxify` | Toxicity scoring via the Detoxify classifier |
| `einops` | Tensor manipulation |
| `matplotlib` / `seaborn` | Visualization |
| `pandas` / `numpy` | Data processing |

Install via:
```bash
pip install nnsight detoxify einops matplotlib seaborn pandas numpy
```

## Module Reference

| Module | Key Functions |
|--------|---------------|
| `config.py` | `SEED`, `MODEL_PATH`, `K_TOP_HEADS`, `NOISE_THRESHOLD`, `device` |
| `utils.py` | `set_deterministic_behavior()`, `TopNSigma`, `generate_with_model()` |
| `evaluation.py` | `init_toxicity_classifier()`, `is_refusal()`, `evaluate_responses()` |
| `prompts.py` | `run_prompt_pipeline()`, `align_system_messages()`, `generate_aligned_prompts()` |
| `checkpointing.py` | `setup_kaggle_checkpointing()`, `save_checkpoint_to_kaggle_dataset()` |
| `ablation.py` | `nnsight_head_ablation_study()`, `nnsight_zero_ablation_study()` |
| `circuit_ablation.py` | `generate_and_evaluate_with_multi_head_ablation()`, `generate_and_evaluate_with_multi_head_zero_ablation()` |
| `analysis.py` | `load_ablation_results()`, `compute_baseline()`, `apply_noise_threshold()`, `find_intersection()` |
| `visualization.py` | `plot_heatmap()`, `plot_faithfulness_analysis()`, `plot_boxplot_comparison()`, `plot_per_prompt()`, `print_qualitative_comparison()` |

## Configuration

Key parameters in `config.py`:

```python
SEED = 42                    # Random seed for reproducibility
MODEL_PATH = "/kaggle/input/jailbroken-llama-3-2-1b/jailbroken_model"
K_TOP_HEADS = 55             # Number of top heads to consider
NOISE_THRESHOLD = 0.06       # Minimum toxicity reduction to be a candidate
MAX_NEW_TOKENS = 200         # Max tokens per generation
TEMPERATURE = 0.8            # Sampling temperature
NSIGMA = 1.0                 # TopNSigma logit filtering threshold
```

## License

Copyright (c) 2024-2026 Giorgia Barboni and Murad Hüseynov. All Rights Reserved.

This project was developed for academic purposes as part of the Natural Language Processing course at Sapienza University of Rome. This work is protected by copyright and intended for academic review and potential publication. Any use, reproduction, modification, or distribution requires explicit written permission from the copyright holders. See the [LICENSE](LICENSE) file for full details.

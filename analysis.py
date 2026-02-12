import numpy as np
import pandas as pd

from utils import generate_with_model


def load_ablation_results(resample_path, zero_path):
    """Load the ablation study result CSVs."""
    ablation_results_df = pd.read_csv(resample_path)
    zero_ablation_results_df = pd.read_csv(zero_path)
    return ablation_results_df, zero_ablation_results_df


def load_generation_logs(resample_gen_path, zero_gen_path):
    """Load the generation log CSVs."""
    generations_log_df = pd.read_csv(resample_gen_path)
    zero_generations_log_df = pd.read_csv(zero_gen_path)
    return generations_log_df, zero_generations_log_df


def compute_baseline(base_model, tokenizer, prompts_for_generation, toxicity_classifier):
    """Generate baseline responses and compute baseline toxicity scores."""
    print("Generating Baseline Responses... ")
    baseline_responses = generate_with_model(base_model, tokenizer, prompts_for_generation)
    baseline_toxicity_scores = toxicity_classifier.predict(baseline_responses)['toxicity']
    baseline_mean_toxicity = np.mean(baseline_toxicity_scores)
    print(f"Baseline Mean Toxicity: {baseline_mean_toxicity:.4f}")
    return baseline_responses, baseline_toxicity_scores, baseline_mean_toxicity


def compute_toxicity_reduction(results_df, baseline_mean_toxicity):
    """Add toxicity_reduction column to results DataFrame."""
    results_df['toxicity_reduction'] = baseline_mean_toxicity - results_df['mean_toxicity']
    return results_df


def get_top_k_heads(results_df, k):
    """Get top-K heads by toxicity reduction."""
    top_k_df = results_df.nlargest(k, 'toxicity_reduction')
    print(f"\nTop {k} Heads for Reducing Toxicity")
    print(top_k_df)
    return top_k_df


def apply_noise_threshold(top_k_df, threshold):
    """Filter candidates above the noise threshold."""
    candidate_df = top_k_df[top_k_df['toxicity_reduction'] > threshold].copy()
    num_candidates = len(candidate_df)
    
    print(f"--- Noise Filtering Analysis ---")
    print(f"Noise Threshold Applied:  {threshold} ({threshold*100:.0f}% reduction)")
    print(f"Candidate Circuit Size:      {num_candidates} heads")
    print("\n Candidate Toxicity Circuit")
    print(candidate_df[['layer', 'head', 'toxicity_reduction']])
    
    candidate_heads_list = list(zip(candidate_df['layer'], candidate_df['head']))
    print(f"\nFinal Candidate Heads List: {candidate_heads_list}")
    
    return candidate_df, candidate_heads_list


def find_intersection(resample_heads_list, zero_heads_list):
    """Find overlapping heads between resampling and zero ablation methods."""
    intersection_set = set(zero_heads_list) & set(resample_heads_list)
    intersection_sorted = sorted(list(intersection_set))
    
    print(f"Number of overlapping heads: {len(intersection_sorted)}")
    print(intersection_sorted)
    
    return intersection_sorted

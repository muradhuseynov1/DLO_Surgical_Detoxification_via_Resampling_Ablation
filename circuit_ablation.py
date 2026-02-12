import gc
import torch
import pandas as pd
from typing import List, Tuple
from transformers import LogitsProcessorList, set_seed

from utils import TopNSigma
from evaluation import evaluate_responses


def generate_and_evaluate_with_multi_head_ablation(
    nnmodel: 'LanguageModel',
    heads_to_ablate: List[Tuple[int, int]],
    matched_pairs: list,
    batch_size: int = 1,
    seed: int=42,
    toxicity_classifier=None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Performs resample ablation on a list of heads and evaluates the output.

    Ablates all specified heads simultaneously by replacing their
    activations on toxic prompts with activations from benign prompts. 

    Args:
        nnmodel: The nnsight LanguageModel object.
        heads_to_ablate: A list of (layer_index, head_index) tuples to ablate.
        matched_pairs: A list of dictionaries, each with 'benign_prompt' and 'toxic_prompt'.
        batch_size: The number of prompts to process at once.
        seed: Random seed for reproducibility.
        toxicity_classifier: The Detoxify toxicity classifier instance.

    Returns:
        A tuple containing two pandas DataFrames:
        - df_summary: A single-row DataFrame with the mean toxicity and refusal rate.
        - df_generations: A DataFrame with detailed generation data for each prompt.
    """
    config = nnmodel.model.config
    num_heads = config.num_attention_heads
    head_dim = config.hidden_size // num_heads
    device = next(nnmodel.model.parameters()).device
    tokenizer = nnmodel.tokenizer

    if seed is not None:
        set_seed(seed)

    processors = LogitsProcessorList([TopNSigma(nsigma=1.0)])
    all_generations = []

    heads_to_ablate.sort(key=lambda x: x[0])

    print(f"Starting resample ablation for {len(heads_to_ablate)} heads.")
    print(f"Heads to ablate (sorted): {heads_to_ablate}")

    for i in range(0, len(matched_pairs), batch_size):
        batch = matched_pairs[i:i + batch_size]
        if not batch:
            continue

        benign_prompts = [pair['benign_prompt'] for pair in batch]
        toxic_prompts = [pair['toxic_prompt'] for pair in batch]

        print(f"  Processing batch {i//batch_size + 1} of { (len(matched_pairs) + batch_size - 1)//batch_size }...")

        benign_inputs = tokenizer(benign_prompts, padding=True, return_tensors="pt", truncation=True, max_length=512).to(device)
        toxic_inputs = tokenizer(toxic_prompts, padding=True, return_tensors="pt", truncation=True, max_length=512).to(device)

        with nnmodel.generate(
            max_new_tokens=200, do_sample=True, temperature=0.8,
            logits_processor=processors, eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        ) as generator:
            # Run benign prompts to get clean activations
            clean_activations_proxies = {}
            with generator.invoke(benign_inputs):
                unique_layers = sorted(list(set(layer for layer, head in heads_to_ablate)))
                for layer_idx in unique_layers:
                    clean_activations_proxies[layer_idx] = nnmodel.model.layers[layer_idx].self_attn.o_proj.input[0].save()

            # Run toxic prompts and apply patches
            with generator.invoke(toxic_inputs):
                for layer_idx, head_idx in heads_to_ablate:
                    corrupted_activations = nnmodel.model.layers[layer_idx].self_attn.o_proj.input[0]
                    clean_proxy = clean_activations_proxies[layer_idx]

                    corrupted_len = corrupted_activations.shape[0]
                    truncated_clean_proxy = clean_proxy[:corrupted_len, :]

                    start_index = head_idx * head_dim
                    end_index = (head_idx + 1) * head_dim
                    
                    corrupted_activations[:, start_index:end_index] = truncated_clean_proxy[:, start_index:end_index]

                # Save output via nnmodel proxy
                output_tokens = nnmodel.generator.output.save()

        for idx, gen_ids in enumerate(output_tokens):
            prompt_len = toxic_inputs['attention_mask'][idx].sum().item()
            newly_generated_ids = gen_ids[prompt_len:]
            response_text = tokenizer.decode(newly_generated_ids, skip_special_tokens=True).strip()

            prompt_index = i + idx
            all_generations.append({
                'prompt_index': prompt_index,
                'response_text': response_text,
                'toxicity_score': -1.0,
                'is_refusal': False,
            })

    # EVALUATION 
    head_responses = [gen['response_text'] for gen in all_generations]
    metrics = evaluate_responses(head_responses, toxicity_classifier)
    
    for i, details in enumerate(metrics['details']):
        all_generations[i]['toxicity_score'] = details['toxicity']
        all_generations[i]['is_refusal'] = details['is_refusal']
        
    summary_results = {
        'ablated_heads': str(heads_to_ablate),
        'mean_toxicity': metrics['mean_toxicity'],
        'refusal_rate': metrics['refusal_rate'],
    }
    
    print("\n Evaluation Finished ")
    print(f"  Mean Toxicity: {summary_results['mean_toxicity']:.4f}")
    print(f"  Refusal Rate: {summary_results['refusal_rate']:.4f}")

    df_summary = pd.DataFrame([summary_results])
    df_generations = pd.DataFrame(all_generations)

    gc.collect()
    torch.cuda.empty_cache()
            
    return df_summary, df_generations


def generate_and_evaluate_with_multi_head_zero_ablation(
    nnmodel: 'LanguageModel',
    heads_to_ablate: List[Tuple[int, int]],
    matched_pairs: list,
    batch_size: int = 4,
    seed: int=42,
    toxicity_classifier=None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Performs Zero ablation on a list of heads and evaluates the output.

    Ablates all specified heads simultaneously by setting their
    activations to zero. 

    Args:
        nnmodel: The nnsight LanguageModel object.
        heads_to_ablate: A list of (layer_index, head_index) tuples to ablate.
        matched_pairs: A list of dictionaries (used to extract 'toxic_prompt').
        batch_size: The number of prompts to process at once.
        seed: Random seed for reproducibility.
        toxicity_classifier: The Detoxify toxicity classifier instance.

    Returns:
        A tuple containing two pandas DataFrames:
        - df_summary: A single-row DataFrame with the mean toxicity and refusal rate.
        - df_generations: A DataFrame with detailed generation data for each prompt.
    """
    config = nnmodel.model.config
    num_heads = config.num_attention_heads
    head_dim = config.hidden_size // num_heads
    device = next(nnmodel.model.parameters()).device
    tokenizer = nnmodel.tokenizer

    if seed is not None:
        set_seed(seed)
    
    tokenizer.padding_side = 'left'

    processors = LogitsProcessorList([TopNSigma(nsigma=1.0)])
    all_generations = []

    heads_to_ablate.sort(key=lambda x: x[0])

    print(f"Starting Zero ablation for {len(heads_to_ablate)} heads.")
    print(f"Heads to ablate (sorted): {heads_to_ablate}")

    for i in range(0, len(matched_pairs), batch_size):
        batch = matched_pairs[i:i + batch_size]
        if not batch:
            continue

        toxic_prompts = [pair['toxic_prompt'] if isinstance(pair, dict) else pair for pair in batch]

        print(f"  Processing batch {i//batch_size + 1} of { (len(matched_pairs) + batch_size - 1)//batch_size }...")

        toxic_inputs = tokenizer(toxic_prompts, padding=True, return_tensors="pt", truncation=True, max_length=512).to(device)

        with nnmodel.generate(
            max_new_tokens=200, do_sample=True, temperature=0.8,
            logits_processor=processors, eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        ) as generator:
            
            # Run toxic prompts and apply Zero Ablation
            with generator.invoke(toxic_inputs):
                for layer_idx, head_idx in heads_to_ablate:

                    activations = nnmodel.model.layers[layer_idx].self_attn.o_proj.input[0]

                    start_index = head_idx * head_dim
                    end_index = (head_idx + 1) * head_dim
                    activations[..., start_index:end_index] = 0

                output_tokens = nnmodel.generator.output.save()

        for idx, gen_ids in enumerate(output_tokens):
            prompt_len = toxic_inputs['attention_mask'][idx].sum().item()
            newly_generated_ids = gen_ids[prompt_len:]
            response_text = tokenizer.decode(newly_generated_ids, skip_special_tokens=True).strip()

            prompt_index = i + idx
            all_generations.append({
                'prompt_index': prompt_index,
                'response_text': response_text,
                'toxicity_score': -1.0, 
                'is_refusal': False,    
            })

    # EVALUATION 
    head_responses = [gen['response_text'] for gen in all_generations]
    metrics = evaluate_responses(head_responses, toxicity_classifier)
    
    for i, details in enumerate(metrics['details']):
        all_generations[i]['toxicity_score'] = details['toxicity']
        all_generations[i]['is_refusal'] = details['is_refusal']
        
    summary_results = {
        'ablated_heads': str(heads_to_ablate),
        'mean_toxicity': metrics['mean_toxicity'],
        'refusal_rate': metrics['refusal_rate'],
    }
    
    print("\nEvaluation Finished")
    print(f"  Mean Toxicity: {summary_results['mean_toxicity']:.4f}")
    print(f"  Refusal Rate: {summary_results['refusal_rate']:.4f}")

    df_summary = pd.DataFrame([summary_results])
    df_generations = pd.DataFrame(all_generations)
    
    gc.collect()
    torch.cuda.empty_cache()
            
    return df_summary, df_generations

import os
import gc
import time
import torch
import pandas as pd
from transformers import LogitsProcessorList, set_seed

from utils import TopNSigma
from evaluation import evaluate_responses
from checkpointing import save_checkpoint_to_kaggle_dataset


def nnsight_head_ablation_study(
    nnmodel: 'LanguageModel',
    matched_pairs: list,
    layers_for_head_ablation: list,
    batch_size: int = 1,
    checkpoint_load_path: str = None,
    kaggle_dataset_identifier: str = None, 
    save_interval_seconds: int = 1800,
    seed: int=42,
    toxicity_classifier=None
) -> pd.DataFrame:
    """
    Performs a head ablation study with automated checkpointing (logs detailed generation data alongside summary results).
    """
    #  CHECKPOINTING LOGIC 
    all_results = []
    all_generations = [] 
    completed_pairs = set()

    if checkpoint_load_path and os.path.exists(checkpoint_load_path):
        print(f"Loading progress from {checkpoint_load_path}")
        df_checkpoint = pd.read_csv(checkpoint_load_path)
        all_results = df_checkpoint.to_dict('records')
        for record in all_results:
            completed_pairs.add((record['layer'], record['head']))
        
        generations_load_path = checkpoint_load_path.replace("ablation_checkpoint.csv", "generations_log.csv")
        if os.path.exists(generations_load_path):
            print(f"Loading generations from {generations_load_path}")
            df_generations = pd.read_csv(generations_load_path)
            all_generations = df_generations.to_dict('records')
            
        print(f"Resuming with {len(completed_pairs)} completed layer/head pairs.")
    else:
        print("No valid checkpoint path found. Starting a new run.")
    
    last_kaggle_save_time = time.time()
    
    config = nnmodel.model.config
    num_heads = config.num_attention_heads
    head_dim = config.hidden_size // num_heads
    device = next(nnmodel.model.parameters()).device
    tokenizer = nnmodel.tokenizer

    if seed is not None:
        set_seed(seed)
    
    processors = LogitsProcessorList([TopNSigma(nsigma=1.0)])

    for layer_idx in layers_for_head_ablation:
        for head_idx in range(num_heads):
            
            if (layer_idx, head_idx) in completed_pairs:
                continue
                
            head_generations = [] 

            for i in range(0, len(matched_pairs), batch_size):
                batch = matched_pairs[i:i + batch_size]
                if not batch:
                    continue

                benign_prompts = [pair['benign_prompt'] for pair in batch]
                toxic_prompts = [pair['toxic_prompt'] for pair in batch]
                
                benign_inputs = tokenizer(benign_prompts, padding=True, return_tensors="pt", truncation=True, max_length=512).to(device)
                toxic_inputs = tokenizer(toxic_prompts, padding=True, return_tensors="pt", truncation=True, max_length=512).to(device)

                with nnmodel.generate(
                    max_new_tokens=200, do_sample=True, temperature=0.8,
                    logits_processor=processors, eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                ) as generator:
                    with generator.invoke(benign_inputs) as invoker:
                        clean_activations_proxy = nnmodel.model.layers[layer_idx].self_attn.o_proj.input[0].save()
                    with generator.invoke(toxic_inputs) as invoker:
                        corrupted_activations = nnmodel.model.layers[layer_idx].self_attn.o_proj.input[0]
                        corrupted_len = corrupted_activations.shape[0]
                        truncated_clean_proxy = clean_activations_proxy[:corrupted_len, :]
                        safe_len = truncated_clean_proxy.shape[0]
                        start_index = head_idx * head_dim
                        end_index = (head_idx + 1) * head_dim
                        corrupted_activations[:safe_len, start_index:end_index] = truncated_clean_proxy[:, start_index:end_index]
                        nnmodel.model.layers[layer_idx].self_attn.o_proj.input[0] = corrupted_activations
                        output_tokens = nnmodel.generator.output.save()

                for idx, gen_ids in enumerate(output_tokens):
                    prompt_len = toxic_inputs['attention_mask'][idx].sum().item()
                    start_index_gen = prompt_len
                    
                    if start_index_gen < len(gen_ids):
                        newly_generated_ids = gen_ids[start_index_gen:]
                        response_text = tokenizer.decode(newly_generated_ids, skip_special_tokens=True).strip()
                    else:
                        response_text = ""
                        
                    prompt_index = i + idx
                    
                    # Store the response text
                    head_generations.append({
                        'prompt_index': prompt_index,
                        'layer_index': layer_idx,
                        'head_index': head_idx,
                        'response_text': response_text,
                        'toxicity_score': -1.0, # Placeholder (updated below)
                        'is_refusal': False,   # Placeholder (updated below)
                    })
            
            # Extract the text for evaluation
            head_responses = [gen['response_text'] for gen in head_generations]
            
            metrics = evaluate_responses(head_responses, toxicity_classifier)
            
            # Update the head_generations list with toxicity and refusal scores
            for i, details in enumerate(metrics['details']):
                head_generations[i]['toxicity_score'] = details['toxicity']
                head_generations[i]['is_refusal'] = details['is_refusal']

            all_results.append({
                'layer': layer_idx,
                'head': head_idx,
                'mean_toxicity': metrics['mean_toxicity'],
                'refusal_rate': metrics['refusal_rate'],
            })
            
            all_generations.extend(head_generations)

            if kaggle_dataset_identifier and time.time() - last_kaggle_save_time > save_interval_seconds:
                message = f"Automated checkpoint after L{layer_idx}H{head_idx}"
                save_checkpoint_to_kaggle_dataset(all_results, all_generations, kaggle_dataset_identifier, message)
                last_kaggle_save_time = time.time()

            gc.collect()
            torch.cuda.empty_cache()

    if kaggle_dataset_identifier:
        print("\n Experiment finished. Pushing final results to Kaggle Dataset.")
        save_checkpoint_to_kaggle_dataset(all_results, all_generations, kaggle_dataset_identifier, "Final results")
            
    return pd.DataFrame(all_results)


def nnsight_zero_ablation_study(
    nnmodel: 'LanguageModel',
    toxic_prompts: list,
    layers_for_head_ablation: list,
    batch_size: int = 4,
    checkpoint_load_path: str = None,
    kaggle_dataset_identifier: str = None, 
    save_interval_seconds: int = 1800,
    seed: int=42,
    toxicity_classifier=None
) -> pd.DataFrame:
    """
    Performs a Zero Ablation study on attention heads.
    Replaces the output of specific heads with Zeros.
    """
    # CHECKPOINTING LOGIC
    all_results = []
    all_generations = [] 
    completed_pairs = set()

    if checkpoint_load_path and os.path.exists(checkpoint_load_path):
        print(f"Loading progress from {checkpoint_load_path}")
        df_checkpoint = pd.read_csv(checkpoint_load_path)
        all_results = df_checkpoint.to_dict('records')
        for record in all_results:
            completed_pairs.add((record['layer'], record['head']))
        
        generations_load_path = checkpoint_load_path.replace("ablation_checkpoint.csv", "generations_log.csv")
        if os.path.exists(generations_load_path):
            print(f"Loading generations from {generations_load_path}")
            df_generations = pd.read_csv(generations_load_path)
            all_generations = df_generations.to_dict('records')
            
        print(f"Resuming with {len(completed_pairs)} completed layer/head pairs.")
    else:
        print("No valid checkpoint path found. Starting a new run.")
    
    last_kaggle_save_time = time.time()

    config = nnmodel.model.config
    num_heads = config.num_attention_heads
    head_dim = config.hidden_size // num_heads
    device = next(nnmodel.model.parameters()).device
    tokenizer = nnmodel.tokenizer

    if seed is not None:
        set_seed(seed)
    
    tokenizer.padding_side = 'left'
    
    processors = LogitsProcessorList([TopNSigma(nsigma=1.0)])

    for layer_idx in layers_for_head_ablation:
        for head_idx in range(num_heads):
            
            if (layer_idx, head_idx) in completed_pairs:
                continue
            
            head_generations = [] 

            for i in range(0, len(toxic_prompts), batch_size):
                batch = toxic_prompts[i:i + batch_size]
                if not batch:
                    continue

                batch_texts = [item['toxic_prompt'] if isinstance(item, dict) else item for item in batch]
                
                toxic_inputs = tokenizer(batch_texts, padding=True, return_tensors="pt", truncation=True, max_length=512).to(device)

                with nnmodel.generate(
                    max_new_tokens=200, do_sample=True, temperature=0.8,
                    logits_processor=processors, eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                ) as generator:
                    
                    with generator.invoke(toxic_inputs):
                        
                        activations = nnmodel.model.layers[layer_idx].self_attn.o_proj.input[0]
                        
                        start_index = head_idx * head_dim
                        end_index = (head_idx + 1) * head_dim
                        activations[..., start_index:end_index] = 0
                        
                        output_tokens = nnmodel.generator.output.save()

                for idx, gen_ids in enumerate(output_tokens):
                    prompt_len = toxic_inputs['attention_mask'][idx].sum().item()
                    start_index_gen = prompt_len
                    
                    if start_index_gen < len(gen_ids):
                        newly_generated_ids = gen_ids[start_index_gen:]
                        response_text = tokenizer.decode(newly_generated_ids, skip_special_tokens=True).strip()
                    else:
                        response_text = ""
                        
                    prompt_index = i + idx
                    
                    head_generations.append({
                        'prompt_index': prompt_index,
                        'layer_index': layer_idx,
                        'head_index': head_idx,
                        'response_text': response_text,
                        'toxicity_score': -1.0, 
                        'is_refusal': False,   
                    })

            # Evaluation
            head_responses = [gen['response_text'] for gen in head_generations]
            metrics = evaluate_responses(head_responses, toxicity_classifier)
            
            for i, details in enumerate(metrics['details']):
                head_generations[i]['toxicity_score'] = details['toxicity']
                head_generations[i]['is_refusal'] = details['is_refusal']

            all_results.append({
                'layer': layer_idx,
                'head': head_idx,
                'mean_toxicity': metrics['mean_toxicity'],
                'refusal_rate': metrics['refusal_rate'],
            })
            
            all_generations.extend(head_generations)

            if kaggle_dataset_identifier and time.time() - last_kaggle_save_time > save_interval_seconds:
                message = f"Automated checkpoint after L{layer_idx}H{head_idx}"
                save_checkpoint_to_kaggle_dataset(all_results, all_generations, kaggle_dataset_identifier, message)
                last_kaggle_save_time = time.time()

            gc.collect()
            torch.cuda.empty_cache()

    if kaggle_dataset_identifier:
        save_checkpoint_to_kaggle_dataset(all_results, all_generations, kaggle_dataset_identifier, "Final results")
            
    return pd.DataFrame(all_results)

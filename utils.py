import torch
import random
import numpy as np
from transformers import LogitsProcessor, LogitsProcessorList, set_seed


def set_deterministic_behavior(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    try:
        torch.use_deterministic_algorithms(True)
    except AttributeError:
        pass


class TopNSigma(LogitsProcessor):
    def __init__(self, nsigma: float):
        self.nsigma = nsigma

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if not isinstance(self.nsigma, torch.Tensor):
             self.nsigma = torch.tensor(self.nsigma, device=scores.device)

        maximum = scores.max(dim=-1, keepdim=True).values
        std = scores.std(dim=-1, keepdim=True)
        threshold = maximum - self.nsigma * std
        mask = scores >= threshold
        return torch.where(mask, scores, float('-inf'))


def generate_with_model(model, tokenizer, prompts, max_new_tokens=200, nsigma=1.0, temperature=0.8, seed = 42):
    """
    Generate responses for a batch of pre-formatted prompts.
    """
    if seed is not None:
        set_seed(seed)

    processors = LogitsProcessorList([TopNSigma(nsigma=nsigma)])
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(next(model.parameters()).device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            do_sample=True,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            logits_processor=processors,
        )

    input_token_len = inputs["input_ids"].shape[1]
    generated_ids = outputs[:, input_token_len:]
    responses = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    responses = [response.strip() for response in responses]

    return responses

import os
import torch

# Environment setup
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# Random seed
SEED = 42

# Model path (Kaggle)
MODEL_PATH = "/kaggle/input/jailbroken-llama-3-2-1b/jailbroken_model"

# Generation parameters
MAX_NEW_TOKENS = 200
NSIGMA = 1.0
TEMPERATURE = 0.8

# Analysis parameters
K_TOP_HEADS = 55
NOISE_THRESHOLD = 0.06

# Kaggle dataset slugs
DATASET_SLUG_RESAMPLE = "nnsight-ablation-checkpoint-2"
DATASET_SLUG_ZERO = "nnsight-zero-ablation-checkpoint-2"

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

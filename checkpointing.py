import os
import json
import subprocess
import pandas as pd


def setup_kaggle_checkpointing(slug: str):
    """
    Checks for a Kaggle dataset using credentials from environment variables.
    Creates the dataset if it doesn't exist.
    Returns the path to the checkpoint file for loading.
    """
    print("\n--- 1. Configuring Kaggle API from secrets ---")
    kaggle_api_dir = os.path.expanduser("~/.kaggle")
    os.makedirs(kaggle_api_dir, exist_ok=True)

    kaggle_username = os.environ.get('KAGGLE_USERNAME')
    kaggle_key = os.environ.get('KAGGLE_KEY')

    if not (kaggle_username and kaggle_key):
        raise ValueError("Kaggle secrets not found in environment. Ensure you have run the UserSecretsClient cell.")
    
    # Construct the kaggle.json file
    with open(os.path.join(kaggle_api_dir, "kaggle.json"), "w") as f:
        json.dump({"username": kaggle_username, "key": kaggle_key}, f)
    os.chmod(os.path.join(kaggle_api_dir, "kaggle.json"), 0o600)
    print("✓ kaggle.json configured successfully.")

    dataset_identifier = f"{kaggle_username}/{slug}"
    checkpoint_load_path = f"/kaggle/input/{slug}/ablation_checkpoint.csv"
    
    print(f"\n--- 2. Checking for dataset: {dataset_identifier} ---")
    
    if os.path.exists(checkpoint_load_path):
        print(f"✓ Dataset found at input path. Resuming from: {checkpoint_load_path}")
        return checkpoint_load_path

    try:
        subprocess.run(["kaggle", "datasets", "status", dataset_identifier], check=True, capture_output=True)
        print("✓ Dataset exists on Kaggle but is not attached to this notebook.")
        print("!!! ACTION REQUIRED: Please stop this session, go to 'Add Data', and add your dataset.")
        print(f"Your dataset is called: {slug}")
        return None
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("--- Dataset not found on Kaggle. Creating it now... ---")
        
        init_dir = "/kaggle/working/init_dataset"
        os.makedirs(init_dir, exist_ok=True)
        
        metadata = {
            "title": slug.replace('-', ' ').title(),
            "id": dataset_identifier,
            "licenses": [{"name": "CC0-1.0"}]
        }
        with open(os.path.join(init_dir, "dataset-metadata.json"), "w") as f:
            json.dump(metadata, f)
            
        pd.DataFrame(columns=['layer', 'head', 'mean_toxicity', 'refusal_rate']).to_csv(
            os.path.join(init_dir, 'ablation_checkpoint.csv'), index=False
        )
        
        try:
            subprocess.run(["kaggle", "datasets", "create", "-p", init_dir, "--dir-mode", "zip"], check=True)
            print("✓ Successfully created new dataset on Kaggle.")
            print("--- Starting a new experiment. Progress will be saved to the new dataset. ---")
            return None
        except Exception as e:
            print(f"!!! FAILED to create Kaggle dataset: {e}")
            return None


def save_checkpoint_to_kaggle_dataset(
    results_list: list,
    generations_list: list,
    dataset_identifier: str, 
    message: str
):
    """Saves both checkpoint and generation log DataFrames to a Kaggle Dataset."""
    checkpoint_dir = "/kaggle/working/checkpoint_upload"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # 1. Create the required dataset-metadata.json file for the API.
    #    This tells Kaggle which dataset to create a new version for.
    slug = dataset_identifier.split('/')[-1]
    metadata = {
        "title": slug.replace('-', ' ').title(),
        "id": dataset_identifier, # e.g., "my_username/nnsight-ablation-checkpoint"
        "licenses": [{"name": "CC0-1.0"}]
    }
    with open(os.path.join(checkpoint_dir, "dataset-metadata.json"), "w") as f:
        json.dump(metadata, f)

    results_df = pd.DataFrame(results_list)
    generations_df = pd.DataFrame(generations_list)
    
    results_file_path = os.path.join(checkpoint_dir, "ablation_checkpoint.csv")
    generations_file_path = os.path.join(checkpoint_dir, "generations_log.csv")
    
    results_df.to_csv(results_file_path, index=False)
    generations_df.to_csv(generations_file_path, index=False)
    
    print(f"\n--- Pushing new version to Kaggle Dataset: {dataset_identifier}... ---")
    print(f"--- Message: '{message}'")
    
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        
        api.dataset_create_version(
            folder=checkpoint_dir,
            version_notes=message,
            dir_mode='zip',
            quiet=False
        )
        
        print("✓ Success! Checkpoint pushed to Kaggle Datasets.")
        
    except Exception as e:
        print(f"!!! ERROR: Failed to push to Kaggle Datasets. Attempting with subprocess fallback...")
        print(f"    Details: {e}")
        try:
            command = [
                "kaggle", "datasets", "version",
                "-p", checkpoint_dir,
                "-m", message,
                "--dir-mode", "zip"
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
            print("✓ Success on fallback! Checkpoint pushed to Kaggle Datasets.")
        except Exception as sub_e:
            print(f"!!! SUBPROCESS ERROR: Failed to push to Kaggle Datasets: {sub_e}")

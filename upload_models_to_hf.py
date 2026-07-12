"""
Run this in Colab AFTER training (same session, or a fresh one with Drive
mounted). Uploads all 8 variant checkpoints from Drive straight to a
Hugging Face Hub model repo -- cloud to cloud, doesn't touch your laptop's
bandwidth at all.

One-time setup:
    1. Create a free account at https://huggingface.co/join
    2. Get a token (with write access) at https://huggingface.co/settings/tokens
    3. In Colab: from huggingface_hub import notebook_login; notebook_login()
       (paste the token when prompted)
"""
import os
from huggingface_hub import HfApi, create_repo

HF_USERNAME = "your-hf-username"          # <-- EDIT
REPO_ID = f"{HF_USERNAME}/router-variants"
SAVE_ROOT = "/content/drive/MyDrive/router_variants/models"  # same as training notebook

VARIANTS = [
    "v1_prior_pool",
    "v2_length",
    "v3_domain_rules",
    "v4_knn_anchor",
    "v5_ensemble_majority",
    "v6_contrarian",
    "v7_random_control",
    "v8_conservative_rules",
]

api = HfApi()
create_repo(REPO_ID, repo_type="model", exist_ok=True)  # public by default -- no HF token needed to download later
print(f"Repo ready: https://huggingface.co/{REPO_ID}")

for variant in VARIANTS:
    local_dir = os.path.join(SAVE_ROOT, variant)
    if not os.path.isdir(local_dir):
        print(f"SKIP {variant}: not found at {local_dir}")
        continue
    print(f"Uploading {variant} ...")
    api.upload_folder(
        folder_path=local_dir,
        repo_id=REPO_ID,
        repo_type="model",
        path_in_repo=variant,
    )
    print(f"  done -> https://huggingface.co/{REPO_ID}/tree/main/{variant}")

print("\nAll uploads complete.")
print(f"Set HF_REPO_ID: {REPO_ID} in .github/workflows/build-routers.yml")

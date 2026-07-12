# Building 8 variant images in the cloud (no local Docker build needed)

Local Docker builds on a slow connection for 8 separate multi-GB images is
painful. This pipeline builds all 8 in parallel on GitHub's servers and
pushes them straight to Docker Hub -- nothing downloads/uploads through your
laptop.

Flow: **Colab (trained models) → Hugging Face Hub → GitHub Actions → Docker Hub**

## 1. Upload your 8 trained checkpoints to Hugging Face Hub

In your Colab notebook, after training (or in a fresh session with Drive mounted):

```python
from huggingface_hub import notebook_login
notebook_login()   # paste a token from https://huggingface.co/settings/tokens (needs write access)
```

Then run `upload_models_to_hf.py` (edit `HF_USERNAME` at the top first) --
either paste its contents into a Colab cell, or `!python upload_models_to_hf.py`
if you've uploaded it to your Colab session.

This pushes all 8 variant folders from `MyDrive/router_variants/models/` to
one public Hugging Face model repo, cloud to cloud.

## 2. Push this repo to GitHub (without the model weights -- those stay on HF)

```bash
git init
git add .
git commit -m "router agent"
git branch -M main
git remote add origin https://github.com/yourusername/your-repo.git
git push -u origin main
```

`routing_model/` stays empty in git (see `.gitignore`) -- the workflow fills
it per-job from Hugging Face at build time.

## 3. Add two secrets to your GitHub repo

Repo → Settings → Secrets and variables → Actions → New repository secret:

- `DOCKERHUB_USERNAME` -- your Docker Hub username
- `DOCKERHUB_TOKEN` -- a Docker Hub access token (Docker Hub → Account Settings → Security → New Access Token; don't use your password)

## 4. Point the workflow at your Hugging Face repo

Edit `.github/workflows/build-routers.yml`, change this line to match what
`upload_models_to_hf.py` printed at the end:

```yaml
HF_REPO_ID: your-hf-username/router-variants
```

## 5. Run it

Repo → Actions tab → "Build and push router images" → Run workflow.

All 8 matrix jobs (one per variant) run in parallel on GitHub's runners.
Each one: checks out your code, pulls just that variant's model files from
Hugging Face into `routing_model/`, builds the image, pushes it as
`yourdockerhubusername/router-agent:<variant>`.

When it's done you'll have 8 images on Docker Hub:

```
yourusername/router-agent:v1_prior_pool
yourusername/router-agent:v2_length
yourusername/router-agent:v3_domain_rules
yourusername/router-agent:v4_knn_anchor
yourusername/router-agent:v5_ensemble_majority
yourusername/router-agent:v6_contrarian
yourusername/router-agent:v7_random_control
yourusername/router-agent:v8_conservative_rules
```

Pull any one to test it locally without ever building it yourself:

```bash
docker pull yourusername/router-agent:v3_domain_rules
```

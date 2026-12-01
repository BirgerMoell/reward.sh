"""Central project metadata. Edit this single file to rename the project."""

PROJECT_NAME = "reward.sh"
PROJECT_SLUG = "reward-sh"
PROJECT_TAGLINE = "Open RL environments with natural physical rewards for cluster engineering and fast kernels."
HF_ORG = "naiss-se"
HF_DATASET_ID = f"{HF_ORG}/{PROJECT_SLUG}"
GITHUB_URL = f"https://github.com/birgermoell/{PROJECT_NAME}"
LICENSE = "MIT"

BASE_IMAGES = {
    "cpu_container": "ghcr.io/naiss-se/reward-sh-linux:v1",
    "simulator": "ghcr.io/naiss-se/reward-sh-sim:v1",
    "gpu_exclusive": "ghcr.io/naiss-se/reward-sh-gpu:v1",
    "gpu_multi": "ghcr.io/naiss-se/reward-sh-gpu-multi:v1",
}

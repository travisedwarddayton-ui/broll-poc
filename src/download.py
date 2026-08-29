import os, pathlib
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from huggingface_hub import snapshot_download
tok = pathlib.Path(".env").read_text().split("HF_TOKEN=")[1].strip()
dest = "/mnt/projects/dev/broll-poc/models/FLUX.1-dev"
p = snapshot_download(
    "black-forest-labs/FLUX.1-dev",
    local_dir=dest, token=tok,
    ignore_patterns=["flux1-dev.safetensors"],  # skip duplicate single-file (~24GB); diffusers shards are enough
)
print("DOWNLOAD COMPLETE:", p)

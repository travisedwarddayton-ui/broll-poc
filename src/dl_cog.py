import os, pathlib
from huggingface_hub import snapshot_download
tok = pathlib.Path(".env").read_text().split("HF_TOKEN=")[1].strip()
p = snapshot_download("THUDM/CogVideoX-5b-I2V",
    local_dir="/mnt/projects/dev/broll-poc/models/CogVideoX-5b-I2V", token=tok)
print("COG DOWNLOAD COMPLETE:", p)

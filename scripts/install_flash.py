"""Select the official prebuilt FlashAttention wheel matching this Torch ABI."""
import json
from pathlib import Path
import subprocess
import sys
import urllib.request
import torch

version = "2.8.3"
api = f"https://api.github.com/repos/Dao-AILab/flash-attention/releases/tags/v{version}"
request = urllib.request.Request(api, headers={"User-Agent": "bioreason-wsp-setup"})
with urllib.request.urlopen(request, timeout=45) as response:
    release = json.load(response)
torch_version = ".".join(torch.__version__.split(".")[:2])
python_version = f"cp{sys.version_info.major}{sys.version_info.minor}"
abi = str(torch._C._GLIBCXX_USE_CXX11_ABI).upper()
prefix = f"flash_attn-{version}+cu12torch{torch_version}cxx11abi{abi}-{python_version}-{python_version}-linux_x86_64.whl"
assets = [asset for asset in release["assets"] if asset["name"] == prefix]
if len(assets) != 1:
    raise RuntimeError(f"No unique official wheel for Torch {torch_version}, Python {python_version}, ABI {abi}; inspect the release before compiling.")
asset = assets[0]
Path("runs/flash_attention_asset.json").write_text(json.dumps({k: asset.get(k) for k in ("name", "browser_download_url", "digest", "size")}, indent=2))
subprocess.run([sys.executable, "-m", "pip", "install", asset["browser_download_url"]], check=True)
print("Official FlashAttention wheel installed.")

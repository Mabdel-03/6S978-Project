"""A single predeclared seed-0 control with matched tensor support and norm."""
import argparse
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from apply_delta import file_hash
from wsp.edits import gaussian_control, norm64

parser = argparse.ArgumentParser()
parser.add_argument("--delta", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--distribution", choices=("gaussian", "rademacher"), default="gaussian")
args = parser.parse_args()
source, target = Path(args.delta), Path(args.output)
if target.exists():
    raise RuntimeError("Random control already exists; never resample based on performance.")
original = torch.load(source, map_location="cpu", weights_only=True)
metadata = json.loads(source.with_suffix(".json").read_text())
generator = torch.Generator().manual_seed(0)
control = {}
rounding = {}
projection = None
for name, value in original.items():
    support = value != 0
    count = int(support.sum())
    if args.distribution == "rademacher":
        random = torch.zeros_like(value)
        signs = torch.randint(0, 2, (count,), generator=generator).float() * 2 - 1
        random[support] = value[support].abs() * signs
        rounding[name] = 0
    else:
        if not name.startswith('dna_projection.'):
            raise RuntimeError('This study uses Gaussian controls only for projector tensors.')
        if projection is None:
            projection = torch.load(ROOT / 'checkpoints/original/dna_projection.pt',map_location='cpu',weights_only=True)
        random, rounding[name] = gaussian_control(value,projection[name.removeprefix('dna_projection.')],generator)
    control[name] = random
    if int(torch.count_nonzero(random)) != int(torch.count_nonzero(value)):
        raise RuntimeError("Random support count mismatch.")
    if not torch.allclose(norm64(random), norm64(value), rtol=1e-6, atol=1e-7):
        raise RuntimeError("Random control norm mismatch.")
torch.save(control, target)
metadata.update(control="random_support_and_norm_matched", distribution=args.distribution, seed=0,
                minimum_representable_steps=rounding,norm_precision='float64 on nonzero support',
                source_delta_sha256=metadata["delta_sha256"], delta_sha256=file_hash(target))
target.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
print("Fixed seed-0 control saved with matched tensor support and Frobenius norms.")

"""Pick the Qwen adapter checkpoint with the lowest val loss from results/house_train.log; copy it to models/qwen-adapter-house/best_adapters/."""
import re, shutil, sys
from pathlib import Path
here = Path(__file__).parent
log = re.sub(r"\x1b\[[0-9;]*m", "", (here / "results/house_train.log").read_text())
vals = [(float(l), int(i)) for i, l in re.findall(r"^\s*(\d+)\s+val\s+([\d.]+)", log, re.M)]
vals += [(float(l), int(i)) for i, l in re.findall(r"Iter (\d+): Val loss ([\d.]+)", log)]
vals = [v for v in vals if v[1] > 0]
if not vals:
    sys.exit("no val loss lines")
loss, it = min(vals)
src = here / f"models/qwen-adapter-house/{it:07d}_adapters.safetensors"
dst = here / "models/qwen-adapter-house/best"
dst.mkdir(exist_ok=True)
shutil.copy(src, dst / "adapters.safetensors")
shutil.copy(here / "models/qwen-adapter-house/adapter_config.json", dst / "adapter_config.json")
print(f"best iter {it} val loss {loss}; all: {sorted(vals, key=lambda v: v[1])}")
(here / "results/hparams.txt").open("a").write(f"qwen best checkpoint: iter {it} val_loss {loss}\n")

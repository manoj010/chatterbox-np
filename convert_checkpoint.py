"""
Convert a Nepali training checkpoint (.pt) into the .safetensors file the
inference scripts load (t3_mtl_nepali_final.safetensors by default).

    python convert_checkpoint.py t3_nepali_epoch_20.pt
    python convert_checkpoint.py t3_nepali_epoch_20.pt -o my_weights.safetensors

The published checkpoint is a flat dict of tensors; nested {"model": ...} or
{"state_dict": ...} wrappers are unwrapped too.
"""
import argparse

import torch
from safetensors.torch import save_file


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", help="training checkpoint (.pt)")
    p.add_argument("-o", "--output", default="t3_mtl_nepali_final.safetensors")
    args = p.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = state.get("model", state.get("state_dict", state))
    tensors = {k: v.contiguous().clone() for k, v in state.items() if isinstance(v, torch.Tensor)}
    save_file(tensors, args.output)
    print(f"Wrote {len(tensors)} tensors to {args.output}")


if __name__ == "__main__":
    main()

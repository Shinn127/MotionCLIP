from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import numpy as np
import torch

from parser.tools import load_args
from utils.get_model_and_data import get_model_and_data
from utils.humanml3d272 import recover_joints_from_normalized_272
from utils.misc import load_model_wo_clip


def build_parser():
    parser = argparse.ArgumentParser(description="Generate HumanML3D272 motions from text with MotionCLIP.")
    parser.add_argument("checkpoint", type=str, help="Path to checkpoint_XXXX.pth.tar")
    parser.add_argument("--input_file", type=str, required=True, help="Text file, one prompt per line")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save generated motions")
    parser.add_argument("--num_frames", type=int, default=None, help="Override generation length")
    parser.add_argument("--dataset_root", type=str, default=None, help="HumanML3D272 dataset root for mean/std")
    parser.add_argument("--export_joints", action="store_true", help="Also export recovered 22x3 joints")
    parser.add_argument("--device", type=str, default=None, help="Torch device, e.g. cpu or cuda:0")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    folder = checkpoint_path.parent
    parameters = load_args(folder / "opt.yaml")
    parameters["device"] = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    parameters["num_frames"] = args.num_frames or parameters.get("num_frames", 60)

    model, _ = get_model_and_data(parameters, split="test")
    state_dict = torch.load(checkpoint_path, map_location=parameters["device"])
    load_model_wo_clip(model, state_dict)
    model.eval()

    with open(args.input_file, "r", encoding="utf-8") as file_obj:
        texts = [line.strip() for line in file_obj.readlines() if line.strip()]
    if not texts:
        raise ValueError("No valid prompts found in input file.")

    durations = torch.full((len(texts),), int(parameters["num_frames"]), dtype=torch.long, device=parameters["device"])
    output_dir = Path(args.output_dir or folder / "generated_humanml272").expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        generation = model.generate_from_texts(texts, durations)

    outputs = generation["output"].detach().cpu().numpy()[:, 0].transpose(0, 2, 1)
    lengths = generation["lengths"].detach().cpu().numpy().astype(int)

    mean = std = None
    if args.export_joints:
        dataset_root = Path(args.dataset_root or parameters.get("datapath", "./humanml3d_272")).expanduser().resolve()
        mean = np.load(dataset_root / "mean_std" / "Mean.npy").astype(np.float32)
        std = np.load(dataset_root / "mean_std" / "Std.npy").astype(np.float32)

    for index, text in enumerate(texts):
        motion = outputs[index][: lengths[index]]
        np.save(output_dir / f"sample_{index:03d}.npy", motion)
        with open(output_dir / f"sample_{index:03d}.txt", "w", encoding="utf-8") as file_obj:
            file_obj.write(text + "\n")

        if args.export_joints:
            joints = recover_joints_from_normalized_272(motion, mean=mean, std=std)
            np.save(output_dir / f"sample_{index:03d}.joints.npy", joints)

    print(f"Saved {len(texts)} samples to {output_dir}")


if __name__ == "__main__":
    main()

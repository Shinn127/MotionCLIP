from __future__ import annotations

import codecs as cs
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


_SPLIT_ALIASES = {
    "train": "train",
    "val": "val",
    "vald": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
}


class HumanML3D272Dataset(Dataset):
    dataname = "humanml3d272"

    def __init__(
        self,
        datapath: Optional[str] = None,
        split: str = "train",
        num_frames: int = 60,
        sampling: str = "conseq",
        sampling_step: int = 1,
        max_len: int = -1,
        min_len: int = 20,
        num_seq_max: int = -1,
        text_fps: float = 20.0,
        feature_dim: int = 272,
        **kwargs,
    ):
        super().__init__()
        self.root = Path(datapath or "./humanml3d_272").expanduser().resolve()
        self.split = _SPLIT_ALIASES.get(split, split)
        self.num_frames = num_frames
        self.sampling = sampling
        self.sampling_step = sampling_step
        self.max_len = max_len
        self.min_len = min_len
        self.num_seq_max = num_seq_max
        self.text_fps = float(text_fps)
        self.feature_dim = int(feature_dim)
        self.num_classes = 1
        self.njoints = 1
        self.nfeats = self.feature_dim

        self.motion_dir = self.root / "motion_data"
        self.text_dir = self.root / "texts"
        self.meta_dir = self.root / "mean_std"
        self.split_file = self.root / "split" / f"{self.split}.txt"

        if not self.motion_dir.exists() or not self.text_dir.exists() or not self.meta_dir.exists():
            raise FileNotFoundError(
                f"Invalid HumanML3D272 root: {self.root}. Expected `motion_data/`, `texts/`, `mean_std/` and `split/`."
            )
        if not self.split_file.exists():
            raise FileNotFoundError(f"Split file not found: {self.split_file}")

        self.mean = np.load(self.meta_dir / "Mean.npy").astype(np.float32)
        self.std = np.load(self.meta_dir / "Std.npy").astype(np.float32)
        if self.mean.shape[0] != self.feature_dim or self.std.shape[0] != self.feature_dim:
            raise ValueError(
                f"Mean/Std dimension mismatch: expected {self.feature_dim}, got {self.mean.shape[0]} / {self.std.shape[0]}"
            )
        self.std = np.where(self.std == 0, 1.0, self.std)

        with cs.open(self.split_file, "r", encoding="utf-8") as file_obj:
            id_list = [line.strip() for line in file_obj.readlines() if line.strip()]

        self.samples = self._build_samples(id_list)
        self._train = np.arange(len(self.samples))
        self._test = np.arange(len(self.samples))
        self._num_frames_in_video = np.array([sample["length"] for sample in self.samples], dtype=np.int64)

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No valid samples were found in {self.root} for split `{self.split}`."
            )

    def _build_samples(self, id_list: List[str]) -> List[Dict[str, object]]:
        samples: List[Dict[str, object]] = []
        for name in tqdm(id_list, desc=f"Loading HumanML3D272 {self.split}"):
            motion_path = self.motion_dir / f"{name}.npy"
            text_path = self.text_dir / f"{name}.txt"
            if not motion_path.exists() or not text_path.exists():
                continue

            try:
                motion = np.load(motion_path)
            except Exception:
                continue

            if motion.ndim != 2 or motion.shape[1] != self.feature_dim:
                continue
            seq_len = int(motion.shape[0])
            if seq_len < max(1, self.min_len):
                continue

            with cs.open(text_path, "r", encoding="utf-8") as file_obj:
                lines = [line.strip() for line in file_obj.readlines() if line.strip()]

            for line in lines:
                parts = line.split("#")
                if len(parts) < 4:
                    continue
                caption = parts[0].strip()
                if not caption:
                    continue

                try:
                    from_tag = float(parts[2]) if parts[2].strip() else 0.0
                    to_tag = float(parts[3]) if parts[3].strip() else 0.0
                except ValueError:
                    continue

                if np.isnan(from_tag):
                    from_tag = 0.0
                if np.isnan(to_tag):
                    to_tag = 0.0

                if from_tag == 0.0 and to_tag == 0.0:
                    start_frame = 0
                    end_frame = seq_len
                else:
                    start_frame = max(0, int(round(from_tag * self.text_fps)))
                    end_frame = min(seq_len, int(round(to_tag * self.text_fps)))
                    if end_frame <= start_frame:
                        continue

                length = end_frame - start_frame
                if length < max(1, self.min_len):
                    continue

                samples.append(
                    {
                        "name": name,
                        "motion_path": str(motion_path),
                        "caption": caption,
                        "start_frame": start_frame,
                        "end_frame": end_frame,
                        "length": length,
                    }
                )

        if self.num_seq_max > 0:
            samples = samples[: self.num_seq_max]
        return samples

    def _sample_frame_indices(self, nframes: int) -> np.ndarray:
        if self.num_frames == -1 and (self.max_len == -1 or nframes <= self.max_len):
            return np.arange(nframes)

        if self.num_frames == -2:
            if self.min_len <= 0:
                raise ValueError("`min_len` must be > 0 when `num_frames == -2`.")
            max_frame = min(nframes, self.max_len) if self.max_len != -1 else nframes
            num_frames = random.randint(self.min_len, max(max_frame, self.min_len))
        else:
            num_frames = self.num_frames if self.num_frames != -1 else self.max_len

        if num_frames <= 0:
            raise ValueError("`num_frames` must be positive, -1, or -2.")

        if num_frames > nframes:
            padding = np.full((num_frames - nframes,), nframes - 1, dtype=int)
            return np.concatenate((np.arange(nframes), padding))

        if self.sampling in ["conseq", "random_conseq"]:
            if num_frames == 1:
                return np.array([random.randint(0, nframes - 1)], dtype=int)
            step_max = max(1, (nframes - 1) // (num_frames - 1))
            if self.sampling == "conseq":
                if self.sampling_step == -1 or self.sampling_step * (num_frames - 1) >= nframes:
                    step = step_max
                else:
                    step = self.sampling_step
            else:
                step = random.randint(1, step_max)
            lastone = step * (num_frames - 1)
            shift_max = nframes - lastone - 1
            shift = random.randint(0, max(0, shift_max))
            return shift + np.arange(0, lastone + 1, step)

        if self.sampling == "random":
            return np.sort(np.random.choice(np.arange(nframes), num_frames, replace=False))

        raise ValueError(f"Sampling strategy `{self.sampling}` is not supported.")

    def __getitem__(self, index: int):
        sample = self.samples[index]
        motion = np.load(sample["motion_path"]).astype(np.float32)
        motion = motion[sample["start_frame"]:sample["end_frame"]]
        frame_ix = self._sample_frame_indices(len(motion))
        motion = motion[frame_ix]
        motion = (motion - self.mean) / self.std

        inp = torch.from_numpy(motion.T).unsqueeze(0).float()
        return {
            "inp": inp,
            "target": 0,
            "clip_text": sample["caption"],
            "name": sample["name"],
        }

    def __len__(self) -> int:
        return len(self.samples)

    def __repr__(self) -> str:
        return f"{self.dataname} dataset: ({len(self)}, feature_dim={self.feature_dim})"

    def update_parameters(self, parameters):
        parameters["num_classes"] = self.num_classes
        parameters["nfeats"] = self.nfeats
        parameters["njoints"] = self.njoints
        parameters.setdefault("clip_dim", 512)


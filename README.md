# MotionCLIP on HumanML3D272

This repository is an **unofficial implementation** of **MotionCLIP: Exposing Human Motion Generation to CLIP Space** on the **272-dimensional HumanML3D motion representation**.

The core idea is to model motion sequences with a Transformer encoder-decoder and align motion latents with the CLIP semantic space, enabling text-driven human motion generation.

## Dataset Layout

When training `HumanML3D272Dataset`, the dataset root directory is expected to look like this by default:

```text
humanml3d_272/
├── motion_data/
│   └── *.npy
├── texts/
│   └── *.txt
├── mean_std/
│   ├── Mean.npy
│   └── Std.npy
└── split/
    ├── train.txt
    ├── val.txt
    └── test.txt
```

Where:

- `motion_data/*.npy`: one motion sequence per file, typically with shape `(T, 272)`.
- `texts/*.txt`: the text annotations for each sample; each line is parsed as `caption#...#from_tag#to_tag`.
- `mean_std/Mean.npy` and `mean_std/Std.npy`: normalization statistics used for normalization and denormalization.
- `split/*.txt`: sample ID lists for each split.

## Dependency Note

Text-conditioned generation requires the `clip` package:

```bash
pip install git+https://github.com/openai/CLIP.git
```

## Training Example

For HumanML3D272, it is recommended to start with `pose_rep=xyz` and basic reconstruction losses such as `rc` and `vel`:

```bash
python train/train.py \
  --folder outputs/motionclip_hml272 \
  --dataset humanml3d272 \
  --datapath /path/to/humanml3d_272 \
  --pose_rep xyz \
  --modelname motionclip_transformer_rc_vel \
  --batch_size 32 \
  --num_epochs 200 \
  --lr 1e-4 \
  --snapshot 10 \
  --num_frames 60 \
  --min_len 20 \
  --sampling conseq \
  --clip_text_losses cosine \
  --clip_model_name ViT-B/32
```

Notes:

- `--clip_text_losses cosine` enables alignment between motion latents and CLIP text features, which is important if you want to do text-to-motion generation later.
- It is recommended to always pass `--folder` explicitly during training.

## Text-to-Motion Generation

Prepare a `prompts.txt` file with one prompt per line, for example:

```text
a person walks forward
a person sits down slowly
```

Then run:

```bash
python visualize/text2motion_humanml272.py \
  outputs/motionclip_hml272/checkpoint_0200.pth.tar \
  --input_file prompts.txt \
  --dataset_root /path/to/humanml3d_272 \
  --export_joints
```

The default output directory is `generated_humanml272/` next to the checkpoint. It contains:

- `sample_000.npy`: the generated normalized 272-dimensional motion features.
- `sample_000.txt`: the corresponding text prompt.
- `sample_000.joints.npy`: optional exported `22 x 3` joint trajectories.

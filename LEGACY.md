# Legacy Utilities

The current main workflow of this repository targets `HumanML3D272`. If that is your focus, start with:

- `train/train.py`
- `datasets/humanml3d272.py`
- `models/modeltype/motionclip.py`
- `visualize/text2motion_humanml272.py`

The following files are kept as older AMASS / BABEL / research utility scripts for reference only. They are not part of the current HumanML3D272 mainline workflow:

- `datasets/amass.py`
- `datasets/amass_parser.py`
- `train/duration_finetunning.py`
- `visualize/text2motion.py`
- `visualize/motion_editing.py`
- `visualize/motion_interpolation.py`
- `utils/action_classifier.py`
- `utils/demo.py`

These legacy scripts generally share one or more of the following characteristics:

- They depend on AMASS or BABEL-specific data organization.
- They use older experimental settings or hard-coded paths.
- They are not guaranteed to be fully compatible with the HumanML3D272 workflow.

If your goal is HumanML3D272 text-to-motion generation, you can safely ignore these legacy files.

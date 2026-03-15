import csv
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import torch

from parser.visualize import parser
import utils.fixseed  # noqa
from utils.get_model_and_data import get_model_and_data
from utils.legacy import warn_legacy_entrypoint
from utils.misc import load_model_wo_clip
from visualize.visualize import get_gpu_device, viz_clip_interp

plt.switch_backend('agg')


def main():
    warn_legacy_entrypoint("visualize/motion_interpolation.py")
    parameters, folder, checkpointname, epoch = parser()
    gpu_device = get_gpu_device()
    parameters["device"] = f"cuda:{gpu_device}"
    model, datasets = get_model_and_data(parameters, split='all')
    num_stops = 5

    print("Restore weights..")
    checkpointpath = os.path.join(folder, checkpointname)
    state_dict = torch.load(checkpointpath, map_location=parameters["device"])
    load_model_wo_clip(model, state_dict)

    assert os.path.isfile(parameters['input_file'])
    with open(parameters['input_file'], 'r') as fr:
        interp_csv = list(csv.DictReader(fr))
    viz_clip_interp(model, datasets, interp_csv, num_stops, epoch, parameters, folder=folder)


if __name__ == '__main__':
    main()

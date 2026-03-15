import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader

from parser.checkpoint import parser
from train.trainer import train
import utils.fixseed  # noqa
from utils.get_model_and_data import get_model_and_data
from utils.legacy import warn_legacy_entrypoint
from utils.misc import load_model_wo_clip
from utils.tensors import collate


def add_epochs(model, datasets, parameters, optimizer, origepoch):
    dataset = datasets["train"]
    train_iterator = DataLoader(
        dataset,
        batch_size=parameters["batch_size"],
        shuffle=True,
        num_workers=8,
        collate_fn=collate,
    )

    for epoch in range(1, parameters["num_epochs"] + 1):
        dict_loss = train(model, optimizer, train_iterator, model.device)

        for key in dict_loss.keys():
            dict_loss[key] /= len(train_iterator)

        print(f"Epoch {epoch}, train losses: {dict_loss}")

        if ((epoch % parameters["snapshot"]) == 0) or (epoch == parameters["num_epochs"]):
            checkpoint_path = os.path.join(
                parameters["folder"],
                f"retraincheckpoint_orig_{origepoch:04d}_added_{epoch:04d}.pth.tar",
            )
            print(f"Saving checkpoint {checkpoint_path}")
            torch.save(model.state_dict(), checkpoint_path)


def main():
    warn_legacy_entrypoint("train/duration_finetunning.py", "train/train.py")
    parameters, folder, checkpointname, epoch = parser()
    device = parameters["device"]

    model, datasets = get_model_and_data(parameters)
    datasets.pop("test")

    print("Restore weights..")
    checkpointpath = os.path.join(folder, checkpointname)
    state_dict = torch.load(checkpointpath, map_location=device)
    load_model_wo_clip(model, state_dict)

    optimizer = torch.optim.AdamW(model.parameters(), lr=parameters["lr"])

    print('Total params: %.2fM' % (sum(p.numel() for p in model.parameters()) / 1000000.0))
    print("Training model..")
    add_epochs(model, datasets, parameters, optimizer, epoch)


if __name__ == '__main__':
    main()

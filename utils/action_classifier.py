import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import clip
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from parser.visualize import parser
from utils.action_label_to_idx import action_label_to_idx
from utils.get_model_and_data import get_model_and_data
from utils.legacy import warn_legacy_entrypoint
from utils.misc import load_model_wo_clip
from utils.tensors import collate
from visualize.visualize import get_gpu_device


def main():
    warn_legacy_entrypoint("utils/action_classifier.py")
    parameters, folder, checkpointname, epoch = parser(checkpoint=True)
    gpu_device = get_gpu_device()
    parameters["device"] = f"cuda:{gpu_device}"
    data_split = 'vald'
    parameters['use_action_cat_as_text_labels'] = True
    parameters['only_60_classes'] = True

    model, datasets = get_model_and_data(parameters, split=data_split)
    dataset = datasets["train"]

    print("Restore weights..")
    checkpointpath = os.path.join(folder, checkpointname)
    state_dict = torch.load(checkpointpath, map_location=parameters["device"])
    load_model_wo_clip(model, state_dict)
    model.eval()

    iterator = DataLoader(
        dataset,
        batch_size=parameters["batch_size"],
        shuffle=False,
        num_workers=8,
        collate_fn=collate,
    )

    action_text_labels = list(action_label_to_idx.keys())
    action_text_labels.sort(key=lambda text: action_label_to_idx[text])

    texts = clip.tokenize(action_text_labels[:60]).to(model.device)
    classes_text_emb = model.clip_model.encode_text(texts).float()

    correct_preds_top_5, correct_preds_top_1 = 0, 0
    total_samples = 0
    with torch.no_grad():
        for _, batch in tqdm(enumerate(iterator), desc="Computing batch"):
            if isinstance(batch['x'], list):
                continue
            for key in batch.keys():
                if torch.is_tensor(batch[key]):
                    batch[key] = batch[key].to(parameters['device'])
            batch = model(batch)
            texts = clip.tokenize(batch['clip_text']).to(model.device)
            batch['clip_text_embed'] = model.clip_model.encode_text(texts).float()
            labels = [[action_label_to_idx[category] for category in categories] for categories in batch['all_categories']]
            classes_text_emb_norm = classes_text_emb / classes_text_emb.norm(dim=-1, keepdim=True)
            motion_features_norm = batch['z'] / batch['z'].norm(dim=-1, keepdim=True)
            similarity = (100.0 * motion_features_norm @ classes_text_emb_norm.t()).softmax(dim=-1)

            total_samples += similarity.shape[0]
            for sample_index in range(similarity.shape[0]):
                values, indices = similarity[sample_index].topk(5)
                if any(category_index in indices for category_index in labels[sample_index]):
                    correct_preds_top_5 += 1

                values = values[:1]
                indices = indices[:1]
                if any(category_index in indices for category_index in labels[sample_index]):
                    correct_preds_top_1 += 1

        print(f"Top-5 Acc. : {100 * correct_preds_top_5 / total_samples:.2f}%  ({correct_preds_top_5}/{total_samples})")
        print(f"Top-1 Acc. : {100 * correct_preds_top_1 / total_samples:.2f}%  ({correct_preds_top_1}/{total_samples})")


if __name__ == '__main__':
    main()

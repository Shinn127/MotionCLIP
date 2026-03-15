from copy import copy

from .humanml3d272 import HumanML3D272Dataset


def get_dataset(name="humanml3d272"):
    normalized = name.lower()
    if normalized == "amass":
        from .amass import AMASS

        return AMASS
    if normalized in {"humanml3d272", "humanml3d_272", "t2m_272"}:
        return HumanML3D272Dataset
    raise ValueError(f"Unknown dataset `{name}`. Available: ['amass', 'humanml3d272', 'humanml3d_272', 't2m_272']")


def get_datasets(parameters, clip_preprocess, split="train"):
    dataset_cls = get_dataset(parameters.get("dataset", "humanml3d272"))

    if split == "all":
        train = dataset_cls(split="train", clip_preprocess=clip_preprocess, **parameters)
        test = dataset_cls(split="val", clip_preprocess=clip_preprocess, **parameters)
        train.update_parameters(parameters)
        test.update_parameters(parameters)
        return {"train": train, "test": test}

    dataset = dataset_cls(split=split, clip_preprocess=clip_preprocess, **parameters)
    dataset.update_parameters(parameters)

    test = copy(dataset)
    if hasattr(test, "split"):
        test.split = "test"
    return {"train": dataset, "test": test}

from datasets.get_dataset import get_datasets
from models.get_model import get_model as get_gen_model
from .clip_loader import is_clip_available, load_clip

def get_model_and_data(parameters, split="train"):
    clip_model = None
    clip_preprocess = None
    clip_requested = bool(parameters.get("clip_training", "")) or any(
        len(parameters.get("clip_lambdas", {}).get(domain, {})) > 0 for domain in ("text", "image")
    )

    if clip_requested:
        if not is_clip_available():
            raise ImportError(
                "CLIP is required for MotionCLIP text/image alignment. "
                "Install it with `pip install git+https://github.com/openai/CLIP.git`."
            )
        clip_model_name = parameters.get("clip_model_name", "ViT-B/32")
        clip_model, clip_preprocess = load_clip(clip_model_name, device=parameters["device"], jit=False)

        for domain in parameters.get("clip_training", "").split("_"):
            if not domain:
                continue
            clip_num_layers = parameters.get("clip_layers", 12)
            if domain == "text":
                clip_model.initialize_parameters()
                clip_model.transformer.resblocks = clip_model.transformer.resblocks[:clip_num_layers]
            if domain == "image":
                clip_model.initialize_parameters()
                clip_model.visual.transformer = clip_model.transformer.resblocks[:clip_num_layers]

        if parameters.get("clip_training", "") == "":
            clip_model.eval()
            for parameter in clip_model.parameters():
                parameter.requires_grad = False

    datasets = get_datasets(parameters, clip_preprocess, split)
    parameters.setdefault("clip_dim", 512)
    if clip_model is not None:
        parameters["clip_dim"] = clip_model.ln_final.normalized_shape[0]
    model = get_gen_model(parameters, clip_model)
    return model, datasets

import os
import json

try:
    import yaml
except ImportError:
    yaml = None


def save_args(opt, folder):
    os.makedirs(folder, exist_ok=True)

    # Save as yaml
    optpath = os.path.join(folder, "opt.yaml")
    with open(optpath, 'w', encoding='utf-8') as opt_file:
        if yaml is not None:
            yaml.safe_dump(opt, opt_file, sort_keys=False)
        else:
            json.dump(opt, opt_file, indent=2, default=str)


def load_args(filename):
    with open(filename, "r", encoding='utf-8') as optfile:
        if yaml is not None:
            opt = yaml.load(optfile, Loader=yaml.Loader)
        else:
            opt = json.load(optfile)
    return opt


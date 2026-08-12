"""Safe NPZ serialization for test-network PyTorch state dictionaries."""

from pathlib import Path
import numpy as np


def save_npz(model, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{name.replace(".", "__"): value.detach().cpu().numpy()
                                for name, value in model.state_dict().items()})


def load_npz(model, path):
    import torch
    archive = np.load(path, allow_pickle=False); state = model.state_dict()
    for name, target in state.items():
        key = name.replace(".", "__")
        if key not in archive:
            # The original LeNet5 export used one underscore in NPZ keys.
            # Accept that safe, pickle-free representation while new exports
            # use the unambiguous double-underscore spelling.
            legacy_key = name.replace(".", "_")
            if legacy_key not in archive:
                raise ValueError(f"missing tensor {name} in {path}")
            key = legacy_key
        state[name] = torch.from_numpy(archive[key]).to(dtype=target.dtype)
    model.load_state_dict(state); return model

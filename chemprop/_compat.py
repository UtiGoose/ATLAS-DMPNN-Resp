
import functools

import torch

_PATCHED = "_chemprop_weights_only_patched"


def patch_torch_load() -> None:
    if getattr(torch.load, _PATCHED, False):
        return

    original = torch.load

    @functools.wraps(original)
    def load(*args, **kwargs):
        kwargs["weights_only"] = False
        return original(*args, **kwargs)

    setattr(load, _PATCHED, True)
    torch.load = load

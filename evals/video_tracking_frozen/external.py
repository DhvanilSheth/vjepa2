# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Scoring encoders that were not trained in this repository with the
tracking probe.

One is supported: LeVJEPA (Kuhn et al., 2026, arXiv 2608.27395), released on
Hugging Face as `galilai-group/LeVJEPA-1.5-Large` (ViT-L/16, CC BY-NC 4.0:
non-commercial use only).

WHY IT NEEDS CARE
-----------------
The model is not part of the `transformers` library.  Its repository ships two
Python files, and loading it means RUNNING them (`trust_remote_code=True`).
So this module:

  - loads from a folder on disk only, never from the network;
  - refuses the folder if its Python files import anything beyond a short
    allowlist, or call eval / exec / open / compile / __import__;
  - accepts weights only as `model.safetensors`, a format that cannot carry
    code (a pickle `.bin` can).

The check catches surprises; it is not a sandbox.  Code written to hide what
it does could pass it.  Read the files of any revision other than the one
below before running it.

The two files were read at revision 7479a97b2313ae8da4a1341f371e23d3b99f1f59
(2026-11-28): they define the model and nothing else.  Download that revision:

    huggingface-cli download galilai-group/LeVJEPA-1.5-Large \\
        --revision 7479a97b2313ae8da4a1341f371e23d3b99f1f59 --local-dir <folder>

WHAT THE MODEL GIVES
--------------------
Input [B, 3, T, H, W], ImageNet-normalised.  Output: one summary token, then
one token per 16 x 16 patch of EVERY frame (its tubelet size is 1), in (frame,
row, column) order.  Positions are rotary and come from the input's own size,
so other resolutions and clip lengths run; the model was trained at 224 px
and 16 frames, and how its features behave elsewhere is not known.

Only the summary token was trained directly.  What this probe reads, the patch
tokens, received no loss of their own.

WEIGHTS TRAINED HERE
--------------------
`load_levjepa(folder, weights=FILE)` loads the released model and then a file
that `app/rate_views/stage_d.py` saved: the model's weights after training
and, for an arm told the time, the embedding of the gap between frames.  The
encoder returned then takes the times of its frames (`takes_frame_times`),
as our own timed encoders do.  The file is read with `weights_only=True`.
"""

import ast
import os

import torch

ALLOWED_IMPORTS = ("math", "functools", "numpy", "torch", "transformers")
FORBIDDEN_CALLS = ("eval", "exec", "open", "compile", "__import__")
WEIGHTS_FILE = "model.safetensors"


class PatchTokens(torch.nn.Module):
    """Wraps a Hugging Face style video model as the probe's encoder:
    [B, 3, T, H, W] -> [B, T' * h * w, D], the leading summary tokens removed."""

    def __init__(self, model, n_summary_tokens=1):
        super().__init__()
        self.model = model
        self.n_summary_tokens = n_summary_tokens

    def forward(self, clip):
        return self.model(pixel_values=clip).last_hidden_state[:, self.n_summary_tokens :]


def check_remote_code(folder):
    """Raise ValueError unless every .py file in `folder` only defines a
    model: imports from ALLOWED_IMPORTS or from the folder itself, and none of
    FORBIDDEN_CALLS.  Returns the names of the files checked."""
    names = sorted(name for name in os.listdir(folder) if name.endswith(".py"))
    if not names:
        raise ValueError(f"{folder} holds no model code (.py files); is it the model's folder?")
    local = {name[:-3] for name in names}
    for name in names:
        with open(os.path.join(folder, name), "r") as f:
            tree = ast.parse(f.read(), filename=name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                # `from .x import y` (level > 0) stays inside the folder
                modules = [] if node.level else [node.module or ""]
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in FORBIDDEN_CALLS:
                    raise ValueError(f"{name}, line {node.lineno}: calls {node.func.id}()")
                continue
            else:
                continue
            for module in modules:
                root = module.split(".")[0]
                if root not in ALLOWED_IMPORTS and root not in local:
                    raise ValueError(
                        f"{name}, line {node.lineno}: imports {module!r}; a model definition "
                        f"needs only {ALLOWED_IMPORTS}"
                    )
    return names


def with_trained_weights(model, dim, patch_size, weights):
    """The encoder of a file `app/rate_views/stage_d.py` saved, around the
    released `model`: every weight of the file must be there and none other."""
    from app.rate_views.timed import TimedPatchTokens  # not needed to score a released model

    saved = torch.load(weights, map_location="cpu", weights_only=True)
    rotary = "frame_s" in saved["encoder"]  # an arm whose attention goes by seconds saves what counts as a frame
    narrow = saved["encoder"].get("in_layers.down.0")  # an arm that leaves the released weights has parts beside them
    in_layers = 0 if narrow is None else len(narrow)
    how = dict(timed=bool(saved["timed"]), rotary=rotary, in_layers=in_layers)
    encoder = TimedPatchTokens(model, dim, patch_size, **how)
    encoder.load_state_dict(saved["encoder"])
    return encoder


class ThroughMap(torch.nn.Module):
    """`encoder`'s tokens, each through `linear`.  The terms of stage D act on
    a linear map of the tokens and not on the tokens: this is the encoder as
    its loss saw it.  Times are passed on as they come."""

    def __init__(self, encoder, linear):
        super().__init__()
        self.encoder, self.linear = encoder, linear
        self.takes_frame_times = bool(getattr(encoder, "takes_frame_times", False))

    def forward(self, clip, **how):
        return self.linear(self.encoder(clip, **how))


def saved_map(weights):
    """The linear map of a file `app/rate_views/stage_d.py` saved (its head's
    `map`), as it was at that update."""
    head = torch.load(weights, map_location="cpu", weights_only=True).get("head") or {}
    if "map.weight" not in head or "map.bias" not in head:
        raise ValueError(f"{weights} holds no linear map (`head`: `map.weight`, `map.bias`)")
    weight = head["map.weight"]
    linear = torch.nn.Linear(weight.shape[1], weight.shape[0])
    linear.load_state_dict({"weight": weight, "bias": head["map.bias"]})
    return linear


def random_map(like, seed):
    """A map of the shape of `like` that no loss trained: its rows are drawn
    at random by `seed` and made orthonormal, and it adds nothing.  The
    control for what a narrower token does by itself."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    drawn, _ = torch.linalg.qr(torch.randn(like.in_features, like.out_features, generator=generator))
    linear = torch.nn.Linear(like.in_features, like.out_features)
    with torch.no_grad():
        linear.weight.copy_(drawn.T)
        linear.bias.zero_()
    return linear


def spectrum(linear):
    """The singular values of a map's matrix, largest first, and how evenly
    they are spread: the effective rank is exp of the entropy of their shares
    (the number of rows if all are equal, 1 if one carries everything)."""
    values = torch.linalg.svdvals(linear.weight.detach().double().cpu())
    share = values / values.sum()
    entropy = -(share * torch.log(share.clamp_min(1e-300))).sum()
    return {
        "singular_values": [float(value) for value in values],
        "effective_rank": float(torch.exp(entropy)),
        "under_a_hundredth_of_the_largest": int((values < 0.01 * values[0]).sum()),
    }


def load_levjepa(folder, weights=None):
    """(encoder for the probe, {"patch_size", "tubelet_size"}) from a
    downloaded LeVJEPA folder; with `weights`, as trained by stage D (see
    the module's text)."""
    if not os.path.isfile(os.path.join(folder, WEIGHTS_FILE)):
        raise ValueError(
            f"{folder} has no {WEIGHTS_FILE}; other weight formats can carry code and are refused"
        )
    check_remote_code(folder)
    from transformers import AutoModel  # not a dependency of the rest of the repo

    model = AutoModel.from_pretrained(
        folder, trust_remote_code=True, local_files_only=True, use_safetensors=True
    )
    geometry = {
        "patch_size": int(model.config.patch_size),
        "tubelet_size": int(model.config.tubelet_size),
    }
    if weights is not None:
        return with_trained_weights(model, int(model.config.embed_dim), geometry["patch_size"], weights), geometry
    return PatchTokens(model), geometry

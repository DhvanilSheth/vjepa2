# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""How large motion is in the raw tokens of saved weights, by update (M3 of V3_STRING/D11_DESIGN.md).

    python -m app.rate_views.motion --levjepa FOLDER --batch RUN/motion_batch.pt WEIGHTS [WEIGHTS ...]

Arm D11 asks two views to agree in the raw tokens.  They never agree wholly, since real things change speed, and what
is left of the term goes down if motion is made smaller in the tokens; the linear map behind which every other term
sits can make it larger again, so that nothing else speaks against it.  A run of D11 logs the size of motion at every
save.  This reads it from the weights of any run, D10's among them, with the examples and the scale of the run whose
`motion_batch.pt` is given, so that the two can be held against each other at the same update.  16 examples of two
frames: a processor will do.  Nothing is trained and nothing is written."""

import argparse
import os

import torch

from app.rate_views import kept, stage_d, video


def sizes(encoder, batch, spread, paths, device, say=print):
    """[(path, update, size, size over the spread of the tokens now)] of saved weights read into `encoder`."""
    views = video.views({key: value.to(device) for key, value in batch.items()})
    patches = (views[0].shape[-1] // encoder.patch_size) ** 2
    out = []
    for path in paths:
        state = torch.load(path, map_location=device, weights_only=True)
        if bool(state["timed"]) != bool(encoder.takes_frame_times):
            raise SystemExit(f"{path} is of an arm that is told no times")
        encoder.load_state_dict(state["encoder"])
        size, over = kept.motion_size(encoder, stage_d.tokens_of, views, spread.to(device), patches)
        out.append((path, int(state["update"]), size, over))
        first = out[0]
        say(
            f"{os.path.basename(os.path.dirname(os.path.abspath(path)))} update {out[-1][1]:5d}: size of motion "
            f"{size:.4f} ({size / first[2]:.2f} of the first given), over their spread {over:.4f} "
            f"({over / first[3]:.2f})"
        )
    return out


def main(argv=None, say=print):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--levjepa", help="folder of the released model the runs began from")
    source.add_argument("--toy", action="store_true", help="the small model of stage D's own --toy")
    parser.add_argument("--batch", required=True, help="the `motion_batch.pt` in the folder of a run of D11")
    parser.add_argument("weights", nargs="+", help="`weights_<update>.pt` files; the first is what the others are of")
    args = parser.parse_args(argv)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    its = torch.load(args.batch, map_location="cpu", weights_only=True)
    args.size = int(its["batch"]["frames"].shape[-1])
    encoder, _, _ = stage_d.build_encoder(args, stage_d.ARMS["D11"], device, say)
    return sizes(encoder, its["batch"], its["spread"], args.weights, device, say)


if __name__ == "__main__":
    main()

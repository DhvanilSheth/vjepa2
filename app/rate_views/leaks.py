# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Where the step loses what the state knows: a trained S10 (or S11, S12), nothing of
it trained further, and the truth put in the place of one part at a time.

    python -m app.rate_views.leaks --runs <folder of the arms> --arm S10

A step is a small network that says the look of the anchor frame's patches a horizon
later.  Here it is trained anew, alone, on looks and velocities the frozen model gives,
so that what is put in is the one thing that differs:

  velocity   own       the model's, turned into patches a second by one matrix, two by
                       two, fitted to the truth on moves within a patch;
             true      the scene's own (a label: this is a reading, not a method); 0 at a
                       patch that is part object and part ground (7 in 100), as
                       everywhere in this world's labels;
             far true  own where the patch moved a patch at most between the two frames
                       the model saw, true where it moved further;
  given      look      the 32 numbers of the look;
             picture   the look and the pixels of the patch in the anchor frame;
  step       network   S10's: a network told the velocity times the horizon;
             carry     S11's: what a patch holds is moved to where it goes.

What is read is `reaches` of `whichway.py`: of the difference between two later scenes
that share the present one, that the model's own look of the later scene shows, how much
the step gives.  And `error`: the mean square its answer is off by on new scenes, over
that of saying that nothing changes.

`reaches` is also given by kind of patch at the later moment, in the scene or its twin:

  inside     what is there then was in the picture at the anchor, and no object is there;
  object     the same, and the object is on it: it has to take the place of what was;
  new        a quarter of it or more came from outside the picture or from behind the
             object, and nothing the model saw says what it is.

And `ceiling`: what one who moved the anchor frame's own pixels by the true velocity
would reach, saying the mean colour for what is new.  It is in pixels and `reaches` is a
share of what the look shows, and a little of what is new can be guessed from what is
beside it: it says about how much there is, and is no bound to the second decimal.

What each part costs hangs on the others, so each is read with the others named: own
against true with either step; look against picture with either velocity, `carry` alone
(the network makes nothing of the pixels); network against carry with either velocity.
Far true says how much of the velocity's cost is the patches that moved past a patch,
and the long training whether any of it is only a matter of time.  The network at the
rate the arms were trained with is the control: it should come to what the model's own
step does.

The look is the one the model's own step shaped, and it is held fixed, so this is not
what a model trained with the other step from the start would reach.

Writes `leaks_<scenes>_<updates>_<long updates>.json` beside each report, after every
case, with what it was run with.  One that is complete is not made again.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

from app.rate_views import arms, readings, split, toy, whichway, world

PATCH = 8
RATE, ARMS_RATE = 2e-3, 5e-4  # at the arms' own rate both steps are short of what they come to, `carry` more
CASES = (  # step, given, velocity, long training or not, learning rate
    ("carry", "look", "own", False, RATE),
    ("carry", "look", "far true", False, RATE),
    ("carry", "look", "true", False, RATE),
    ("carry", "picture", "own", False, RATE),
    ("carry", "picture", "true", False, RATE),
    ("network", "look", "own", False, RATE),
    ("network", "look", "true", False, RATE),
    ("network", "look", "own", False, ARMS_RATE),
    ("carry", "look", "own", True, RATE),
    ("network", "look", "own", True, RATE),
    ("carry", "look", "true", True, RATE),
)
UPDATES = (2500, 10000)  # the training, and the long one
SCENES = 40000
BATCH = 128


class Step(nn.Module):
    """(what a patch holds [B, P, given], velocity [B, P, 2] in patches a second, seconds [B]) -> [B, P, out]:
    how the look, the first `out` numbers of what it holds, will have changed.  No time or no motion: only fading."""

    def __init__(self, kind, given, out, grid):
        super().__init__()
        self.kind, self.out = kind, out
        self.fade = split.Fade(out, out)
        if kind == "carry":
            self.net = split.Carry(given, out, grid)
        else:
            self.net = toy.Predictor(given + 2, grid, width_out=out, told=False)

    def forward(self, x, velocity, seconds):
        move = velocity * seconds[:, None, None]
        if self.kind == "carry":
            moved = self.net(x, move) - self.net(x, 0.0 * move)
        else:
            moved = self.net(torch.cat([x, move], dim=2)) - self.net(torch.cat([x, 0.0 * move], dim=2))
        look = x[..., : self.out]
        return moved + self.fade(look, seconds) - self.fade(look, 0.0 * seconds)


@torch.no_grad()
def seen(model, scenes, gap, horizon, device):
    """What the frozen model and the scene give of the anchor frame at 0 and the frame `horizon` [n] later."""
    n = len(gap)
    zero = torch.zeros(n)
    frames = world.render(scenes, torch.stack([-gap, zero, horizon], dim=1)).to(device)
    told = torch.stack([-gap, zero], dim=1).to(device)
    look, m = model.state(frames[:, :, :2], told)
    later = model.look(model.features(frames[:, :, 2:], horizon[:, None].to(device)))
    velocity, _ = world.patch_labels(scenes, zero, PATCH)
    true = velocity.to(device) / PATCH
    return {
        "look": look, "later": later, "m": m, "own": model.velocity(m), "true": true,
        "far": true.norm(dim=2, keepdim=True) * gap.to(device)[:, None, None] > 1.0,
        "pixels": world.patches(frames[:, :, 1], PATCH), "horizon": horizon.to(device),
    }  # fmt: skip


def pool(model, n, flicker, device, seed, batch=500):
    """`seen` of `n` new scenes, gaps and horizons drawn as the arms draw them."""
    generator, out = torch.Generator(device="cpu").manual_seed(seed), []
    for start in range(0, n, batch):
        count = min(batch, n - start)
        scenes = world.draw_scenes(count, generator)
        gap = arms.log_uniform(count, *arms.GAPS, generator)
        horizon = arms.log_uniform(count, *arms.HORIZONS, generator)
        if flicker is not None:
            times = torch.stack([-gap, torch.zeros(count), horizon], dim=1)
            scenes = world.draw_flicker(scenes, times, *flicker, generator)
        out.append(seen(model, scenes, gap, horizon, device))
    return {key: torch.cat([part[key] for part in out]) for key in out[0]}


def axes(data):
    """[2, 2]: from the model's velocity to patches a second, fitted on the patches that move within a patch."""
    near = (data["true"].norm(dim=2) > 0) & ~data["far"][..., 0]
    own, true = data["own"][near].cpu().double(), data["true"][near].cpu().double()
    return torch.linalg.solve(own.T @ own, own.T @ true).float()


def explained(data, turn):
    """Of the true velocity's mean square, the part the model's own says: {"within a patch", "past a patch"}."""
    own, true, moving = data["own"].cpu() @ turn, data["true"].cpu(), (data["true"].norm(dim=2) > 0).cpu()
    far, out = data["far"][..., 0].cpu(), {}
    for name, some in (("within a patch", moving & ~far), ("past a patch", moving & far)):
        out[name] = float(1.0 - (own[some] - true[some]).square().sum() / true[some].square().sum())
    return out


def put_in(data, given, velocity, turn):
    """(what the step is given of the look or the picture, the velocity)."""
    own = data["own"] @ turn.to(data["own"].device)
    moves = {"own": own, "true": data["true"], "far true": torch.where(data["far"], data["true"], own)}[velocity]
    x = data["look"] if given == "look" else torch.cat([data["look"], data["pixels"]], dim=2)
    return x, moves


def fit(step, data, given, velocity, turn, updates, seed=0, lr=RATE):
    from app.rate_views import train

    x, moves = put_in(data, given, velocity, turn)
    change = data["later"] - data["look"]
    optimiser = torch.optim.AdamW(step.parameters(), lr=lr, weight_decay=0.05)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    step.train()
    for update in range(updates):
        for group in optimiser.param_groups:
            group["lr"] = train.learning_rate(update, updates, lr, int(0.05 * updates))
        pick = torch.randint(0, len(x), (BATCH,), generator=generator).to(x.device)
        missed = (step(x[pick], moves[pick], data["horizon"][pick]) - change[pick]).square().mean()
        optimiser.zero_grad(set_to_none=True)
        missed.backward()
        nn.utils.clip_grad_norm_(step.parameters(), 1.0)
        optimiser.step()
    return step.eval()


def said(step, data, given, velocity, turn, batch=200):
    """The change of the look the step gives, [n, P, W]."""
    x, moves = put_in(data, given, velocity, turn)
    with torch.no_grad():
        parts = zip(x.split(batch), moves.split(batch), data["horizon"].split(batch))
        return torch.cat([step(*part) for part in parts])


def error(change, data):
    """The mean square the answer is off by, over that of saying that nothing changes."""
    true = data["later"] - data["look"]
    return float((change - true).square().mean() / true.square().mean())


def known(scenes, seconds):
    """Of the pictures `seconds` later: ([n, H, W] pixels whose content was in the anchor frame, [n, H, W] those
    the object is on)."""
    n, size = len(scenes["radius"]), scenes["frame"]
    at = torch.arange(size) + 0.5
    down, across = torch.meshgrid(at, at, indexing="ij")

    def came_from(velocity):
        x, y = across - velocity[:, 0, None, None] * seconds, down - velocity[:, 1, None, None] * seconds
        return x, y, (x >= 0) & (x < size) & (y >= 0) & (y < size)

    x, y, ground = came_from(scenes["ground_velocity"])
    _, _, thing = came_from(scenes["object_velocity"])
    centre = scenes["centre"][:, :, None, None]
    apart = torch.sqrt((x - centre[:, 0]) ** 2 + (y - centre[:, 1]) ** 2)
    behind = scenes["has_object"][:, None, None] & (apart < scenes["radius"][:, None, None] + 0.5)
    on = world.coverage(scenes, torch.full((n,), seconds)) > 0.5
    return torch.where(on, thing, ground & ~behind), on


def judge(model, flicker, device, n_scenes=600, seed=readings.SCENES_SEED + 1):
    """{twin: [the two sides of `whichway`'s comparison, a horizon at a time]}: what every step is read on."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    scenes = world.draw_scenes(n_scenes, generator)
    gap = torch.full((n_scenes,), whichway.FROM / readings.FPS)
    if flicker is not None:
        times = torch.tensor([-whichway.FROM / readings.FPS, 0.0, *whichway.HORIZONS]).expand(n_scenes, -1)
        scenes = world.draw_flicker(scenes, times, *flicker, generator)
    twins = {"itself": scenes, **{name: whichway.TWINS[name](scenes) for name in ("reversed", "speed")}}
    plain = {key: value for key, value in scenes.items() if not key.startswith("flicker")}
    mean = world.render(plain, torch.zeros(n_scenes, 1))[:, :, 0].mean(dim=(2, 3), keepdim=True)
    found = {}
    for name, twin in twins.items():
        found[name] = []
        for seconds in whichway.HORIZONS:
            horizon = torch.full((n_scenes,), seconds)
            data = seen(model, twin, gap, horizon, device)
            shown = world.render(twin, horizon[:, None])[:, :, 0]
            clean = {key: value for key, value in twin.items() if not key.startswith("flicker")}
            was_there, on = known(twin, seconds)
            moved = torch.where(was_there[:, None], world.render(clean, horizon[:, None])[:, :, 0], mean)
            found[name].append(
                {
                    **data, "shown": world.patches(shown, PATCH).to(device), "moved": world.patches(moved, PATCH),
                    "new": 1.0 - world.patches(was_there[:, None].float(), PATCH).mean(dim=2),
                    "object": world.patches(on[:, None].float(), PATCH).amax(dim=2) > 0,
                }
            )  # fmt: skip
    return found


KINDS = ("inside", "object", "new")


def kinds(here, there):
    """{kind: [n, P]} of the patches of a scene and its twin at one later moment."""
    new = torch.maximum(here["new"], there["new"]) >= 0.25
    thing = here["object"] | there["object"]
    return {"inside": ~new & ~thing, "object": ~new & thing, "new": new}


def ceiling(found, twin):
    """What moving the anchor frame's own pixels by the truth would reach, in pixels; and {kind: share of the
    whole difference that is on patches of that kind}."""
    given = size = 0.0
    on = dict.fromkeys(KINDS, 0.0)
    for here, there in zip(found["itself"], found[twin]):
        truth = (here["shown"] - there["shown"]).cpu().double()
        given += float(((here["moved"] - there["moved"]).double() * truth).sum())
        size += float(truth.square().sum())
        for kind, some in kinds(here, there).items():
            on[kind] += float(truth[some].square().sum())
    return given / size, {kind: value / size for kind, value in on.items()}


def reaches(change, found, twin):
    """`whichway`'s: of the difference between the scene and its twin that the model's own later looks show, the
    share the step gives.  change(data) -> [n, P, W].  The look is turned into pixels by a readout fitted on other
    scenes at the anchor frame.  Returns (the share, {kind: the share on the patches of that kind})."""
    one = found["itself"][0]
    half = torch.arange(len(one["look"]), device=one["look"].device) % 2 == 0
    maps = {}
    for held in (True, False):
        rows = half != held
        maps[held] = whichway.readout(one["look"][rows].flatten(0, 1).cpu(), one["pixels"][rows].flatten(0, 1).cpu())
    follows, could = (dict.fromkeys(("all", *KINDS), 0.0) for _ in range(2))
    for here, there in zip(found["itself"], found[twin]):
        truth = (here["shown"] - there["shown"]).cpu().double()
        given = (change(here) - change(there)).cpu().double()
        own = (here["later"] - there["later"]).cpu().double()
        of_kind = {"all": torch.ones(truth.shape[:2], dtype=torch.bool), **kinds(here, there)}
        for held in (True, False):
            rows = (half == held).cpu()
            for total, said_here in ((follows, given), (could, own)):
                product = ((said_here[rows] @ maps[held]) * truth[rows]).sum(dim=2)
                for kind, some in of_kind.items():
                    total[kind] += float(product[some[rows]].sum())
    share = {kind: follows[kind] / could[kind] if could[kind] > 0 else float("nan") for kind in follows}
    return share.pop("all"), share


def read(model, flicker, device, updates=UPDATES, n_scenes=SCENES, cases=CASES, log=None, keep=None):
    """The whole reading; `keep`, if given, is called with it after every case."""
    model.eval()
    began, log, keep = time.time(), log or (lambda line: None), keep or (lambda found: None)
    data = pool(model, n_scenes, flicker, device, readings.SCENES_SEED + 3)
    new = pool(model, 1000, flicker, device, readings.SCENES_SEED + 4)
    found, turn = judge(model, flicker, device), axes(data)
    log(f"  {n_scenes} scenes seen by the frozen model, {time.time() - began:.0f} s")
    width, grid = data["look"].shape[2], model.encoder.grid

    def about(change):
        both = {twin: reaches(change, found, twin) for twin in ("reversed", "speed")}
        by_kind = {twin: kind for twin, (_, kind) in both.items()}
        shares = {twin: value for twin, (value, _) in both.items()}
        return {"error": error(change(new), new), **shares, "kinds": by_kind}

    def its_own(data):
        """The step the model was trained with, on its own state."""
        with torch.no_grad():
            parts = zip(data["look"].split(200), data["m"].split(200), data["horizon"].split(200))
            return torch.cat([model.step(a, m, h)[0] - a for a, m, h in parts])

    out = {"scenes": n_scenes, "updates": list(updates), "batch": BATCH, "complete": False}
    out.update({"axes": turn.tolist(), "velocity explained": explained(new, turn), "ceiling": {}, "cases": []})
    says = "  ".join(f"{name} {part:.2f}" for name, part in out["velocity explained"].items())
    log(f"  of the true velocity its own says: {says}")
    for twin in ("reversed", "speed"):
        most, on = ceiling(found, twin)
        out["ceiling"][twin] = {"reaches": most, "difference on": on}
        where = "  ".join(f"{kind} {share:.0%}" for kind, share in on.items())
        log(f"  the most that can be reached, {twin}: {most:.2f}; the difference is on {where}")
    out["as trained"] = about(its_own)
    log(f"  as trained: {format_case(out['as trained'])}")
    keep(out)
    for kind, given, velocity, long, rate in cases:
        torch.manual_seed(0)
        step = Step(kind, width + (3 * PATCH * PATCH if given == "picture" else 0), width, grid).to(device)
        fit(step, data, given, velocity, turn, updates[int(long)], lr=rate)
        entry = about(lambda part: said(step, part, given, velocity, turn))
        about_it = {"step": kind, "given": given, "velocity": velocity, "updates": updates[int(long)], "rate": rate}
        out["cases"].append({**about_it, **entry})
        keep(out)
        log(
            f"  {kind:<8} {given:<8} {velocity:<9} {updates[int(long)]:>6} at {rate:g}: {format_case(entry)}  "
            f"{time.time() - began:.0f} s"
        )
    out["complete"] = True
    keep(out)
    return out


def format_case(entry):
    by_kind = "  ".join(f"{kind} {entry['kinds']['reversed'][kind]:.2f}" for kind in KINDS)
    return (
        f"error {entry['error']:.3f}  reaches reversed {entry['reversed']:.3f}  speed {entry['speed']:.3f}"
        f"  (reversed, by patch: {by_kind})"
    )


def main(argv=None, log=None):
    from app.rate_views import train

    log = log or (lambda line: print(line, flush=True))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", action="append", required=True, help="a folder that holds folders of arms")
    parser.add_argument("--arm", action="append", required=True, help="read this arm; may be given again")
    parser.add_argument("--updates", type=int, nargs=2, default=list(UPDATES), help="the training, and the long one")
    parser.add_argument("--scenes", type=int, default=SCENES)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    failed = met = 0
    for runs in args.runs:
        for folder in sorted(path.parent for path in Path(runs).glob("*/model.pt")):
            try:
                model, report = train.saved_model(folder)
                if report["arm"] not in args.arm:
                    continue
                log(folder.name)
                met += 1
                path = folder / f"leaks_{args.scenes}_{args.updates[0]}_{args.updates[1]}.json"
                if path.exists() and json.loads(path.read_text())["complete"]:
                    log(f"  {path.name} is there and complete: not made again")
                    continue
                device = train.pick_device(args.device)
                flicker = report["arguments"].get("flicker")

                def keep(found, path=path):
                    path.write_text(json.dumps(train.without_nan(found), indent=1))

                read(model.to(device), flicker, device, tuple(args.updates), args.scenes, log=log, keep=keep)
            except Exception as error:  # one run that cannot be read must not lose the others
                failed += 1
                log(f"{folder.name}: FAILED, {type(error).__name__}: {error}")
    if met == 0:
        log(f"NOTHING READ: no saved run of {', '.join(args.arm)} in {', '.join(args.runs)}")
    log(f"=== LEAKS DONE, {met} runs, {failed} failed")
    return failed or int(met == 0)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)

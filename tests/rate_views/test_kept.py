# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Arm D11 (app/rate_views/kept.py and what stage_d.py and video.py do for it)."""

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from app.rate_views import kept, stage_d, terms, timed, video
from evals.video_tracking_frozen import external
from tests.rate_views.test_stage_d import arguments, generator, reading, small, wake

D11 = stage_d.ARMS["D11"]


def only(*changes):
    return dict(D11, changes=tuple(one for one in kept.CHANGES if one in changes))


def made(setting, length=4, n=6, seed=0, awake=False, uneven=None):
    """(encoder, head, batch, original) for a loss: the parts of a run before its first update."""
    encoder = small()
    original = copy.deepcopy(encoder).eval().requires_grad_(False)
    if awake:
        wake(encoder)
        with torch.no_grad():  # and no longer the model it began as
            for p in encoder.model.parameters():
                p.add_(0.05 * torch.randn(p.shape, generator=generator(5)))
    torch.manual_seed(1)
    head = stage_d.build_head(32, 8, 16, 64, 8, setting, small=True)
    uneven = "gaps" in setting["changes"] if uneven is None else uneven
    batch = video.rendered(n, generator(seed), length=length, uneven=uneven)
    if hasattr(head, "spread"):
        head.spread.copy_(0.5 + torch.rand(32, generator=generator(3)))
    return encoder, head, batch, original


def loss(setting, encoder, head, batch, original=None, seed=7, still=False):
    return stage_d.loss_parts(encoder, head, batch, 64, setting, seed, weighed_as=8, still=still, original=original)


class TheGaps(unittest.TestCase):
    def test_every_gap_is_drawn_by_itself(self):
        rng = np.random.default_rng(0)
        last, older = [], []
        for length in (2, 3, 8):
            for _ in range(800):
                picked = video.pick(900, 30.0, rng, length=length, uneven=True)
                view, (reference, s, later) = picked["frames"][: length - 1], picked["frames"][length - 1 :]
                frames = np.array([*view, s])
                gaps = np.diff(frames)
                self.assertTrue((gaps >= 1).all() and frames[0] >= 0 and later < 900 and later > s)
                np.testing.assert_allclose(picked["times"], (frames - s) / 30.0, atol=1e-9)
                self.assertAlmostEqual(picked["gap_s"], gaps[-1] / 30.0)
                self.assertEqual(s - reference, 4)  # 1 / 7.5 s
                last.append(gaps[-1])
                older += list(gaps[:-1])
        self.assertEqual((min(last), max(last)), (1, 15))
        self.assertEqual((min(older), max(older)), (1, 30))
        for drawn, high in ((last, 0.5), (older, 1.0)):  # evenly in octaves: as many under the middle one as over it
            middle = math.sqrt(high / 24) * 30
            self.assertAlmostEqual(np.mean(np.array(drawn) < middle), 0.5, delta=0.12)
        self.assertIsNone(video.pick(9, 30.0, np.random.default_rng(1), length=8, uneven=True))
        with self.assertRaises(ValueError):
            video.pick(900, 30.0, rng, horizon="steps", uneven=True)

    def test_even_views_are_drawn_as_they_were(self):
        for length in (2, 5):
            picked = video.pick(400, 24.0, np.random.default_rng(3), length=length)
            rng = np.random.default_rng(3)
            k = video.whole_frames(video.log_uniform(*video.GAPS_S, rng), 24.0)
            h = video.whole_frames(video.log_uniform(*video.HORIZONS_S, rng), 24.0)
            s = int(rng.integers(max((length - 1) * k, 3), 400 - h))
            self.assertEqual(picked["frames"], [s - i * k for i in range(length - 1, 0, -1)] + [s - 3, s, s + h])
            self.assertNotIn("times", picked)

    def test_the_encoder_is_told_the_times_there_were(self):
        drawn_at, real = [], video.world.render
        with mock.patch.object(video.world, "render", lambda s, t, *a: drawn_at.append(t.clone()) or real(s, t, *a)):
            batch = video.rendered(5, generator(), length=4, uneven=True)
        self.assertTrue(torch.equal(drawn_at[0][:, :3], batch["times"][:, :3]))  # and they are when it was seen
        drawn, times, _, reference_times, _ = video.views(batch)
        self.assertTrue(torch.equal(times, batch["times"]))
        self.assertTrue((times[:, 1:] > times[:, :-1]).all() and (times[:, -1] == 0).all())
        self.assertGreater((times[:, 1:] - times[:, :-1]).std(dim=1).max(), 0.01)
        self.assertEqual(drawn.shape[2], 4)
        even = video.rendered(5, generator(), length=4)
        _, times, *_ = video.views(even)
        torch.testing.assert_close(times, even["gap_s"][:, None] * torch.tensor([-3.0, -2.0, -1.0, 0.0]))

        def opened(path):
            return 500, 25.0, lambda indices: np.zeros((len(indices), 40, 60, 3), dtype=np.uint8)

        for uneven in (True, False):
            data = video.VideoMoments(["a", "b"], 32, open_video=opened, uneven=uneven)
            self.assertEqual("times" in data[1, 6], uneven)


class TheCovers(unittest.TestCase):
    def test_what_is_covered(self):
        times = torch.stack([video.rendered(1, generator(i), length=8, uneven=True)["times"][0] for i in range(400)])
        covered, begins = kept.covers(times, 14, seed=5)
        some = covered.flatten(1).any(dim=1)
        self.assertAlmostEqual(float(some.float().mean()), 0.5, delta=0.08)
        self.assertTrue((begins[~some] == 8).all())
        self.assertEqual(set(begins[some].tolist()), {6, 7})
        hidden = -times[torch.arange(400), begins.clamp(max=7) - 1][some]  # since the last clear frame
        self.assertLessEqual(float(hidden.max()), kept.HIDDEN_S + 1e-6)
        area = covered[some].float().mean(dim=(1, 2))
        self.assertTrue(0.22 < float(area.min()) and float(area.max()) < 0.43)
        for block in covered[some][:40]:  # a whole rectangle
            rows, columns = block.any(dim=1).nonzero()[:, 0], block.any(dim=0).nonzero()[:, 0]
            self.assertTrue(block[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1].all())
        for edge in (1, 2):  # anywhere in the picture
            self.assertGreater(len({int(block.any(dim=edge - 1).nonzero()[0]) for block in covered[some]}), 5)
        # two covered frames leave two clear; a view of two has one covered as often as the others
        for length, first in ((2, {1}), (3, {2}), (4, {2, 3})):
            covered, begins = kept.covers(times[:, -length:] * 0.1, 14, seed=5)
            some = covered.flatten(1).any(dim=1)
            self.assertEqual(set(begins[some].tolist()), first)
            self.assertAlmostEqual(float(some.float().mean()), 0.5, delta=0.08)
        same, other = kept.covers(times, 14, seed=5)[0], kept.covers(times, 14, seed=6)[0]
        self.assertTrue(torch.equal(same, kept.covers(times, 14, seed=5)[0]) and not torch.equal(same, other))

    def test_the_pixels_of_the_block_are_grey_in_the_last_frames_alone(self):
        clip = 1.0 + torch.rand(2, 3, 5, 32, 32)
        covered = torch.zeros(2, 4, 4, dtype=torch.bool)
        covered[0, 1:3, 2:4] = True
        out = kept.cover(clip, covered, torch.tensor([3, 5]), 8)
        grey = torch.zeros_like(clip, dtype=torch.bool)
        grey[0, :, 3:, 8:24, 16:32] = True
        self.assertTrue(torch.equal(out == 0, grey) and torch.equal(out[~grey], clip[~grey]))
        near = kept.beside(covered)
        self.assertTrue(near[0, 0:4, 1:4].all() and not near[0, :, 0].any() and not near[1].any())


class TheWeights(unittest.TestCase):
    def test_a_patch_counts_by_its_change_in_the_reference_view(self):
        reference = torch.zeros(2, 3, 2, 32, 32)
        reference[0, :, 1, :8, :8] = 0.4
        weight = kept.by_change(reference, 8)
        torch.testing.assert_close(weight.mean(dim=1), torch.ones(2))
        self.assertTrue(torch.equal(weight[1], torch.ones(16)))  # a still picture: all alike
        change = torch.full((16,), 0.05)
        change[0] = 0.45
        expected = (change / change.mean()).clamp(0.25, 4.0)
        torch.testing.assert_close(weight[0], expected / expected.mean())
        self.assertGreater(float((change / change.mean())[0]), 5.9)  # over the limit

    def test_the_mean_is_that_of_the_weights(self):
        a, b, weight = torch.randn(2, 3, 4), torch.randn(2, 3, 4), torch.tensor([[1.0, 0.0, 2.0], [0.0, 0.0, 3.0]])
        each = (a - b).square().mean(dim=2)
        expected = (each[0, 0] + 2 * each[0, 2] + 3 * each[1, 2]) / 6
        torch.testing.assert_close(kept.apart(a, b, weight), expected)
        torch.testing.assert_close(kept.apart(a, b), each.mean())
        self.assertEqual(float(kept.apart(a, b, torch.zeros(2, 3))), 0.0)

    def test_no_number_is_blown_up(self):
        tokens = torch.randn(50, 20, 5, generator=generator()) * torch.tensor([1.0, 2.0, 1e-4, 1.0, 1.0])
        spread = kept.spread_of(tokens)
        torch.testing.assert_close(spread[:2], tokens.reshape(-1, 5).std(dim=0)[:2])
        middle = float(tokens.reshape(-1, 5).std(dim=0).median())
        self.assertAlmostEqual(float(spread[2]), 0.5 * middle, places=6)


class TheTerms(unittest.TestCase):
    def test_every_part_is_what_it_says(self):
        """All of it again from the encoder's own tokens, step by step."""
        encoder, head, batch, original = made(D11, awake=True)
        parts = loss(D11, encoder, head, batch, original)
        drawn, times, reference, reference_times, later = video.views(batch)
        covered, begins = kept.covers(times, 8, 7)
        self.assertTrue(covered.any())
        shown = drawn.clone()
        for i in range(len(drawn)):
            for row, column in covered[i].nonzero().tolist():
                shown[i, :, begins[i] :, 8 * row : 8 * row + 8, 8 * column : 8 * column + 8] = 0.0
        a, b = encoder(shown, times)[:, -64:], encoder(reference, reference_times)[:, -64:]
        lone = stage_d.tokens_of(encoder, later)
        weight = kept.by_change(reference, 8)
        weight[kept.beside(covered).flatten(1)] = 0.0
        mapped = head.map(a), head.map(b)

        def agreement(x, y):
            return ((x - y).square().mean(dim=2) * weight).sum() / weight.sum()

        close = torch.testing.assert_close
        close(parts["rate"], agreement(*mapped))
        close(parts["tokens"], agreement(a / head.spread, b / head.spread))
        where = covered.flatten(1)
        close(parts["fill"], ((a - b) / head.spread)[where].square().mean())  # no network between
        close(parts["looks"], ((lone - original.model(pixel_values=later).last_hidden_state[:, 1:]) / head.spread)
              .square().mean())  # fmt: skip
        clear = ~where  # nothing is foretold for a covered patch
        close(parts["prediction"], (head.predictor(mapped[0], batch["told"]) - head.map(lone))[clear].square().mean())
        changed = head.difference_encoder(reference[:, :, -1], later[:, :, 0])  # the clear anchor frame
        foretold = head.difference_predictor(mapped[0], batch["told"])
        close(parts["difference"], (foretold - changed)[clear].square().mean())
        asked = ~kept.beside(covered).flatten(1)
        close(parts["rate_plain"], (mapped[0] - mapped[1])[asked].square().mean())
        views = [*mapped, head.map(lone)]
        expected = 0.1 * 8 * sum(terms.token_regulariser(v, 7 + 100 * i) for i, v in enumerate(views)) / 3
        close(parts["regulariser"], expected)
        apart = torch.where(kept.beside(covered).flatten(1)[:, :, None], 0.0, mapped[0] - mapped[1])
        close(parts["rate_frame_mean"] + parts["rate_rest"], apart.square().mean())

    def test_still_clips(self):
        encoder, head, batch, original = made(D11, awake=True)
        parts = loss(D11, encoder, head, batch, original, still=True)
        self.assertEqual(set(parts), {"rate", "tokens", "looks", "regulariser", "rate_frame_mean", "rate_rest"})
        _, times, reference, reference_times, _ = video.views(batch)
        frame = reference[:, :, -1:]
        a = encoder(frame.expand(-1, -1, 4, -1, -1), times)[:, -64:] / head.spread
        b = encoder(frame.expand(-1, -1, 2, -1, -1), reference_times)[:, -64:] / head.spread
        lone = stage_d.tokens_of(encoder, frame) / head.spread
        once = original.model(pixel_values=frame).last_hidden_state[:, -64:] / head.spread
        twice = original.model(pixel_values=frame.expand(-1, -1, 2, -1, -1)).last_hidden_state[:, -64:] / head.spread
        close = torch.testing.assert_close
        close(parts["tokens"], (a - b).square().mean())
        close(parts["looks"], sum((x - y).square().mean() for x, y in ((lone, once), (a, twice), (b, twice))) / 3)
        self.assertGreater(float((once - twice).square().mean()), 1e-6)  # nothing moved is not nothing known

    def test_without_a_copy_only_still_clips_are_held(self):
        encoder, head, batch, _ = made(D11, awake=True)
        self.assertNotIn("looks", loss(D11, encoder, head, batch, None))
        parts = loss(D11, encoder, head, batch, None, still=True)
        torch.testing.assert_close(parts["looks"], parts["tokens"])  # the same distance, and one side of it fixed

    def test_what_is_held_to_is_not_moved(self):
        """What the clear view shows behind a block, the frozen copy, and the run's own answer in a still clip."""
        for still, original_, name, fixed in ((False, True, "fill", 1), (True, False, "looks", 1)):
            encoder, head, batch, original = made(D11, awake=True)
            seen, real = [], stage_d.tokens_of

            def tokens_of(*args, **how):
                out = real(*args, **how)
                out.retain_grad()
                seen.append(out)
                return out

            with mock.patch.object(stage_d, "tokens_of", tokens_of):
                parts = loss(D11, encoder, head, batch, original if original_ else None, still=still)
            parts[name].backward()
            self.assertGreater(float(seen[0].grad.abs().sum()), 0.0)  # the drawn view
            self.assertIsNone(seen[fixed].grad)  # the reference view
        encoder, head, batch, original = made(D11, awake=True)
        sum(loss(D11, encoder, head, batch, original, still=s)["looks"] for s in (True, False)).backward()
        self.assertTrue(all(p.grad is None for p in original.parameters()))

    def test_at_the_start_pictures_look_as_they_do(self):
        encoder, head, batch, original = made(D11)
        self.assertEqual(float(loss(D11, encoder, head, batch, original)["looks"]), 0.0)
        two = made(D11, length=2)[2]  # the frame twice in both views, at other gaps
        parts = loss(D11, encoder, head, two, original, still=True)
        self.assertLess(float(parts["looks"]), 1e-10)
        self.assertLess(float(parts["tokens"]), 1e-10)

    def test_each_change_by_itself(self):
        d10 = {"rate", "prediction", "regulariser", "rate_frame_mean", "rate_rest", "difference",
               "difference_regulariser"}  # fmt: skip
        for change, more in (("tokens", {"tokens"}), ("covers", {"fill", "rate_plain"}), ("looks", {"looks"}),
                             ("moving", {"rate_plain"}), ("gaps", set())):  # fmt: skip
            setting = only(change)
            encoder, head, batch, original = made(setting, awake=True)
            parts = loss(setting, encoder, head, batch, original if change == "looks" else None)
            self.assertEqual(set(parts), d10 | more, change)
            # beside what is new, a run without covers and weights has D10's own terms
            if change in ("tokens", "looks", "gaps"):
                was = loss(dict(D11, changes=()), encoder, head, batch)
                for name in d10:
                    torch.testing.assert_close(parts[name], was[name], msg=f"{change} {name}")
            self.assertEqual(hasattr(head, "spread"), change in ("tokens", "covers", "looks"))

    def test_the_sum(self):
        encoder, head, batch, original = made(D11, awake=True)
        parts = {key: value.detach() for key, value in loss(D11, encoder, head, batch, original).items()}
        for update, ramp, late in ((0, 0.0, 0.0), (5, 0.5, 0.0), (8, 0.8, 0.2), (30, 1.0, 1.0)):
            self.assertAlmostEqual(terms.ramp(update, 10), ramp)
            total = stage_d.total_of(parts, D11, update, 10, freeze=6)
            self.assertAlmostEqual(terms.ramp(max(0, update - 6), 10), late)
            expected = (ramp * parts["rate"] + parts["prediction"] + parts["regulariser"] + parts["difference"]
                        + parts["difference_regulariser"] + 0.25 * late * parts["tokens"]
                        + 0.3 * late * parts["fill"] + 0.6 * parts["looks"])  # fmt: skip
            torch.testing.assert_close(total, expected)

    def test_how_hard_each_term_pulls(self):
        encoder, head, batch, original = made(D11, awake=True)
        args = SimpleNamespace(ramp=10, freeze=7)  # at 7 nothing of raw tokens has come in: read at full weight
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        parts = loss(D11, encoder, head, batch, original)
        got = stage_d.pulls(parts, D11, 7, args, encoder, scaler)
        self.assertEqual(set(got), {"rate", "prediction", "regulariser", "difference", "tokens", "fill", "looks"})
        self.assertTrue(all(p.grad is None for p in encoder.parameters()))  # nothing of it reaches the update
        weights = list(stage_d.timed.released_weights(encoder))
        for name, its in (("rate", 1.0), ("fill", 0.3), ("tokens", 0.25), ("prediction", 1.0), ("looks", 0.6)):
            grads = torch.autograd.grad(parts[name], weights, retain_graph=True, allow_unused=True)
            wanted = its * math.sqrt(sum(float(g.square().sum()) for g in grads if g is not None))
            self.assertAlmostEqual(got[name], wanted, places=5, msg=name)

    def test_the_size_of_motion(self):
        encoder, _, batch, _ = made(D11, n=8, awake=True)
        views, spread = video.views(batch), torch.ones(32)
        size, over = kept.motion_size(encoder, stage_d.tokens_of, views, spread, 64)
        _, _, reference, times, _ = views
        with torch.no_grad():
            moved = encoder(reference, times)[:, -64:]
            stood = encoder(reference[:, :, -1:].expand_as(reference), times)[:, -64:]
        change = kept.by_change(reference, 8)
        most = change >= change.quantile(0.75, dim=1, keepdim=True)
        self.assertAlmostEqual(size, float((moved - stood).square().mean(dim=2)[most].mean()), places=6)
        self.assertAlmostEqual(over, size / float(moved[most].var(dim=0).mean()), places=5)
        half, _ = kept.motion_size(encoder, stage_d.tokens_of, views, 2 * spread, 64)
        self.assertAlmostEqual(half, size / 4, places=6)


class WhichBatches(unittest.TestCase):
    def test_one_in_six_is_still_the_first_never_and_the_second_always(self):
        self.assertEqual([kept.is_still(0, seed) for seed in range(30)], [False] * 30)
        self.assertEqual([kept.is_still(1, seed) for seed in range(30)], [True] * 30)
        still = [kept.is_still(update, 4 + update) for update in range(2, 6002)]
        self.assertAlmostEqual(np.mean(still), 1 / 6, delta=0.02)


class TheRunOfIt(unittest.TestCase):
    STEPS = dict(steps=10, save_every=5, keep_every=5, log_every=5, freeze=3, ramp=4)

    def go(self, folder, arm="D11", *more, **how):
        lines = []
        argv = arguments(folder, arm, **{**self.STEPS, **how}) + list(more)
        report = stage_d.main(argv, log=lines.append, read=lambda path, update: reading(0.8))
        return report, lines, next(Path(folder).glob(f"toy-{arm}-*/weights_000010.pt"))

    def weights(self, path):
        state = torch.load(path, weights_only=True)
        return {f"{part} {name}": value for part in ("encoder", "head") for name, value in state[part].items()}

    def test_with_every_change_left_out_it_is_d10(self):
        with tempfile.TemporaryDirectory() as folder:
            old, _, path = self.go(folder, "D10")
            new, _, other = self.go(folder, "D11", "--without", *kept.CHANGES)
            self.assertEqual(other.parent.name, "toy-D11-seed0-without-tokens-gaps-covers-looks-moving")
            a, b = self.weights(path), self.weights(other)
        self.assertEqual(sorted(a), sorted(b))
        self.assertTrue(all(torch.equal(a[key], b[key]) for key in a))
        for x, y in zip(old["loss"], new["loss"]):
            self.assertEqual(*({k: v for k, v in row.items() if "seconds" not in k} for row in (x, y)))

    def test_d12_is_d11_with_nothing_asked_of_the_two_views_together(self):
        d12 = stage_d.setting_of(SimpleNamespace(arm="D12", without=None))
        d11 = stage_d.setting_of(SimpleNamespace(arm="D11", without=["tokens", "covers"]))
        encoder, head, batch, original = made(d12, awake=True)
        self.assertEqual({**d12, "rate": 1.0, "changes": (*d12["changes"], "moving")}, d11)
        self.assertEqual(d12["changes"], ("gaps", "looks"))
        ours, its = (loss(setting, encoder, head, batch, original) for setting in (d12, d11))
        self.assertGreater(float(its["rate"].detach()), 0.01)
        for name in set(ours) - {"rate"}:
            self.assertTrue(torch.equal(ours[name], its[name]), name)
        self.assertAlmostEqual(float(ours["rate"].detach()), float(its["rate_plain"]), places=5)  # read, for the log
        for update in (0, 5, 5000):
            less = stage_d.total_of(its, d11, update, 1000) - stage_d.total_of(ours, d12, update, 1000)
            self.assertAlmostEqual(float(less), terms.ramp(update, 1000) * float(its["rate"]), places=4)
        alone = {name: torch.zeros_like(value) for name, value in ours.items()}
        only = stage_d.total_of({**alone, "rate": ours["rate"]}, d12, 5000, 1000)
        self.assertEqual(float(only), 0.0)
        with tempfile.TemporaryDirectory() as folder:
            report, lines, path = self.go(folder, "D12")
            self.assertEqual(path.parent.name, "toy-D12-seed0")
        self.assertNotIn("tokens", report["loss"][-1])
        self.assertIn("without any agreement", " ".join(lines))

    def test_d13_follows_the_released_model_and_sees_nothing_of_what_comes(self):
        d13 = stage_d.setting_of(SimpleNamespace(arm="D13", without=None))
        self.assertEqual(d13["changes"], ("gaps", "looks", "moving"))
        self.assertNotIn("difference", d13)
        for still in (False, True):
            encoder, head, batch, original = made(d13, awake=True)
            parts = loss(d13, encoder, head, batch, original, still=still)
            drawn, times, reference, _, later = video.views(batch)
            if still:
                drawn, reference, later = kept.stood_still(drawn, reference, later)
            own = encoder(drawn, times)[:, -64:] / head.spread
            wanted = original(reference, torch.zeros(6, 2))[:, -64:] / head.spread  # its clock was never trained
            weight = None if still else kept.by_change(reference, 8)
            self.assertAlmostEqual(float(parts["rate"].detach()), float(kept.apart(own, wanted, weight)), places=4)
            self.assertGreater(float(parts["rate"].detach()), 0.01)
            once, theirs = (one(later, torch.zeros(6, 1)) / head.spread for one in (encoder, original))
            alike = kept.apart(once, theirs)
            self.assertAlmostEqual(float(parts["looks"].detach()), float(alike), places=4)
            self.assertEqual("prediction" in parts, not still)
            total = stage_d.total_of(parts, d13, 5000, 1000)
            both = float(parts["rate"].detach()) + kept.LOOKS_WEIGHT * float(parts["looks"].detach())
            self.assertAlmostEqual(float(total.detach()), both, places=4)
            total.backward()
            self.assertTrue(all(p.grad is None for p in original.parameters()))
            self.assertTrue(all(p.grad is None or not p.grad.any() for p in head.parameters()))
            self.assertGreater(float(encoder.gap.net[-1].weight.grad.abs().max()), 0)
        # what comes after the anchor frame is asked of single pictures alone
        encoder, head, batch, original = made(d13, awake=True)
        before = loss(d13, encoder, head, batch, original)
        batch["frames"][:, -1] = torch.randn_like(batch["frames"][:, -1])
        after = loss(d13, encoder, head, batch, original)
        self.assertEqual(float(before["rate"].detach()), float(after["rate"].detach()))
        self.assertNotEqual(float(before["looks"].detach()), float(after["looks"].detach()))
        with self.assertRaisesRegex(ValueError, "needs the released model"):
            loss(d13, encoder, head, batch, None)

    def test_d13_asks_nothing_of_the_released_model_shown_its_own_frame_step(self):
        d13 = stage_d.setting_of(SimpleNamespace(arm="D13", without=None))
        encoder, head, batch, original = made(d13, length=2, uneven=False)
        batch["frames"][:, 0] = batch["frames"][:, 1]  # the drawn view is the reference view
        parts = loss(d13, encoder, head, batch, original)
        self.assertLess(float(parts["rate"].detach()), 1e-10)
        self.assertLess(float(parts["looks"].detach()), 1e-10)

    def test_how_d13_is_begun_and_what_it_refuses(self):
        begun, real = [], stage_d.train

        def train(args, *more, **how):
            begun.append((args.freeze, args.ramp))
            return real(args, *more, **how)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(stage_d, "train", train):
            for arm, name in (("D13", "a"), ("D12", "b")):
                argv = arguments(str(Path(folder) / name), arm, steps=4, save_every=2, keep_every=2, log_every=2)
                at = [i for i, one in enumerate(argv) if one in ("--freeze", "--ramp")]
                argv = [one for i, one in enumerate(argv) if i not in at and i - 1 not in at]
                stage_d.main(argv, log=lambda line: None, read=lambda path, update: reading(0.8))
            _, _, path = self.go(str(Path(folder) / "c"), "D13", "--without", "looks")
            self.assertEqual(path.parent.name, "toy-D13-seed0-without-looks")
            with self.assertRaisesRegex(SystemExit, "follows the released model"):
                self.go(str(Path(folder) / "d"), "D13", "--looks", "own")
        self.assertEqual(begun[:2], [(0, 0), (stage_d.FREEZE, stage_d.RAMP)])

    def test_d14_is_d13_and_its_attention_goes_by_seconds(self):
        self.assertEqual(stage_d.ARMS["D14"], {**stage_d.ARMS["D13"], "rotary": True})
        with tempfile.TemporaryDirectory() as folder:
            report, lines, path = self.go(folder, "D14")
            self.assertEqual(path.parent.name, "toy-D14-seed0")
            saved = torch.load(path, weights_only=True)["encoder"]
            _, _, other = self.go(folder, "D13")
            self.assertNotIn("frame_s", torch.load(other, weights_only=True)["encoder"])
            model = timed.SmallReleased(dim=64, patch=8, rotary=True)
            back = external.with_trained_weights(model, 64, 8, str(path)).eval()  # as every evaluation loads it
            self.assertTrue(back.rotary)
            self.assertAlmostEqual(float(saved["frame_s"]), 0.125)
            with self.assertRaisesRegex(RuntimeError, "frame_s"):  # code that knows nothing of it does not score it
                timed.TimedPatchTokens(timed.SmallReleased(dim=64, patch=8, rotary=True), 64, 8).load_state_dict(saved)
        clip, near = torch.randn(2, 3, 2, 32, 32, generator=generator(1)), torch.tensor([[0.0, 1 / 24]] * 2)
        with torch.no_grad():
            self.assertFalse(torch.equal(back(clip, near), back(clip, 3 * near)))
        self.assertIn("0.00e+00 at most before training", " ".join(lines))

    def test_the_loss_of_d14_tells_the_attention_the_times_drawn_and_the_teacher_none(self):
        d14 = stage_d.setting_of(SimpleNamespace(arm="D14", without=None))
        torch.manual_seed(0)
        encoder = timed.TimedPatchTokens(timed.SmallReleased(dim=32, patch=8, rotary=True), 32, 8, rotary=True)
        original = copy.deepcopy(encoder).eval().requires_grad_(False)
        head = stage_d.build_head(32, 8, 16, 64, 8, d14, small=True)
        batch, seen = video.rendered(4, generator(), length=4, uneven=True), []
        own = type(encoder.model.encoder.blocks[0].attn).__mro__[1]
        turn = own._apply_rope
        encoder.train()
        with mock.patch.object(own, "_apply_rope", lambda s, q, k, p: seen.append(p[0]) or turn(s, q, k, p)):
            for still in (False, True):
                seen.clear()
                loss(d14, encoder, head, batch, original, still=still)
                told, counted = [one for one in seen if one.ndim == 2], [one for one in seen if one.ndim == 1]
                self.assertEqual((len(told), len(counted)), (2, 6))  # the drawn view; the teacher's pair, two pictures
                for one in told:
                    torch.testing.assert_close(one[:, ::64], batch["times"] * 8 + 3)
        shown = []
        with mock.patch.object(stage_d, "tokens_of", lambda e, clip, *a: shown.append(clip.shape[2]) or e(clip, *a)):
            without = stage_d.setting_of(SimpleNamespace(arm="D14", without=["looks"]))
            self.assertNotIn("looks", loss(without, encoder, head, batch, original))
        self.assertEqual(shown, [4])  # and no single frame where none is asked

    def test_d14_does_not_begin_if_its_attention_does_not_hear_the_times(self):
        with tempfile.TemporaryDirectory() as folder:
            _, lines, _ = self.go(str(Path(folder) / "a"), "D14")
            self.assertIn("attention goes by them", " ".join(lines))
            with mock.patch.object(timed.TimedPatchTokens, "_tell_layers", lambda self, seconds: None):
                with self.assertRaisesRegex(SystemExit, "change nothing in the attention"):
                    self.go(str(Path(folder) / "b"), "D14")

    def test_a_run_of_d13(self):
        with tempfile.TemporaryDirectory() as folder:
            report, lines, path = self.go(folder, "D13")
            self.assertEqual(path.parent.name, "toy-D13-seed0")
            first = torch.load(path.with_name("weights_000005.pt"), weights_only=True)["encoder"]
            last = torch.load(path, weights_only=True)["encoder"]
        self.assertTrue(any(not torch.equal(first[key], last[key]) for key in first if key.startswith("model.")))
        self.assertNotIn("difference", report["loss"][-1])
        self.assertIn("frozen, as a teacher", " ".join(lines))

    def test_a_run_and_what_it_says(self):
        shown, real = [], stage_d.loss_parts

        def parts(*args, **how):
            shown.append((how["still"], how["original"] is not None))
            return real(*args, **how)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(stage_d, "loss_parts", parts):
            report, lines, path = self.go(folder)
            saved = self.weights(path)
        self.assertEqual([still for still, _ in shown], [kept.is_still(update, update) for update in range(10)])
        self.assertTrue(all(there for _, there in shown))
        row = report["loss"][0]
        self.assertLessEqual({"tokens", "looks", "still_rate", "still_looks", "still_tokens"}, set(row))
        self.assertFalse([one for one in row if one.startswith("#") or one == "still_prediction"])
        n = sum(not still for still, _ in shown[:5])
        self.assertEqual(sum(of["n"] for of in row["by_length"].values()), n)
        self.assertEqual([one["update"] for one in report["motion"]], [0, 5, 10])
        self.assertTrue(any("size of motion in the raw tokens at update 10" in line for line in lines))
        self.assertTrue(any("  tokens " in line and "still clips: rate " in line for line in lines))
        self.assertEqual(report["settings"]["setting"]["changes"], list(kept.CHANGES))
        self.assertEqual(report["settings"]["constants_of_changes"]["hidden_s"], 0.75)
        self.assertGreater(float(saved["head spread"].std()), 0.0)  # measured, and not the ones it is made with
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(stage_d, "loss_parts", parts):
            shown.clear()
            self.assertTrue(self.go(folder, "D11", "--looks", "own")[2].parent.name.endswith("seed0-ownlooks"))
        self.assertFalse(any(there for _, there in shown))

    def test_a_run_that_is_paused_goes_on_as_if_it_had_not_been(self):
        for arm in ("D10", "D11"):
            with tempfile.TemporaryDirectory() as folder:
                whole, _, path = self.go(folder, arm)
                a = self.weights(path)
            with tempfile.TemporaryDirectory() as folder:
                argv = arguments(folder, arm, **self.STEPS)
                lines, seen = [], []

                def read(path, update):
                    seen.append(update)
                    return reading(0.8)

                half = stage_d.main([*argv, "--pause-at", "5"], log=lines.append, read=read)
                where = Path(folder) / f"toy-{arm}-seed0"
                self.assertIsNone(half["ended"])
                self.assertTrue((where / "continue.pt").exists() and (where / "weights_000005.pt").exists())
                self.assertIn("paused at update 5 of 10", lines[-1])
                rest = stage_d.main([*argv, "--resume"], log=lines.append, read=read)
                self.assertEqual(seen, [0, 5, 10])  # the reading at the pause is not taken again
                b = self.weights(where / "weights_000010.pt")
                self.assertFalse((where / "continue.pt").exists())
            self.assertTrue(all(torch.equal(a[key], b[key]) for key in a), arm)
            self.assertEqual(rest["ended"], whole["ended"])
            for x, y in zip(whole["loss"], rest["loss"]):
                self.assertEqual(*({k: v for k, v in row.items() if "seconds" not in k} for row in (x, y)))
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(SystemExit, "pause-at"):
            stage_d.main([*arguments(folder, "D11", **self.STEPS), "--pause-at", "4"], log=lambda line: None)

    def test_the_frozen_copy_is_another_model_and_stays_as_it_was(self):
        copies, real = [], stage_d.loss_parts

        def parts(encoder, *args, original=None, **how):
            copies.append((original, encoder, {k: v.clone() for k, v in original.state_dict().items()}))
            return real(encoder, *args, original=original, **how)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(stage_d, "loss_parts", parts):
            report, lines, _ = self.go(folder)
        original, encoder, first = copies[0]
        self.assertIsNot(original, encoder)
        self.assertTrue(all(torch.equal(first[k], v) for k, v in original.state_dict().items()))
        moved = [k for k, v in encoder.state_dict().items() if not torch.equal(first[k], v)]
        self.assertTrue(any(k.startswith("model.") for k in moved))
        # how hard the terms pull is read when the released weights begin to be trained, and once a save after that
        self.assertEqual([row["update"] for row in report["pulls"] if not row["still"]], [3, 8])
        self.assertTrue(any("pull of each term at the released weights, update 3: rate" in line for line in lines))

    def test_motion_read_from_the_weights_of_any_run(self):
        """What a run of D11 logs is what is read from its weights afterwards, and D10's are read the same way."""
        from app.rate_views import motion

        with tempfile.TemporaryDirectory() as folder:
            report, lines, _ = self.go(folder)
            self.go(folder, "D10")
            files = sorted(str(p) for p in Path(folder).glob("toy-D11-seed0/weights_*.pt"))
            files += sorted(str(p) for p in Path(folder).glob("toy-D10-seed0/weights_*.pt"))
            said = []
            argv = ["--toy", "--batch", str(Path(folder) / "toy-D11-seed0" / "motion_batch.pt"), *files]
            with mock.patch.object(kept, "motion_size", side_effect=[(4.0, 0.8), (1.0, 0.4), (2.0, 0.2)]):
                motion.main([*argv[:3], *files[:3]], say=said.append)
            self.assertIn("1.0000 (0.25 of the first given), over their spread 0.4000 (0.50)", said[-2])
            self.assertIn("2.0000 (0.50 of the first given), over their spread 0.2000 (0.25)", said[-1])
            got = motion.main(argv, say=said.append)
        self.assertEqual([one[1] for one in got], [0, 5, 10] * 2)
        for one, row in zip(got[:3], report["motion"]):
            self.assertAlmostEqual(one[2], row["size"], places=6)
            self.assertAlmostEqual(one[3], row["over_spread"], places=5)
        self.assertAlmostEqual(got[3][2], got[0][2], places=6)  # both begin as the released model
        self.assertNotEqual(got[5][2], got[2][2])
        self.assertIn("toy-D10-seed0 update    10: size of motion", said[-1])
        self.assertTrue(any("differs from itself in evaluation by 0.00e+00" in line for line in lines))

    def test_an_encoder_that_drops_at_random_is_told(self):
        encoder, _, batch, _ = made(D11)
        self.assertEqual(stage_d.noise_of_training(encoder, batch, torch.device("cpu")), 0.0)
        encoder.model.encoder.norm = torch.nn.Sequential(encoder.model.encoder.norm, torch.nn.Dropout(0.1))
        encoder.train()
        self.assertGreater(stage_d.noise_of_training(encoder, batch, torch.device("cpu")), 0.1)
        self.assertTrue(encoder.training)

    def test_the_spread_is_that_of_the_last_frame(self):
        encoder, _, batch, _ = made(D11, awake=True)
        _, _, reference, times, _ = video.views(batch)
        with torch.no_grad():
            tokens = encoder(reference, times)[:, 64:]
        spread = stage_d.spread_at_first(encoder, batch, torch.device("cpu"), None)
        torch.testing.assert_close(spread, kept.spread_of(tokens))

    def test_a_tracking_that_fails_ends_nothing_and_loses_nothing(self):
        args = stage_d.build_parser().parse_args(arguments("x", "D11", **self.STEPS))
        args.track_every, args.lengths, args.size, args.without = 5, [2], 64, None
        encoder, head, batch, original = made(D11, length=2)
        said, asked = [], []

        def forever():
            while True:
                yield dict(batch)

        def track(path, update):
            asked.append(update)
            before = json.loads((Path(args.folder) / "report.json").read_text())
            self.assertEqual(before["along"][-1]["update"], update)  # the reading just taken is on the disk
            if update == 5:
                raise RuntimeError("no DAVIS there")
            return 51.0

        with tempfile.TemporaryDirectory() as folder:
            args.folder = folder
            report = stage_d.train(args, encoder, head, forever(), torch.device("cpu"), log=said.append, track=track,
                                   original=original, read=lambda path, update: reading(0.8))  # fmt: skip
        self.assertEqual((asked, report["tracking"]), ([5, 10], [{"update": 10, "J&F": 51.0}]))
        self.assertTrue(any("no tracking at update 5: no DAVIS there" in line for line in said))
        self.assertEqual(report["ended"], "ran its 10 updates")

    def test_a_tracking_that_was_taken_is_not_taken_again(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(stage_d.tracking_already_taken(folder, 5), [])
            rows = [{"update": 5, "J&F": 55.0}, {"update": 10, "J&F": 50.0}]
            (Path(folder) / "report.json").write_text(json.dumps({"tracking": rows}))
            self.assertEqual(stage_d.tracking_already_taken(folder, 5), rows[:1])

    def test_the_mean_is_over_the_updates_that_had_the_term(self):
        values = []
        real = stage_d.loss_parts

        def parts(*args, **how):
            out = real(*args, **how)
            values.append((how["still"], {key: float(value.detach()) for key, value in out.items()}))
            return out

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(stage_d, "loss_parts", parts):
            report, _, _ = self.go(folder)
        for i, row in enumerate(report["loss"]):
            some = values[5 * i : 5 * i + 5]
            for name in ("rate", "fill", "looks"):
                its = [v[name] for still, v in some if not still and name in v]
                self.assertEqual(name in row, bool(its))
                if its:
                    self.assertAlmostEqual(row[name], np.mean(its), places=6)
                its = [v[name] for still, v in some if still and name in v]
                if its:
                    self.assertAlmostEqual(row["still_" + name], np.mean(its), places=6)

    def test_the_gaps_reach_the_frames_that_are_shown(self):
        class Asked(Exception):
            pass

        for more, uneven in (([], True), (["--without", "gaps"], False)):
            for source, name in (("--rendered", "rendered"), ("--videos", "VideoMoments")):
                shown = mock.patch.object(video, name, side_effect=Asked)
                with tempfile.TemporaryDirectory() as folder, shown as asked:
                    listed = Path(folder) / "list.csv"
                    listed.write_text("a.mp4 0\nb.mp4 0\n")
                    argv = ["--arm", "D11", "--toy", "--out", folder, "--size", "64", source]
                    argv += [str(listed)] if source == "--videos" else []
                    with self.assertRaises(Asked):
                        stage_d.main([*argv, *more], log=lambda line: None)
                self.assertEqual(asked.call_args.kwargs["uneven"], uneven, (more, name))

    def test_what_is_set_before_the_first_update(self):
        spread = 1.0 + torch.rand(64, generator=generator(4))
        waits, real = set(), stage_d.total_of

        def total_of(parts, setting, update, ramp_updates, freeze=0):
            waits.add((ramp_updates, freeze))
            return real(parts, setting, update, ramp_updates, freeze)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(stage_d, "total_of", total_of), \
                mock.patch.object(stage_d, "spread_at_first", lambda *a: spread):
            _, _, path = self.go(folder)
            first, last = (self.weights(path.parent / f"weights_{n:06d}.pt") for n in (0, 10))
        self.assertTrue(torch.equal(first["head spread"], spread) and torch.equal(last["head spread"], spread))
        self.assertIn((4, 3), waits)
        self.assertEqual({freeze for _, freeze in waits}, {3})
        self.assertFalse([name for name in first if "fill" in name])  # nothing that is thrown away has the answer

    def test_what_a_short_run_says_of_the_pulls(self):
        """As it is run before the screen: all at once, a moving batch and then a still one."""
        with tempfile.TemporaryDirectory() as folder:
            report, lines, _ = self.go(folder, steps=10, freeze=0, ramp=0)
        rows = report["pulls"][:2]
        self.assertEqual([(row["update"], row["still"]) for row in rows], [(0, False), (1, True)])
        self.assertGreater(min(rows[0][name] for name in ("rate", "tokens", "prediction", "regulariser")), 0.0)
        self.assertEqual(set(rows[1]) - {"update", "still"}, {"rate", "regulariser", "tokens", "looks"})
        self.assertTrue(any("update 1 (still clips): rate" in line for line in lines))

    def test_settings_of_the_arms_before_it_are_as_they_were(self):
        with tempfile.TemporaryDirectory() as folder:
            settings = self.go(folder, "D10")[0]["settings"]
        self.assertFalse({"without", "looks", "davis", "track_every", "constants_of_changes"} & set(settings))
        for more in (["--without", "gaps"], ["--looks", "own"], ["--davis", "x"]):
            with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(SystemExit, "has none"):
                self.go(folder, "D10", *more)

    def test_tracking_on_the_way(self):
        ran = []

        def run(command, stdout, stderr):
            ran.append(command)
            out = Path(command[command.index("--out") + 1]) / "video_tracking_frozen" / "tag"
            out.mkdir(parents=True)
            (out / "davis_val_frame_x.json").write_text(json.dumps({"summary": {"all": {"J&F": 0.561}}}))
            return SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as folder:
            track = stage_d.TrackingReading("model", "davis", folder, run=run)
            self.assertAlmostEqual(track("w.pt", 3000), 56.1)
            self.assertEqual(ran[0][1:5], ["-m", "evals.video_tracking_frozen.eval", "--davis", "davis"])
            self.assertEqual(ran[0][-4:], ["--levjepa", "model", "--levjepa-weights", "w.pt"])
            bad = stage_d.TrackingReading("m", "d", folder, run=lambda *a, **k: SimpleNamespace(returncode=1))
            with self.assertRaisesRegex(RuntimeError, "failed"):
                bad("w.pt", 1)
        # in a run: every so many updates and at the end, and not before the first
        asked = []
        args = stage_d.build_parser().parse_args(arguments("x", "D11", **self.STEPS))
        args.folder, args.track_every, args.lengths = tempfile.mkdtemp(), 5, [2]
        setting = only("tokens")
        args.without = [one for one in kept.CHANGES if one != "tokens"]
        encoder, head, batch, _ = made(setting, length=2)
        args.size = 64

        def forever():
            while True:
                yield dict(batch)

        report = stage_d.train(
            args, encoder, head, forever(), torch.device("cpu"), log=lambda line: None,
            track=lambda path, update: asked.append((Path(path).name, update)) or 50.0,
        )  # fmt: skip
        self.assertEqual(asked, [("weights_000005.pt", 5), ("weights_000010.pt", 10)])
        self.assertEqual(report["tracking"], [{"update": 5, "J&F": 50.0}, {"update": 10, "J&F": 50.0}])


if __name__ == "__main__":
    unittest.main()

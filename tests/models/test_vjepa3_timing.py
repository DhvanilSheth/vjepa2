# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

"""Gates for time as an input of the model (app/vjepa_3/models/utils/timing.py
and its use in the encoder and predictor; experiment G1).

The claims pinned here:
  * with both switches off nothing is added and frame times are ignored;
  * with both on, a fresh model given evenly spaced frames one time unit
    apart computes EXACTLY what the model without the switches computes,
    because positions are then the integer index and the interval embedding
    starts at zero;
  * any other timing changes the output, through the rotary temporal position
    (always) and through the interval embedding (once it has been trained);
  * only differences of time matter.
"""

import copy
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from app.vjepa_3.models import predictor as vit_pred
from app.vjepa_3.models import vision_transformer as vit
from app.vjepa_3.models.utils import timing
from app.vjepa_3.pretrained import load_pretrained_encoder
from app.vjepa_3.utils import NEW_ENCODER_PARAM_TAG, init_opt, init_video_model

REPO_ROOT = Path(__file__).resolve().parents[2]
PROXY_BASE = REPO_ROOT / "configs" / "train_3" / "proxy" / "base-1gpu.yaml"
UNIT = 0.5


def _encoder(**flags):
    torch.manual_seed(0)
    return vit.vit_tiny(
        img_size=32, num_frames=8, tubelet_size=2, use_rope=True, time_unit_s=UNIT, **flags
    ).eval()


def _predictor(**flags):
    torch.manual_seed(0)
    return vit_pred.vit_predictor(
        img_size=32,
        num_frames=8,
        tubelet_size=2,
        embed_dim=192,
        predictor_embed_dim=96,
        depth=4,
        num_heads=4,
        use_rope=True,
        use_mask_tokens=True,
        num_mask_tokens=2,
        time_unit_s=UNIT,
        **flags,
    ).eval()


def _reference_times(batch=2, frames=8):
    """Frames half a unit apart: tokens exactly one unit apart."""
    return (UNIT / 2 * torch.arange(frames, dtype=torch.float32))[None].repeat(batch, 1)


def _wake(embedding, seed=0):
    """Give an interval embedding's last layer non-zero weights, as training would."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        embedding.fc2.weight.copy_(0.5 * torch.randn(embedding.fc2.weight.shape, generator=generator))


class TestTokenTiming(unittest.TestCase):
    def test_mid_and_interval(self):
        times = torch.tensor([[0.0, 0.25, 0.5, 0.75], [1.0, 1.0, 3.0, 3.0]])
        mid, interval = timing.token_timing(times, 2)
        self.assertTrue(torch.equal(mid, torch.tensor([[0.125, 0.625], [1.0, 3.0]])))
        self.assertTrue(torch.equal(interval, torch.tensor([[0.25, 0.25], [0.0, 0.0]])))
        mid, interval = timing.token_timing(times, 1)  # one token per frame
        self.assertTrue(torch.equal(mid, times))
        self.assertTrue(torch.equal(interval, torch.zeros(2, 4)))
        with self.assertRaises(ValueError):
            timing.token_timing(torch.zeros(1, 5), 2)

    def test_positions_are_relative_and_in_units(self):
        mid = torch.tensor([[2.0, 2.5, 3.5], [0.0, 1.0, 1.25]])
        positions = timing.time_positions(mid, 0.5)
        self.assertTrue(torch.equal(positions, torch.tensor([[0.0, 1.0, 3.0], [0.0, 2.0, 2.5]])))
        self.assertTrue(torch.equal(timing.time_positions(mid + 7.0, 0.5), positions))
        # the reference clip gives the integer index V-JEPA 2.1 uses
        mid, _ = timing.token_timing(_reference_times(1), 2)
        self.assertTrue(torch.equal(timing.time_positions(mid, UNIT), torch.arange(4.0)[None]))

    def test_spacing_is_the_time_to_the_neighbouring_token(self):
        mid = torch.tensor([[0.0, 0.5, 1.5, 1.75], [2.0, 2.0, 2.0, 2.0]])
        spacing = timing.token_spacing(mid)
        self.assertTrue(torch.equal(spacing, torch.tensor([[0.5, 0.5, 1.0, 0.25], [0.0, 0.0, 0.0, 0.0]])))
        self.assertTrue(torch.equal(timing.token_spacing(mid + 9.0), spacing))
        # a clip of one token has no neighbour
        self.assertTrue(torch.equal(timing.token_spacing(torch.tensor([[3.0]])), torch.zeros(1, 1)))

    def test_gather_positions(self):
        positions = torch.tensor([[0.0, 1.5, 4.0], [0.0, 0.5, 1.0]])
        steps = torch.tensor([0, 0, 1, 2, 2])
        out = timing.gather_positions(positions, steps, num_heads=3)
        self.assertEqual(tuple(out.shape), (2, 3, 5))
        self.assertEqual(out[0, 1].tolist(), [0.0, 0.0, 1.5, 4.0, 4.0])
        self.assertEqual(out[1, 2].tolist(), [0.0, 0.0, 0.5, 1.0, 1.0])
        per_clip = torch.tensor([[2, 0], [1, 1]])[:, None, :].repeat(1, 3, 1)
        out = timing.gather_positions(positions, per_clip, num_heads=3)
        self.assertEqual(out[0, 0].tolist(), [4.0, 0.0])
        self.assertEqual(out[1, 0].tolist(), [0.5, 0.5])
        with self.assertRaises(ValueError):
            timing.gather_positions(positions, per_clip[:1], num_heads=3)

    def test_repeat_to_batch(self):
        per_clip = torch.tensor([[1.0], [2.0]])
        self.assertEqual(timing.repeat_to_batch(per_clip, 4)[:, 0].tolist(), [1.0, 2.0, 1.0, 2.0])
        self.assertTrue(timing.repeat_to_batch(per_clip, 2) is not None)
        with self.assertRaises(ValueError):
            timing.repeat_to_batch(per_clip, 3)


class TestIntervalEmbedding(unittest.TestCase):
    def test_starts_as_zero_for_every_interval(self):
        embedding = timing.IntervalEmbedding(16, 0.25, 0.5)
        intervals = torch.tensor([[0.0, 0.04, 0.25, 0.5, 3.0]])
        out = embedding(intervals, intervals.flip(1))
        self.assertEqual(tuple(out.shape), (1, 5, 16))
        self.assertEqual(float(out.abs().max()), 0.0)
        self.assertEqual(sorted(k for k, _ in embedding.named_parameters()), [
            "fc1.bias", "fc1.weight", "fc2.bias", "fc2.weight"])  # fmt: skip
        self.assertEqual(list(embedding.state_dict()), list(dict(embedding.named_parameters())))

    def test_separates_intervals_once_trained(self):
        embedding = timing.IntervalEmbedding(16, 0.25, 0.5)
        _wake(embedding)
        half = torch.full((1, 5), 0.5)
        out = embedding(torch.tensor([[0.0, 1e-3, 0.04, 0.25, 0.25]]), half)[0]
        self.assertTrue(torch.allclose(out[3], out[4], atol=1e-6))
        for a, b in ((0, 1), (1, 2), (2, 3)):
            self.assertGreater(float((out[a] - out[b]).abs().max()), 1e-3, (a, b))
        # a static tubelet is marked as such, not read as a very small interval
        tiny = embedding(torch.tensor([[1e-3]]), half[:, :1]) - embedding(torch.tensor([[2e-3]]), half[:, :1])
        self.assertGreater(float((out[0] - out[1]).abs().max()), 3 * float(tiny.abs().max()))
        # the spacing between tokens is read too, and separately from the interval
        quarter = torch.full((1, 4), 0.25)
        spaced = embedding(quarter, torch.tensor([[0.0, 0.04, 0.5, 0.5]]))[0]
        self.assertTrue(torch.allclose(spaced[2], spaced[3], atol=1e-6))
        for a, b in ((0, 1), (1, 2)):
            self.assertGreater(float((spaced[a] - spaced[b]).abs().max()), 1e-3, (a, b))
        swapped = embedding(torch.tensor([[0.04]]), torch.tensor([[0.25]]))
        other = embedding(torch.tensor([[0.25]]), torch.tensor([[0.04]]))
        self.assertGreater(float((swapped - other).abs().max()), 1e-3)

    def test_the_gradient_reaches_it_from_zero(self):
        embedding = timing.IntervalEmbedding(8, 0.25, 0.5)
        embedding(torch.tensor([[0.1, 0.3]]), torch.tensor([[0.4, 0.4]])).sum().backward()
        self.assertGreater(float(embedding.fc2.weight.grad.abs().max()), 0.0)


class TestEncoder(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.clip = torch.randn(2, 3, 8, 32, 32)

    def test_switches_off_add_nothing_and_ignore_times(self):
        plain = _encoder()
        self.assertFalse(plain.takes_frame_times)
        self.assertFalse(any("interval_embed" in k for k in plain.state_dict()))
        with torch.no_grad():
            a = plain(self.clip)
            b = plain(self.clip, frame_times=torch.rand(2, 8))
        self.assertTrue(torch.equal(a, b))

    def test_only_the_interval_embedding_adds_parameters(self):
        plain, timed = _encoder(), _encoder(time_positions=True, interval_embedding=True)
        added = set(timed.state_dict()) - set(plain.state_dict())
        self.assertEqual(added, {f"interval_embed.{k}" for k in ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")})
        self.assertEqual(set(plain.state_dict()) - set(timed.state_dict()), set())
        self.assertTrue(all(NEW_ENCODER_PARAM_TAG in key for key in added))
        self.assertEqual(set(_encoder(time_positions=True).state_dict()), set(plain.state_dict()))

    def test_reference_timing_reproduces_the_plain_model_exactly(self):
        plain, timed = _encoder(), _encoder(time_positions=True, interval_embedding=True)
        timed.load_state_dict(plain.state_dict(), strict=False)
        # 32 px and 8 frames: 4 time-steps of 2 x 2 patches, 16 tokens
        masks = torch.stack([torch.randperm(16)[:6].sort().values for _ in range(2)])
        with torch.no_grad():
            self.assertTrue(torch.equal(timed(self.clip, frame_times=_reference_times()), plain(self.clip)))
            self.assertTrue(
                torch.equal(
                    timed(self.clip, masks=masks, frame_times=_reference_times()),
                    plain(self.clip, masks=masks),
                )
            )
            # several masks at once: the batch is tiled, and so must the times be
            both = timed(self.clip, masks=[masks, masks.flip(0)], frame_times=_reference_times())
            self.assertTrue(torch.equal(both, plain(self.clip, masks=[masks, masks.flip(0)])))

    def test_other_timing_changes_the_output_through_position_alone(self):
        timed = _encoder(time_positions=True)
        with torch.no_grad():
            reference = timed(self.clip, frame_times=_reference_times())
            faster = timed(self.clip, frame_times=_reference_times() / 6)
            uneven = _reference_times()
            uneven[:, 4:] += 0.3
            self.assertFalse(torch.allclose(reference, faster, atol=1e-4))
            self.assertFalse(torch.allclose(reference, timed(self.clip, frame_times=uneven), atol=1e-4))
            # only differences of time matter
            shifted = timed(self.clip, frame_times=_reference_times() + 100.0)
            self.assertTrue(torch.allclose(reference, shifted, atol=1e-4))
            # each clip is read with its own times
            mixed = _reference_times()
            mixed[1] = mixed[1] / 6
            out = timed(self.clip, frame_times=mixed)
            self.assertTrue(torch.allclose(out[0], reference[0], atol=1e-5))
            self.assertTrue(torch.allclose(out[1], faster[1], atol=1e-5))

    def test_interval_embedding_changes_the_output_once_trained(self):
        timed = _encoder(interval_embedding=True)
        static = _reference_times()
        static[:, 1::2] = static[:, 0::2]  # every frame fed twice
        with torch.no_grad():
            before = timed(self.clip, frame_times=_reference_times())
            self.assertTrue(torch.equal(before, timed(self.clip, frame_times=static)))  # still zero
            _wake(timed.interval_embed)
            reference = timed(self.clip, frame_times=_reference_times())
            self.assertFalse(torch.allclose(reference, before, atol=1e-4))
            self.assertFalse(torch.allclose(reference, timed(self.clip, frame_times=static), atol=1e-4))
            # it reads intervals, not where the clip is in time ...
            shifted = timed(self.clip, frame_times=_reference_times() + 5.0)
            self.assertTrue(torch.allclose(reference, shifted, atol=1e-5))
            # ... and the spacing between tokens is one of those intervals
            later = _reference_times()
            later[:, 4:] += 0.3
            self.assertFalse(torch.allclose(reference, timed(self.clip, frame_times=later), atol=1e-4))

    def test_interval_embedding_lands_on_the_tokens_of_its_own_time_step(self):
        """Tokens are ordered time-step by time-step.  Change the interval of
        the last time-step only: what enters the first block may differ for
        that step's tokens and for no others."""
        timed = _encoder(interval_embedding=True)
        _wake(timed.interval_embed)
        entering = []
        timed.blocks[0].register_forward_pre_hook(lambda module, args: entering.append(args[0].clone()))
        changed = _reference_times()
        changed[:, 7] += 0.11  # frames 6 and 7 are the fourth time-step
        with torch.no_grad():
            timed(self.clip, frame_times=_reference_times())
            timed(self.clip, frame_times=changed)
        moved = (entering[1] - entering[0]).abs().amax(dim=(0, 2))  # per token
        self.assertEqual(moved.shape[0], 16)  # 4 time-steps of 2 x 2 patches
        self.assertEqual(float(moved[:12].max()), 0.0)
        self.assertGreater(float(moved[12:].min()), 1e-4)
        # moving frame 6 as well shifts the fourth token's time, hence its
        # spacing to the third; the first three tokens are still untouched
        entering.clear()
        moved_token = _reference_times()
        moved_token[:, 6:] += 0.2
        with torch.no_grad():
            timed(self.clip, frame_times=_reference_times())
            timed(self.clip, frame_times=moved_token)
        moved = (entering[1] - entering[0]).abs().amax(dim=(0, 2))
        self.assertEqual(float(moved[:12].max()), 0.0)
        self.assertGreater(float(moved[12:].min()), 1e-4)

    def test_a_timed_model_cannot_be_run_untimed(self):
        for flags in ({"time_positions": True}, {"interval_embedding": True}):
            encoder = _encoder(**flags)
            self.assertTrue(encoder.takes_frame_times)
            with self.assertRaisesRegex(ValueError, "frame_times"):
                encoder(self.clip)
        with self.assertRaisesRegex(ValueError, "use_rope"):
            vit.vit_tiny(img_size=32, num_frames=8, use_rope=False, time_positions=True)

    def test_images_need_no_times(self):
        encoder = _encoder(time_positions=True, interval_embedding=True, img_temporal_dim_size=1)
        with torch.no_grad():
            out = encoder(self.clip[:, :, :1])
        self.assertEqual(tuple(out.shape[:2]), (2, 4))

    def test_activation_checkpointing_keeps_the_times(self):
        """A checkpointed block is run again during backward; the times must
        still be there, or the gradient is that of a different function."""
        plain = _encoder(time_positions=True, interval_embedding=True)
        _wake(plain.interval_embed)
        checkpointed = _encoder(
            time_positions=True, interval_embedding=True, use_activation_checkpointing=True
        )
        checkpointed.load_state_dict(plain.state_dict())
        times = _reference_times() / 3
        grads, outputs = [], []
        for model in (plain, checkpointed):
            model.train()
            model.zero_grad()
            out = model(self.clip, frame_times=times)
            out.pow(2).mean().backward()
            outputs.append(out.detach())
            grads.append(model.blocks[0].attn.qkv.weight.grad.clone())
        scale = float(grads[0].abs().max())
        self.assertGreater(scale, 0.0)
        self.assertTrue(torch.allclose(outputs[0], outputs[1], atol=1e-6))
        self.assertLess(float((grads[0] - grads[1]).abs().max()), 1e-4 * scale)
        # and these are the gradients of THIS timing, not of the default one
        plain.zero_grad()
        plain(self.clip, frame_times=_reference_times()).pow(2).mean().backward()
        other = plain.blocks[0].attn.qkv.weight.grad
        self.assertGreater(float((grads[0] - other).abs().max()), 1e-2 * scale)


class TestPredictor(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        # 16 tokens (4 time-steps of 2 x 2 patches): 6 shown, 5 asked for
        order = torch.stack([torch.randperm(16) for _ in range(2)])
        self.masks_x = order[:, :6].sort(dim=1).values
        self.masks_y = order[:, 6:11].sort(dim=1).values
        # the predictor reads the encoder's four deep-supervision levels
        self.context = torch.randn(2, 6, 4 * 192)

    def _run(self, model, **kwargs):
        with torch.no_grad():
            return model(self.context, self.masks_x, self.masks_y, **kwargs)[0]

    def test_reference_timing_reproduces_the_plain_predictor_exactly(self):
        plain, timed = _predictor(), _predictor(time_positions=True, interval_embedding=True)
        self.assertEqual(
            {k for k in timed.state_dict() if k not in plain.state_dict()},
            {f"interval_embed.{k}" for k in ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")},
        )
        timed.load_state_dict(plain.state_dict(), strict=False)
        self.assertTrue(
            torch.equal(self._run(timed, frame_times=_reference_times()), self._run(plain))
        )
        self.assertTrue(torch.equal(self._run(plain, frame_times=torch.rand(2, 8)), self._run(plain)))

    def test_timing_reaches_the_prediction(self):
        timed = _predictor(time_positions=True, interval_embedding=True)
        reference = self._run(timed, frame_times=_reference_times())
        self.assertFalse(torch.allclose(reference, self._run(timed, frame_times=_reference_times() / 6), atol=1e-4))
        self.assertTrue(
            torch.allclose(reference, self._run(timed, frame_times=_reference_times() + 9.0), atol=1e-4)
        )
        with self.assertRaisesRegex(ValueError, "frame_times"):
            self._run(timed)
        # the interval embedding is looked up per token: change the interval of
        # the LAST time-step only, and only clips with a token there can move
        only_interval = _predictor(interval_embedding=True)
        _wake(only_interval.interval_embed)
        base = self._run(only_interval, frame_times=_reference_times())
        changed = _reference_times()
        changed[:, 7] += 0.11
        moved = self._run(only_interval, frame_times=changed)
        self.assertFalse(torch.allclose(base, moved, atol=1e-5))
        static = _reference_times()
        static[:, 1::2] = static[:, 0::2]
        self.assertFalse(torch.allclose(base, self._run(only_interval, frame_times=static), atol=1e-4))
        # the spacing between tokens reaches it too: move the second half of
        # the clip later, which changes no interval inside a token
        later = _reference_times()
        later[:, 4:] += 0.3
        self.assertFalse(torch.allclose(base, self._run(only_interval, frame_times=later), atol=1e-4))
        # and a shift of the whole clip changes nothing
        self.assertTrue(
            torch.allclose(base, self._run(only_interval, frame_times=_reference_times() + 3.0), atol=1e-5)
        )


class TestOptimizerAndWarmStart(unittest.TestCase):
    def _models(self, **flags):
        cfg = yaml.safe_load(PROXY_BASE.read_text())
        torch.manual_seed(0)
        return init_video_model(
            device=torch.device("cpu"),
            patch_size=16,
            max_num_frames=8,
            tubelet_size=2,
            model_name="vit_tiny",
            crop_size=32,
            pred_depth=4,
            pred_embed_dim=96,
            use_mask_tokens=True,
            num_mask_tokens=2,
            use_rope=True,
            use_sdpa=cfg["meta"].get("use_sdpa", False),
            **flags,
        )

    def test_new_parameters_get_their_own_undecayed_groups(self):
        encoder, predictor = self._models(time_positions=True, interval_embedding=True)
        optimizer, *_ = init_opt(
            is_anneal=False,
            encoder=encoder,
            predictor=predictor,
            iterations_per_epoch=3,
            start_lr=1e-4,
            ref_lr=1e-3,
            warmup=1,
            num_epochs=2,
            wd=0.04,
            final_wd=0.04,
            final_lr=1e-4,
            mixed_precision=False,
        )
        new = {
            id(p)
            for model in (encoder, predictor)
            for n, p in model.named_parameters()
            if NEW_ENCODER_PARAM_TAG in n
        }
        self.assertEqual(len(new), 8)
        holding = [g for g in optimizer.param_groups if any(id(p) in new for p in g["params"])]
        self.assertEqual(len(holding), 2)  # one for the encoder's, one for the predictor's
        for group in holding:
            self.assertTrue(all(id(p) in new for p in group["params"]))
            self.assertEqual(group["weight_decay"], 0)
        grouped = [id(p) for g in optimizer.param_groups for p in g["params"]]
        total = len(list(encoder.parameters())) + len(list(predictor.parameters()))
        self.assertEqual(len(grouped), total)
        self.assertEqual(len(set(grouped)), total)

    def test_a_released_encoder_loads_into_a_timed_one(self):
        released, _ = self._models()
        timed, _ = self._models(time_positions=True, interval_embedding=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "released.pt"
            state = {f"module.backbone.{k}": v for k, v in released.backbone.state_dict().items()}
            torch.save({"ema_encoder": state}, path)
            before = copy.deepcopy(timed.backbone.interval_embed.state_dict())
            load_pretrained_encoder(timed, path)
            for key, value in released.backbone.state_dict().items():
                self.assertTrue(torch.equal(timed.backbone.state_dict()[key], value), key)
            for key, value in before.items():
                self.assertTrue(torch.equal(timed.backbone.interval_embed.state_dict()[key], value))

            # still strict about everything else
            broken = dict(state)
            broken.pop("module.backbone.patch_embed.proj.weight")
            torch.save({"ema_encoder": broken}, path)
            with self.assertRaisesRegex(RuntimeError, "patch_embed.proj.weight"):
                load_pretrained_encoder(timed, path)
            extra = dict(state, **{"module.backbone.surprise": torch.zeros(1)})
            torch.save({"ema_encoder": extra}, path)
            with self.assertRaisesRegex(RuntimeError, "surprise"):
                load_pretrained_encoder(timed, path)
            # and a plain encoder has no exception to use
            torch.save({"ema_encoder": broken}, path)
            with self.assertRaises(RuntimeError):
                load_pretrained_encoder(released, path)


if __name__ == "__main__":
    unittest.main()

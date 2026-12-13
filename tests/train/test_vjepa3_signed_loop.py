# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

"""Signed spacing (`data.interval_p_reverse`, arm w16) in the training loop:
what the models and the teacher receive, and what each column of the log
holds.

Added after the independent review of 2026-12-13, which found that the
other loop tests watch the timing log and not the models: 13 mutants passed
them (the student fed absolute times, reversed tokens treated as instant,
the teacher shown the token's own second frame, columns of the log
swapped).  Each test here fails for at least one of those."""
import torch

from app.vjepa_3 import canonical
import tests.train.test_vjepa3_train_loop as loop
from tests.train.test_vjepa3_train_loop import TrainLoopCase, _CanonicalRuns


class TestSignedSpacingInTheLoop(_CanonicalRuns, TrainLoopCase):
    SIGNED = {"interval_sampling": "varied", "interval_p_reverse": 0.5}
    W14 = dict(_CanonicalRuns.BOTH, canonical_instant=True, anchor_weight=1.0)
    _times = loop.TestClockRescaling._times

    def test_the_student_and_the_predictor_are_given_the_decreasing_times(self):
        """What reaches the models, not what reaches the timing log."""
        from app.vjepa_3.models import predictor as vit_pred
        from app.vjepa_3.models import vision_transformer as vit

        self._released()  # the donor run, before anything is watched
        got = {"encoder": [], "predictor": []}
        for key, cls in (("encoder", vit.VisionTransformer), ("predictor", vit_pred.VisionTransformerPredictor)):
            real = cls.forward

            def watch(model, *args, frame_times=None, _real=real, _key=key, **kwargs):
                grad = any(p.requires_grad for p in model.parameters())
                got[_key].append((grad, None if frame_times is None else frame_times.detach().cpu().clone()))
                return _real(model, *args, frame_times=frame_times, **kwargs)

            cls.forward = watch
            self.addCleanup(setattr, cls, "forward", real)
        seen = self._times()
        run = self._run("w16", data=self.SIGNED, model=self.TIMED, loss=self.W14, ipe=6)
        self.assertEqual(len(seen), 6)
        loaded = torch.cat(seen)
        self.assertTrue(bool((loaded < 0).any()))
        student = [t for grad, t in got["encoder"] if grad]
        frozen = [t for grad, t in got["encoder"] if not grad]
        n_masks = len(student) // 6
        self.assertGreaterEqual(n_masks, 1)
        for step in range(6):
            for call in student[step * n_masks : (step + 1) * n_masks]:
                self.assertTrue(torch.equal(call, seen[step]), "the student's times are the loader's")
            for grad, call in got["predictor"][step * n_masks : (step + 1) * n_masks]:
                self.assertTrue(torch.equal(call, seen[step]), "the predictor's times are the loader's")
        # the frozen copy never sees a negative time: pairs told [0, 0.25] or [0, 0], and the anchor's grid
        for call in frozen:
            self.assertTrue(bool((call >= 0).all()))
        pairs = torch.cat([t for t in frozen if t.shape[1] == 2])
        self.assertEqual(set(pairs[:, 1].tolist()), {0.0, 0.25})
        # a token of a reversed clip is told 0.25, never 0 (it is not instant)
        tokens = loaded.reshape(len(loaded), -1, 2)
        negative = (tokens[:, :, 1] - tokens[:, :, 0] < 0).reshape(-1)
        self.assertTrue(bool((pairs[:, 1][negative] == 0.25).all()))

    def test_each_column_of_the_log_holds_the_loss_of_its_own_kind(self):
        import app.vjepa_3.train as train

        returned, real = [], train.canonical_encoder_loss

        def watch(*args, **kwargs):
            loss, per_kind = real(*args, **kwargs)
            returned.append((float(loss), list(per_kind), [k.clone() for k in kwargs["kinds"]]))
            return loss, per_kind

        train.canonical_encoder_loss = watch
        self.addCleanup(setattr, train, "canonical_encoder_loss", real)
        seen = self._times()
        self._run("w16", data=self.SIGNED, model=self.TIMED, loss=self.W14, ipe=6)
        rows = self._log("w16")
        columns = ("encoder_reference", "encoder_static", "encoder_free", "encoder_reversed")
        differ = 0
        for row, (loss, per_kind, kinds), times in zip(rows, returned, seen):
            # the kinds of the step are those of the clips the loader sent
            backward = (times[:, 1] - times[:, 0]) < 0
            self.assertEqual((kinds[0] == 3).tolist(), backward.tolist())
            total, n = 0.0, 0
            for kind, column in enumerate(columns):
                count = int((kinds[0] == kind).sum())
                if count == 0:
                    self.assertEqual(row[column], "nan", column)
                    continue
                self.assertAlmostEqual(float(row[column]), per_kind[kind], delta=1e-3 * per_kind[kind], msg=column)
                total, n = total + count * float(row[column]), n + count
            self.assertAlmostEqual(total / n, float(row["loss_encoder"]), delta=2e-3 * loss)
            if per_kind[2] is not None and per_kind[3] is not None:
                differ += abs(per_kind[2] - per_kind[3]) > 1e-2 * per_kind[2]
            differ += (per_kind[2] is None) != (per_kind[3] is None)
        self.assertGreater(differ, 0, "no step tells the free column from the reversed one")

    def test_the_teacher_is_shown_the_first_frame_and_the_canonical_frame_of_every_moving_token(self):
        """The frames, not only the times: for a token with a real interval,
        forward or backward, the teacher's pair is (the frame the token shows
        first, the canonical frame the loader sent), and the second is never
        the token's own second frame."""
        import app.vjepa_3.train as train

        calls, real = [], train.canonical_features

        def watch(encoder, clips, extras, tubelet_size, **kwargs):
            pairs = canonical.canonical_pairs(clips[0], extras[0], tubelet_size, kwargs["instant"][0])
            calls.append((clips[0].clone(), extras[0].clone(), pairs))
            fed = []
            backbone = getattr(encoder, "module", encoder).backbone
            handle = backbone.register_forward_pre_hook(lambda m, a: fed.append(a[0].clone()))
            try:
                out = real(encoder, clips, extras, tubelet_size, **kwargs)
            finally:
                handle.remove()
            calls[-1] += (fed[0],)
            return out

        train.canonical_features = watch
        self.addCleanup(setattr, train, "canonical_features", real)
        seen = self._times()
        self._run("w16", data=self.SIGNED, model=self.TIMED, loss=self.W14, ipe=6)
        checked = 0
        for (clip, extra, _, fed), times in zip(calls, seen):
            b, c, t, h, w = clip.shape
            fed = fed.reshape(b, t // 2, c, 2, h, w)
            interval = times[:, 1::2] - times[:, 0::2]  # [B, tokens]
            for i in range(b):
                for k in range(t // 2):
                    self.assertTrue(torch.equal(fed[i, k, :, 0], clip[i, :, 2 * k]))
                    if interval[i, k] == 0:
                        self.assertTrue(torch.equal(fed[i, k, :, 1], clip[i, :, 2 * k]))
                        continue
                    self.assertTrue(torch.equal(fed[i, k, :, 1], extra[i, :, k]))
                    self.assertFalse(torch.equal(fed[i, k, :, 1], clip[i, :, 2 * k + 1]))
                    checked += bool(interval[i, k] < 0)
        self.assertGreater(checked, 0)

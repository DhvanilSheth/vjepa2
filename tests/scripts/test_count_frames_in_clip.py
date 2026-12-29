# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""scripts/count_frames_in_clip.py: how often a training clip already holds
the frame a token is asked to describe."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import count_frames_in_clip as count  # noqa: E402

from app.vjepa_3 import intervals  # noqa: E402

W14 = REPO_ROOT / "configs" / "train_3" / "ladder" / "w14-warm-canonical-instant.yaml"


def _clip(pair, stride, n_tokens=8, start=10):
    return intervals.strided_indices(start, n_tokens, 2, pair, stride)


class TestTokenStates(unittest.TestCase):
    def states(self, pair, stride, near=2, step=6):
        indices = _clip(pair, stride)
        return count.token_states(indices, indices[::2] + step, 2, near)

    def test_tokens_a_quarter_second_apart_show_each_other_the_frame(self):
        # the clip of the real-video test: every token but the last
        self.assertEqual(self.states(2, 6), ["shown"] * 7 + ["neither"])
        # tokens 3 frames apart: the token two on starts at the wanted frame
        self.assertEqual(self.states(1, 3), ["shown"] * 6 + ["neither"] * 2)
        # found as another token's second frame: 6 = 4 + 2
        self.assertEqual(self.states(2, 4), ["shown"] * 7 + ["neither"])

    def test_a_frame_on_either_side_brackets_it(self):
        # tokens 8 frames apart, pair 4: the next token starts 2 frames after
        # the wanted frame, but no other token's frame lies before it
        self.assertEqual(self.states(4, 8), ["neither"] * 8)
        # tokens 5 frames apart, pair 3: the next token's frames, +5 and +8, lie around +6
        self.assertEqual(self.states(3, 5), ["bracketed"] * 7 + ["neither"])
        # tokens 7 frames apart, pair 5: the wanted frame of token i is 1 before token i + 1,
        # and nothing but the token's own frame lies before it
        self.assertEqual(self.states(5, 7), ["neither"] * 8)
        # tokens 4 frames apart, pair 1: frames at +4, +5 before and +8 after the wanted +6
        self.assertEqual(self.states(1, 4), ["bracketed"] * 6 + ["neither"] * 2)
        self.assertEqual(self.states(1, 4, near=1), ["neither"] * 8)  # +8 is two frames away

    def test_tokens_that_need_no_other_frame_are_not_counted(self):
        self.assertEqual(self.states(6, 12), [None] * 8)  # the pair is the canonical one
        self.assertEqual(self.states(0, 6), [None] * 8)  # one frame fed twice
        # the token's own second frame does not count as a frame found
        indices = _clip(3, 12)
        self.assertEqual(count.token_states(indices, indices[::2] + 6, 2, 2), ["neither"] * 8)


class TestCount(unittest.TestCase):
    def settings(self, **changes):
        data = yaml.safe_load(W14.read_text())["data"]
        return intervals.resolve_interval_settings({**data, **changes}, canonical=True)

    def test_counts_add_up_and_follow_the_sampler(self):
        by_kind, by_pair = count.count(self.settings(), 24.0, 300, 16, 2, draws=4000, near=2, seed=0)
        self.assertEqual(sum(row["clips"] for row in by_kind.values()), 4000)
        self.assertEqual(set(by_kind), {"free", "reference", "static"})
        for row in list(by_kind.values()) + list(by_pair.values()):
            self.assertEqual(row["tokens"], sum(row[state] for state in count.STATES))
        self.assertEqual(by_kind["static"]["tokens"], 0)
        self.assertEqual(by_kind["reference"]["shown"], 0)
        self.assertEqual(sum(row["clips"] for row in by_pair.values()), by_kind["free"]["clips"])
        self.assertEqual(sorted(by_pair), [1, 2, 3, 4, 5, 6])
        self.assertEqual(by_pair[6]["tokens"], 0)
        self.assertEqual(by_pair[1]["tokens"], 8 * by_pair[1]["clips"])
        # a third of the tokens that need another frame have it in their clip
        share = by_kind["free"]["shown"] / by_kind["free"]["tokens"]
        self.assertGreater(share, 0.25)
        self.assertLess(share, 0.40)
        again = count.count(self.settings(), 24.0, 300, 16, 2, draws=4000, near=2, seed=0)
        self.assertEqual(again, (by_kind, by_pair))

    def test_a_sampler_without_free_clips_shows_nothing(self):
        settings = self.settings(interval_p_reference=1.0, interval_p_static_pair=0.0)
        by_kind, by_pair = count.count(settings, 24.0, 300, 16, 2, draws=200, near=2)
        self.assertEqual(list(by_kind), ["reference"])
        self.assertEqual(by_pair, {})

    def test_clips_shown_backward_are_counted_by_their_filmed_frames(self):
        settings = self.settings(interval_p_reverse=1.0, interval_p_reference=0.0, interval_p_static_pair=0.0)
        by_kind, by_pair = count.count(settings, 24.0, 300, 16, 2, draws=500, near=2)
        self.assertEqual(list(by_kind), ["reversed"])
        self.assertEqual(sorted(by_pair), [1, 2, 3, 4, 5, 6])
        self.assertGreater(by_kind["reversed"]["shown"], 0)

    def test_command(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            by_kind, _ = count.main([str(W14), "--draws", "300"])
        text = out.getvalue()
        self.assertIn("canonical frame: 6 frames after a token's first", text)
        self.assertIn("kind of clip", text)
        self.assertIn("pair, frames", text)
        self.assertEqual(sum(row["clips"] for row in by_kind.values()), 300)
        cfg = yaml.safe_load(W14.read_text())
        cfg["loss"]["canonical_targets"] = False
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plain.yaml"
            path.write_text(yaml.safe_dump(cfg))
            with self.assertRaisesRegex(SystemExit, "no canonical targets"):
                count.main([str(path)])
        with self.assertRaisesRegex(SystemExit, "ends at the token"):  # w17: there is no later frame to look for
            count.main([str(W14.with_name("w17-warm-canonical-past.yaml"))])


if __name__ == "__main__":
    unittest.main()

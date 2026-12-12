# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""scripts/encode_frame_copies.py: copies of frame folders that went through a
video codec, forward or backward (control C0 of V3_STRING/EVAL_PROTOCOL.md)."""

import importlib.util
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
from PIL import Image

from evals.input_format_study import run

_spec = importlib.util.spec_from_file_location(
    "encode_frame_copies", Path(__file__).resolve().parents[2] / "scripts" / "encode_frame_copies.py"
)
efc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(efc)

HAS_FFMPEG = shutil.which("ffmpeg") is not None


def _write_video(folder, n_frames=12, h=48, w=64, suffix=".jpg", seed=0):
    """A textured background with a bright square that moves 4 px per frame."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    background = rng.integers(60, 120, size=(h, w, 3), dtype=np.uint8)
    for t in range(n_frames):
        frame = background.copy()
        frame[8:24, 4 * t : 4 * t + 12] = 250
        Image.fromarray(frame).save(folder / f"{t:05d}{suffix}", **({"quality": 98} if suffix == ".jpg" else {}))


def _pixels(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)


class TestPieces(unittest.TestCase):
    def test_coded_order(self):
        self.assertEqual(efc.coded_order(4, "forward"), [0, 1, 2, 3])
        self.assertEqual(efc.coded_order(4, "backward"), [3, 2, 1, 0])
        with self.assertRaises(ValueError):
            efc.coded_order(4, "sideways")

    def test_encoder_arguments(self):
        self.assertEqual(
            efc.encoder_arguments(), ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "23"]
        )
        args = efc.encoder_arguments(crf=28, preset="slow", gop=1, bframes=0, extra=["-tune", "film"])
        self.assertEqual(args[-8:], ["-crf", "28", "-g", "1", "-bf", "0", "-tune", "film"])
        self.assertEqual(efc.encoder_arguments(crf=22.5)[-2:], ["-crf", "22.5"])
        args = efc.encoder_arguments(qp=23, gop=1)
        self.assertEqual(args[-4:], ["-qp", "23", "-g", "1"])
        self.assertNotIn("-crf", args)

    def test_frame_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                efc.frame_names(tmp)
            for name in ("b.png", "a.png", "notes.txt"):
                (Path(tmp) / name).write_bytes(b"")
            self.assertEqual(efc.frame_names(tmp), ["a.png", "b.png"])
            (Path(tmp) / "c.jpg").write_bytes(b"")
            with self.assertRaises(ValueError):
                efc.frame_names(tmp)

    def _fake_codec(self, seen):
        """Stands in for ffmpeg: "encodes" by noting which frame sits at each
        coded position, "decodes" by writing that note at the same position."""

        def fake(command):
            if command[-1].endswith(".mp4"):
                pattern = command[command.index("-i") + 1]
                folder = os.path.dirname(pattern)
                links = [os.path.join(folder, f) for f in sorted(os.listdir(folder))]
                seen.append([os.path.basename(os.path.realpath(link)) for link in links])
            else:
                out = os.path.dirname(command[-1])
                for position, name in enumerate(seen[-1]):
                    Path(out, f"{position:06d}.png").write_text(name)

        return fake

    def test_every_frame_comes_back_under_its_own_name(self):
        for direction in ("forward", "backward"):
            with tempfile.TemporaryDirectory() as tmp:
                source, out = Path(tmp) / "in", Path(tmp) / "out"
                source.mkdir()
                names = [f"{i:05d}.jpg" for i in (0, 1, 2, 3, 7)]
                for name in names:
                    (source / name).write_bytes(b"x")
                seen = []
                n = efc.roundtrip(str(source), str(out), direction, run=self._fake_codec(seen))
                self.assertEqual(n, 5)
                self.assertEqual(seen[0], names if direction == "forward" else names[::-1])  # the order coded
                self.assertEqual(sorted(os.listdir(out)), [name.replace(".jpg", ".png") for name in names])
                for name in names:  # whatever the order coded, a frame returns to its own place
                    self.assertEqual((out / name.replace(".jpg", ".png")).read_text(), name)

    def test_a_lost_frame_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "in"
            source.mkdir()
            for i in range(3):
                (source / f"{i}.png").write_bytes(b"x")

            def drops_one(command):
                if not command[-1].endswith(".mp4"):
                    Path(os.path.dirname(command[-1]), "000000.png").write_text("only one")

            with self.assertRaisesRegex(RuntimeError, "3 frames went in and 1 came out"):
                efc.roundtrip(str(source), str(Path(tmp) / "out"), run=drops_one)

    def test_the_encoder_is_told_the_frame_rate_and_the_colour_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "in"
            source.mkdir()
            for i in range(3):
                (source / f"{i}.png").write_bytes(b"x")
            commands = []

            def fake(command):
                commands.append(list(command))
                if not command[-1].endswith(".mp4"):
                    for position in range(3):
                        Path(os.path.dirname(command[-1]), f"{position:06d}.png").write_text("x")

            efc.roundtrip(str(source), str(Path(tmp) / "out"), fps=10.0, codec=["-c:v", "x"], run=fake)
            encode, decode = commands
            self.assertEqual(encode[encode.index("-framerate") + 1], "10.0")
            self.assertLess(encode.index("-framerate"), encode.index("-i"))  # an input option
            self.assertEqual(encode[encode.index("-vf") + 1], f"{efc.EVEN_SIZE},{efc.COLOUR}")
            self.assertEqual(encode[-4:-1], ["-c:v", "x", "-an"])
            self.assertEqual(decode[decode.index("-vf") + 1], efc.COLOUR)
            self.assertIn("accurate_rnd", efc.COLOUR)

    def test_counter_frames_show_their_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            for number in (0, 1, 2, 5, 103, 255, 256, 40000, 65535):
                path = os.path.join(tmp, f"{number}.png")
                efc.counter_frame(number).save(path)
                self.assertEqual(efc.read_counter(path), number)
                with Image.open(path) as image:
                    self.assertEqual(image.size, (64, 64))
            # a lossy copy still reads: blocks are judged by their mean
            noisy = np.asarray(efc.counter_frame(1234), dtype=np.float64)
            noisy = noisy + np.random.default_rng(0).normal(0, 40, size=noisy.shape)
            Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8)).save(os.path.join(tmp, "noisy.png"))
            self.assertEqual(efc.read_counter(os.path.join(tmp, "noisy.png")), 1234)

    def _copying_codec(self, place=lambda position, n: position):
        """Stands in for ffmpeg: "decodes" coded position k as the frame that
        was coded at position place(k, n)."""
        coded = []

        def fake(command):
            if command[-1].endswith(".mp4"):
                folder = os.path.dirname(command[command.index("-i") + 1])
                coded[:] = [os.path.realpath(os.path.join(folder, f)) for f in sorted(os.listdir(folder))]
            else:
                out = os.path.dirname(command[-1])
                for position in range(len(coded)):
                    shutil.copy(coded[place(position, len(coded))], os.path.join(out, f"{position:06d}.png"))

        return fake

    def test_the_self_test_passes_a_codec_that_keeps_every_frame_in_place(self):
        for direction in ("forward", "backward"):
            tested = efc.self_test([7, 3, 7, 12], direction, 24.0, ["-c:v", "x"], run=self._copying_codec())
            self.assertEqual(tested, [3, 7, 12])

    def test_the_self_test_codes_in_the_direction_of_the_copy(self):
        for direction, first in (("forward", 0), ("backward", 8)):
            shown = []

            def fake(command, inner=self._copying_codec()):
                if command[-1].endswith(".mp4"):
                    folder = os.path.dirname(command[command.index("-i") + 1])
                    shown.append(efc.read_counter(os.path.join(folder, sorted(os.listdir(folder))[0])))
                inner(command)

            efc.self_test([9], direction, 24.0, ["-c:v", "x"], run=fake)
            self.assertEqual(shown, [first])  # the frame the encoder is given first

    def test_the_self_test_catches_a_dropped_and_a_repeated_frame(self):
        def drop_and_repeat(position, n):  # frame 4 is lost and frame 6 shown twice: the count is right
            return (list(range(4)) + [5, 6, 6] + list(range(7, n)))[position]

        for direction in ("forward", "backward"):
            with self.assertRaisesRegex(RuntimeError, "2 came back in another place"):
                efc.self_test([10], direction, 24.0, ["-c:v", "x"], run=self._copying_codec(drop_and_repeat))
        with self.assertRaisesRegex(RuntimeError, "self-test failed"):  # two frames change places
            swapped = self._copying_codec(lambda position, n: {2: 3, 3: 2}.get(position, position))
            efc.self_test([10], "forward", 24.0, ["-c:v", "x"], run=swapped)
        # a codec that undoes the reversal twice would return the frames backward
        with self.assertRaisesRegex(RuntimeError, "self-test failed"):
            efc.self_test([10], "forward", 24.0, ["-c:v", "x"], run=self._copying_codec(lambda k, n: n - 1 - k))

    def test_missing_ffmpeg_is_said_plainly(self):
        with self.assertRaises(SystemExit) as raised:
            efc.ffmpeg_version("no-such-ffmpeg-program")
        self.assertIn("ffmpeg", str(raised.exception))


@unittest.skipUnless(HAS_FFMPEG, "needs the ffmpeg program")
class TestWithFfmpeg(unittest.TestCase):
    def test_forward_and_backward_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_video(root / "in", n_frames=12)
            for direction in ("forward", "backward"):
                self.assertEqual(efc.roundtrip(str(root / "in"), str(root / direction), direction), 12)
            originals = [_pixels(root / "in" / f"{t:05d}.jpg") for t in range(12)]
            copies = {}
            for direction in ("forward", "backward"):
                names = sorted(os.listdir(root / direction))
                self.assertEqual(names, [f"{t:05d}.png" for t in range(12)])
                copies[direction] = [_pixels(root / direction / name) for name in names]
                for t, frame in enumerate(copies[direction]):  # each copy shows its own frame, not a neighbour
                    errors = [np.mean((frame - original) ** 2) for original in originals]
                    self.assertEqual(int(np.argmin(errors)), t)
            # the same pictures, coded in opposite orders, are not the same pixels
            differs = [np.abs(a - b).max() > 0 for a, b in zip(copies["forward"], copies["backward"])]
            self.assertTrue(any(differs))

    def test_frames_coded_alone_do_not_depend_on_the_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_video(root / "in", n_frames=8, suffix=".png")
            codec = efc.encoder_arguments(gop=1, qp=23)
            for direction in ("forward", "backward"):
                efc.roundtrip(str(root / "in"), str(root / direction), direction, codec=codec)
            for t in range(8):
                np.testing.assert_array_equal(
                    _pixels(root / "forward" / f"{t:05d}.png"), _pixels(root / "backward" / f"{t:05d}.png")
                )
            # and it is a lossy copy, not the frames untouched
            change = _pixels(root / "forward" / "00003.png") - _pixels(root / "in" / "00003.png")
            self.assertGreater(np.abs(change).max(), 0)

    def test_the_colour_conversion_does_not_shift_the_picture(self):
        # a lossless encode: what is left is the conversion to 4:2:0 colour and back
        rng = np.random.default_rng(0)
        coarse = rng.integers(0, 256, size=(6, 8, 3), dtype=np.uint8)
        smooth = np.asarray(Image.fromarray(coarse).resize((64, 48), Image.BICUBIC))
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "in"
            source.mkdir()
            for t in range(6):
                Image.fromarray(np.roll(smooth, 3 * t, axis=1)).save(source / f"{t:05d}.png")
            efc.roundtrip(str(source), str(Path(tmp) / "out"), codec=efc.encoder_arguments(qp=0))
            change = np.stack(
                [_pixels(Path(tmp) / "out" / f"{t:05d}.png") - _pixels(source / f"{t:05d}.png") for t in range(6)]
            )
        self.assertLess(abs(change.mean()), 0.2)  # ffmpeg's fast conversion is darker by more than this
        self.assertLess(np.abs(change).mean(), 2.5)

    def test_the_self_test_with_ffmpeg(self):
        for direction in ("forward", "backward"):
            for codec in (efc.encoder_arguments(crf=35, bframes=3), efc.encoder_arguments(qp=30, gop=1)):
                self.assertEqual(efc.self_test([104, 3], direction, 24.0, codec), [3, 104])
        self.assertEqual(efc.self_test([40], "backward", 10.0, efc.encoder_arguments(crf=45)), [40])

    def test_odd_sizes_lose_a_column_and_a_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_video(root / "in", n_frames=4, h=49, w=65, suffix=".png")
            efc.roundtrip(str(root / "in"), str(root / "out"))
            self.assertEqual(Image.open(root / "out" / "00000.png").size, (64, 48))

    def test_a_davis_copy_is_read_as_davis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            davis, out = root / "DAVIS", root / "copy"
            (davis / "ImageSets" / "2017").mkdir(parents=True)
            (davis / "ImageSets" / "2017" / "val.txt").write_text("a\nb\n")
            for number, name in enumerate(("a", "b")):
                _write_video(davis / "JPEGImages" / "480p" / name, n_frames=6, seed=number)
            record = efc.main(["--davis", str(davis), "--out", str(out), "--direction", "backward", "--crf", "30"])
            self.assertEqual((record["videos"], record["frames"], record["direction"]), (2, 12, "backward"))
            self.assertIn("30", record["encoder_arguments"])
            self.assertEqual(json.loads((out / "copy.json").read_text()), record)
            self.assertEqual(record["self_test_frames"], [6])  # both videos have 6 frames
            self.assertIn("accurate_rnd", record["filters"]["decode"])
            self.assertEqual((out / "ImageSets" / "2017" / "val.txt").read_text(), "a\nb\n")
            files = run.frame_files(str(out), "b")
            self.assertEqual([Path(f).name for f in files], [f"{t:05d}.png" for t in range(6)])
            with self.assertRaises(SystemExit):  # a second copy is never written over the first
                efc.main(["--davis", str(davis), "--out", str(out)])
            # a failed self-test writes nothing
            with mock.patch.object(efc, "read_counter", lambda path: 0):
                with self.assertRaisesRegex(RuntimeError, "self-test failed"):
                    efc.main(["--davis", str(davis), "--out", str(root / "never")])
            self.assertFalse((root / "never").exists())

    def test_a_folder_of_videos(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_video(root / "in" / "clip0", n_frames=5, suffix=".png")
            (root / "in" / "index.json").write_text('{"clip0": {"sampled_indices": [0, 2, 4]}}')
            efc.main(["--frames", str(root / "in"), "--out", str(root / "out"), "--fps", "10"])
            self.assertEqual(len(os.listdir(root / "out" / "clip0")), 5)
            index = json.loads((root / "out" / "index.json").read_text())
            self.assertEqual(index["clip0"]["sampled_indices"], [0, 2, 4])
            self.assertEqual(json.loads((root / "out" / "copy.json").read_text())["fps"], 10.0)


if __name__ == "__main__":
    unittest.main()

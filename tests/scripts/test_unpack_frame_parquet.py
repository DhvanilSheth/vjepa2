# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""scripts/unpack_frame_parquet.py: videos stored as lists of images in
parquet files, unpacked into folders of frames (test S3 of
V3_STRING/EVAL_PROTOCOL.md)."""

import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from evals.input_format_study import arrow

_spec = importlib.util.spec_from_file_location(
    "unpack_frame_parquet", Path(__file__).resolve().parents[2] / "scripts" / "unpack_frame_parquet.py"
)
ufp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ufp)

HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None


def _image_bytes(value, kind="PNG", size=(12, 8)):
    buffer = io.BytesIO()
    Image.fromarray(np.full((size[1], size[0], 3), value, dtype=np.uint8)).save(buffer, format=kind)
    return buffer.getvalue()


def _row(video_id, values, **columns):
    frames = [{"bytes": _image_bytes(v), "path": f"{i}.png"} for i, v in enumerate(values)]
    return {"video_id": video_id, "frames": frames, **columns}


class TestRows(unittest.TestCase):
    def test_safe_name(self):
        self.assertEqual(ufp.safe_name("clip_01-a.b"), "clip_01-a.b")
        self.assertEqual(ufp.safe_name("../../etc/passwd"), "_.._etc_passwd")
        self.assertEqual(ufp.safe_name("a b/c\\d"), "a_b_c_d")
        self.assertEqual(ufp.safe_name("..."), "video")
        self.assertEqual(ufp.safe_name(""), "video")
        self.assertEqual(len(ufp.safe_name("x" * 500)), 80)
        for text in ("../x", "/abs", "..", ".hidden", "a/../../b"):
            name = ufp.safe_name(text)
            self.assertNotIn("/", name)
            self.assertFalse(name.startswith("."))

    def test_unpack(self):
        rows = [
            _row("ball", range(10, 26), frame_indices=list(range(0, 32, 2)), num_source_frames=32),
            _row("../ball", range(30, 46), frame_indices=list(range(16)), num_source_frames=16),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            index = ufp.unpack(iter(rows), str(out), log=None)
            self.assertEqual(sorted(os.listdir(out)), ["0000_ball", "0001__ball", "index.json"])
            self.assertEqual(sorted(os.listdir(tmp)), ["out"])  # nothing was written outside
            self.assertEqual(json.loads((out / "index.json").read_text()), index)
            self.assertEqual(index["0000_ball"]["frame_indices"], list(range(0, 32, 2)))
            self.assertEqual(index["0000_ball"]["num_source_frames"], 32)
            self.assertEqual(index["0001__ball"]["video_id"], "../ball")
            frames = sorted(os.listdir(out / "0000_ball"))
            self.assertEqual(frames, [f"{i:05d}.png" for i in range(16)])
            # the frames are in stored order
            self.assertEqual(int(np.asarray(Image.open(out / "0000_ball" / "00003.png"))[0, 0, 0]), 13)
            # and the probe's reader takes the folder as a test set
            videos = arrow.read_frame_set(str(out))
            self.assertEqual(videos[0]["source_frames"], list(range(0, 32, 2)))

    def test_a_longer_video_with_sampled_frames(self):
        picks = [int(round(i * 23 / 15)) for i in range(16)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            ufp.unpack(iter([_row("chaos", range(24), num_frames=24, sampled_indices=picks)]), str(out), log=None)
            self.assertEqual(len(os.listdir(out / "0000_chaos")), 24)
            video = arrow.read_frame_set(str(out))[0]
            self.assertEqual(video["source_frames"], picks)

    def test_images_are_decoded_and_written_again(self):
        row = {"video_id": "j", "frames": [{"bytes": _image_bytes(90, kind="JPEG"), "path": "x.jpg"}] * 2}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            ufp.unpack(iter([row]), str(out), log=None)
            with Image.open(out / "0000_j" / "00000.png") as image:
                self.assertEqual(image.format, "PNG")

    def test_every_plain_column_is_kept(self):
        row = _row(
            "a", range(16), direction="reversed", score=0.5, flag=True, weights=[0.5, 1.0],
            nested={"x": 1}, words=["a", "b"], long="x" * 1000,
        )  # fmt: skip
        with tempfile.TemporaryDirectory() as tmp:
            entry = ufp.unpack(iter([row]), str(Path(tmp) / "out"), log=None)["0000_a"]
        self.assertEqual(entry["direction"], "reversed")
        self.assertEqual((entry["score"], entry["flag"], entry["weights"]), (0.5, True, [0.5, 1.0]))
        self.assertEqual(len(entry["long"]), ufp.MAX_TEXT)
        kept = {"video_id", "frames", "direction", "score", "flag", "weights", "long", "columns_not_kept"}
        self.assertEqual(set(entry), kept)
        self.assertEqual(entry["columns_not_kept"], ["nested", "words"])
        self.assertEqual(entry["frames"], 16)  # the count, never the images
        self.assertIs(entry["flag"], True)

    def test_what_cannot_be_kept_is_named(self):
        row = _row("a", range(16), gap=float("nan"), blob=b"xy", marks=[1.0, float("inf")], empty=None, ok=3)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            entry = ufp.unpack(iter([row]), str(out), log=None)["0000_a"]
            self.assertEqual(entry["columns_not_kept"], ["gap", "blob", "marks"])  # an empty column is not named
            self.assertEqual(entry["ok"], 3)
            text = (out / "index.json").read_text()
            self.assertNotIn("NaN", text)
            self.assertNotIn("Infinity", text)
        self.assertNotIn("columns_not_kept", ufp.write_row(_row("b", range(2), n=1), 0, tempfile.mkdtemp())[1])

    def test_long_lists_and_long_names_are_cut_or_left_out(self):
        row = _row("a", range(3), **{"n" * 500: 1, "many": list(range(5)), "few": list(range(4))})
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(ufp, "MAX_FRAMES", 4):
                entry = ufp.unpack(iter([row]), str(Path(tmp) / "out"), log=None)["0000_a"]
        self.assertEqual(entry["few"], [0, 1, 2, 3])
        self.assertEqual(entry["columns_not_kept"], ["many"])
        self.assertIn("n" * ufp.MAX_TEXT, entry)
        self.assertNotIn("n" * (ufp.MAX_TEXT + 1), entry)

    def test_the_columns_that_name_the_frames_must_be_kept(self):
        for column in ("sampled_indices", "frame_indices"):
            for bad in ([0, None, 2], [0.5, 1.0], "0,1,2", [[0, 1]]):
                with tempfile.TemporaryDirectory() as tmp:
                    with self.assertRaisesRegex(ValueError, column, msg=str(bad)):
                        ufp.unpack(iter([_row("a", range(3), **{column: bad})]), str(Path(tmp) / "out"), log=None)

    def test_only_png_and_jpeg_are_decoded(self):
        for kind, wanted in (("PNG", True), ("JPEG", True), ("BMP", False), ("GIF", False), ("TIFF", False)):
            row = {"video_id": "a", "frames": [{"bytes": _image_bytes(50, kind=kind), "path": "x"}]}
            with tempfile.TemporaryDirectory() as tmp:
                if wanted:
                    ufp.unpack(iter([row]), str(Path(tmp) / "out"), log=None)
                else:
                    with self.assertRaisesRegex(ValueError, "not a PNG or JPEG", msg=kind):
                        ufp.unpack(iter([row]), str(Path(tmp) / "out"), log=None)

    def test_a_huge_image_is_refused_before_it_is_decoded(self):
        row = {"video_id": "a", "frames": [{"bytes": _image_bytes(0, size=(40, 30)), "path": "x"}]}
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(ufp, "MAX_PIXELS", 40 * 30):
                ufp.unpack(iter([row]), str(Path(tmp) / "fits"), log=None)
            with mock.patch.object(ufp, "MAX_PIXELS", 40 * 30 - 1):
                with self.assertRaisesRegex(ValueError, "40 x 30 pixels"):
                    ufp.unpack(iter([row]), str(Path(tmp) / "too_large"), log=None)
                self.assertEqual(os.listdir(Path(tmp) / "too_large" / "0000_a"), [])

    def test_a_row_with_too_many_frames_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(ufp, "MAX_FRAMES", 3):
                ufp.unpack(iter([_row("a", range(3))]), str(Path(tmp) / "fits"), log=None)
                with self.assertRaisesRegex(ValueError, "4 frames"):
                    ufp.unpack(iter([_row("a", range(4))]), str(Path(tmp) / "too_many"), log=None)

    def test_bad_rows_are_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                ufp.unpack(iter([{"video_id": "a", "frames": []}]), str(Path(tmp) / "a"), log=None)
            with self.assertRaises(ValueError):
                row = {"video_id": "a", "frames": [{"bytes": None, "path": "x"}]}
                ufp.unpack(iter([row]), str(Path(tmp) / "b"), log=None)
            with self.assertRaises(Exception):  # not an image
                row = {"video_id": "a", "frames": [{"bytes": b"not an image", "path": "x"}]}
                ufp.unpack(iter([row]), str(Path(tmp) / "c"), log=None)
            with self.assertRaises(SystemExit):
                ufp.unpack(iter([]), str(Path(tmp) / "d"), log=None)

    def test_an_existing_copy_is_never_written_over(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            ufp.unpack(iter([_row("a", range(16))]), str(out), log=None)
            with self.assertRaises(SystemExit):
                ufp.unpack(iter([_row("a", range(16))]), str(out), log=None)


@unittest.skipUnless(HAS_PYARROW, "needs pyarrow")
class TestParquet(unittest.TestCase):
    def test_files_as_hugging_face_stores_them(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        image = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
        schema = pa.schema(
            [
                ("video_id", pa.string()),
                ("frames", pa.list_(image)),
                ("frame_indices", pa.list_(pa.int32())),
                ("num_source_frames", pa.int32()),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for part in range(2):  # two files of three rows each
                rows = [
                    _row(f"v{part}{i}", range(16), frame_indices=list(range(16)), num_source_frames=16)
                    for i in range(3)
                ]
                pq.write_table(pa.Table.from_pylist(rows, schema=schema), root / f"test-0000{part}-of-00002.parquet")
            files = [str(root / f"test-0000{part}-of-00002.parquet") for part in (1, 0)]
            index = ufp.main(["--parquet", *files, "--out", str(root / "out")])
            # rows keep the order of the dataset whatever order the files were named in
            self.assertEqual(list(index), [f"{n:04d}_v{n // 3}{n % 3}" for n in range(6)])
            self.assertEqual(index["0004_v11"]["frame_indices"], list(range(16)))
            self.assertEqual(len(arrow.read_frame_set(str(root / "out"))), 6)
            self.assertEqual(index["0004_v11"]["num_source_frames"], 16)
            size = ufp.largest_row_group(files)
            self.assertGreater(size, 500)  # three rows of 16 small images
            self.assertLess(size, 10**6)
            # the largest group, not all of them together: the two files are of one size
            self.assertEqual(size, ufp.largest_row_group(files[:1]))


if __name__ == "__main__":
    unittest.main()

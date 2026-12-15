"""The TAP-Vid reader loads a table of arrays and nothing else."""
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

from evals.input_format_study import tapvid


def _table(frames=12, points=5, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "dog": {
            "video": rng.integers(0, 255, (frames, 8, 8, 3), dtype=np.uint8),
            "points": rng.random((points, frames, 2), dtype=np.float32),
            "occluded": rng.random((points, frames)) < 0.3,
        }
    }


def _write(path, value):
    with open(path, "wb") as handle:
        pickle.dump(value, handle)
    return str(path)


def test_a_table_of_arrays_is_read_back_unchanged(tmp_path):
    table = _table()
    read = tapvid.load(_write(tmp_path / "t.pkl", table))
    assert list(read) == ["dog"]
    for field, value in table["dog"].items():
        assert read["dog"][field].dtype == value.dtype
        np.testing.assert_array_equal(read["dog"][field], value)


class _Runs:
    def __reduce__(self):
        return (os.system, ("echo should-not-run",))


def test_a_file_that_would_run_a_command_is_refused(tmp_path, capfd):
    with pytest.raises(pickle.UnpicklingError, match="refused"):
        tapvid.load(_write(tmp_path / "bad.pkl", {"dog": _Runs()}))
    assert "should-not-run" not in capfd.readouterr().out


def test_a_command_hidden_in_an_array_of_objects_is_refused(tmp_path):
    hidden = np.empty(1, dtype=object)
    hidden[0] = _Runs()
    with pytest.raises(pickle.UnpicklingError, match="refused"):
        tapvid.load(_write(tmp_path / "bad.pkl", {"dog": {"points": hidden}}))


@pytest.mark.parametrize(
    "value",
    [[1, 2], {}, {"dog": [1, 2]}, {"dog": {"points": "text"}}, {3: {"points": np.zeros(2)}},
     {"dog": {"points": np.array(["a", "b"])}}],
)
def test_anything_that_is_not_a_table_of_number_arrays_is_refused(tmp_path, value):
    with pytest.raises(ValueError):
        tapvid.load(_write(tmp_path / "odd.pkl", value))


def test_a_label_needs_the_point_visible_at_both_ends():
    occluded = np.array([[False, False, True, False, False, False]])
    usable = tapvid.usable_labels(np.zeros((1, 6, 2)), occluded, gap=2)
    assert usable.tolist() == [[False, True, False, True]]


def test_displacement_is_the_distance_over_the_gap():
    points = np.zeros((1, 5, 2))
    points[0, :, 0] = [0.0, 0.1, 0.2, 0.3, 0.4]
    np.testing.assert_allclose(tapvid.displacement(points, gap=3), [[0.3, 0.3]])


def test_the_file_runs_by_path_in_an_isolated_interpreter(tmp_path):
    path = _write(tmp_path / "t.pkl", _table(frames=12))
    script = os.path.join(os.path.dirname(tapvid.__file__), "tapvid.py")
    done = subprocess.run([sys.executable, "-I", script, path], capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert "1 videos" in done.stdout and "usable labels in all:" in done.stdout
    assert "dog.points: shape (5, 12, 2)" in done.stdout


def test_describe_counts_the_usable_labels():
    lines = []
    table = _table(frames=10, points=4)
    tapvid.describe(table, gap=6, out=lines.append)
    usable = tapvid.usable_labels(table["dog"]["points"], table["dog"]["occluded"], 6)
    assert lines[-1] == f"usable labels in all: {int(usable.sum())}"


def _robotap_file(path, extra=None):
    """A file as RoboTAP writes it: the video is an array of a class named
    mediapy._VideoArray.  The class exists only while the file is written."""
    import types

    module = types.ModuleType("mediapy")

    class _VideoArray(np.ndarray):
        pass

    _VideoArray.__module__, _VideoArray.__qualname__ = "mediapy", "_VideoArray"
    module._VideoArray = _VideoArray
    if extra is not None:
        extra.__module__ = "mediapy"
        setattr(module, extra.__qualname__, extra)
    table = _table()
    plain = table["dog"]["video"].copy()
    table["dog"]["video"] = plain.view(_VideoArray)
    if extra is not None:
        table["dog"]["note"] = extra()
    sys.modules["mediapy"] = module
    try:
        _write(path, table)
    finally:
        del sys.modules["mediapy"]
    return str(path), plain


def test_a_robotap_video_is_read_as_a_plain_array_without_its_library(tmp_path):
    path, plain = _robotap_file(tmp_path / "r.pkl")
    assert b"mediapy" in open(path, "rb").read() and "mediapy" not in sys.modules
    read = tapvid.load(path)
    assert type(read["dog"]["video"]) is np.ndarray and read["dog"]["video"].dtype == np.uint8
    np.testing.assert_array_equal(read["dog"]["video"], plain)
    assert "mediapy" not in sys.modules  # nothing was imported to read it


def test_no_other_name_of_that_library_is_let_through(tmp_path):
    class VideoMetadata:
        pass

    VideoMetadata.__qualname__ = "VideoMetadata"
    path, _ = _robotap_file(tmp_path / "r.pkl", extra=VideoMetadata)
    with pytest.raises(pickle.UnpicklingError, match="refused: the file asks for mediapy.VideoMetadata"):
        tapvid.load(path)


def test_the_stand_in_is_numpys_array_and_nothing_else():
    assert tapvid.STAND_INS == {("mediapy", "_VideoArray"): np.ndarray}


def test_describe_sums_up_the_lengths_of_the_videos():
    lines = []
    table = _table(frames=10, points=4)
    table["cat"] = _table(frames=30, points=4, seed=1)["dog"]
    tapvid.describe(table, gap=6, out=lines.append)
    assert lines[-2].startswith("frames per video: least 10, median 20, most 30; median over videos of the median move:")


def _two_files(tmp_path):
    """One file as RoboTAP writes it and one plain file, with three videos between them."""
    first, plain = _robotap_file(tmp_path / "a.pkl")
    others = {"cat": _table(frames=20, seed=1)["dog"], "emu": _table(frames=9, points=2, seed=2)["dog"]}
    second = _write(tmp_path / "b.pkl", others)
    table = {"dog": {**_table()["dog"], "video": plain}, **others}
    return [first, second], table


def test_unpacked_files_read_back_as_the_same_table_with_the_frames_left_on_disk(tmp_path):
    paths, table = _two_files(tmp_path)
    said = []
    names = tapvid.unpack(paths, str(tmp_path / "folder"), out=said.append)
    assert names == ["dog", "cat", "emu"] and len(said) == 2 and said[-1].endswith("3 in all")
    read = tapvid.load(str(tmp_path / "folder"))  # `load` takes the folder as it takes a file
    assert list(read) == names
    for name, record in table.items():
        assert set(read[name]) == {"points", "occluded", "video"}
        for field, value in record.items():
            assert read[name][field].dtype == value.dtype
            np.testing.assert_array_equal(read[name][field], value)
        video = read[name]["video"]
        assert isinstance(video, np.memmap) and not video.flags.writeable
        assert not isinstance(read[name]["points"], np.memmap)
    assert "mediapy" not in sys.modules


def test_unpack_refuses_a_name_in_two_files_and_a_folder_that_is_not_empty(tmp_path):
    paths, _ = _two_files(tmp_path)
    with pytest.raises(ValueError, match="cat is in two of the files"):
        tapvid.unpack([paths[1], paths[1]], str(tmp_path / "twice"), out=lambda line: None)
    # what was written before the refusal is not read as a finished folder
    with pytest.raises(ValueError, match="no names.json"):
        tapvid.load(str(tmp_path / "twice"))
    with pytest.raises(ValueError, match="is not empty"):
        tapvid.unpack(paths, str(tmp_path / "twice"), out=lambda line: None)
    with pytest.raises(ValueError, match="no points, occluded and video"):
        tapvid.unpack([_write(tmp_path / "c.pkl", {"owl": {"points": np.zeros((1, 8, 2))}})], str(tmp_path / "part"))


def test_a_folder_holds_no_pickle_that_is_read(tmp_path, capfd):
    paths, _ = _two_files(tmp_path)
    folder = tmp_path / "folder"
    tapvid.unpack(paths, str(folder), out=lambda line: None)
    hidden = np.empty(1, dtype=object)
    hidden[0] = _Runs()
    np.save(folder / "0001_points.npy", hidden, allow_pickle=True)
    with pytest.raises(ValueError):
        tapvid.load(str(folder))
    assert "should-not-run" not in capfd.readouterr().out


@pytest.mark.parametrize("names", ['{"dog": 1}', "[]", '["dog", "dog", "emu"]', '["dog", 3, "emu"]'])
def test_a_list_of_names_that_is_not_one_is_refused(tmp_path, names):
    paths, _ = _two_files(tmp_path)
    folder = tmp_path / "folder"
    tapvid.unpack(paths, str(folder), out=lambda line: None)
    (folder / "names.json").write_text(names)
    with pytest.raises(ValueError, match="expected a list of video names"):
        tapvid.load(str(folder))


def test_text_in_place_of_numbers_in_a_folder_is_refused(tmp_path):
    paths, _ = _two_files(tmp_path)
    folder = tmp_path / "folder"
    tapvid.unpack(paths, str(folder), out=lambda line: None)
    np.save(folder / "0002_occluded.npy", np.array(["a", "b"]))
    with pytest.raises(ValueError, match="is not an array of numbers"):
        tapvid.load(str(folder))


def test_unpacking_and_describing_run_by_path_in_an_isolated_interpreter(tmp_path):
    paths, _ = _two_files(tmp_path)
    script = os.path.join(os.path.dirname(tapvid.__file__), "tapvid.py")
    folder = str(tmp_path / "folder")
    done = subprocess.run([sys.executable, "-I", script, "--unpack", folder, *paths], capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert "3 in all" in done.stdout
    done = subprocess.run([sys.executable, "-I", script, folder], capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert "3 videos" in done.stdout and "frames per video: least 9, median 12, most 20" in done.stdout
    done = subprocess.run([sys.executable, "-I", script, "--unpack", folder], capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode != 0  # a folder and no file: the usage text, nothing written

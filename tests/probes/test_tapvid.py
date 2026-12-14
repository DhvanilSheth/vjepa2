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

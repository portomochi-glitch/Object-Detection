import pytest
import torch

from sarvd.resume import archive_run, atomic_save, check_mode, ultralytics_resumable


def test_check_mode():
    assert check_mode(None) == "auto" and check_mode("true") == "force" and check_mode("fresh") == "fresh"
    with pytest.raises(ValueError):
        check_mode("sometimes")


def test_atomic_save_and_archive(tmp_path):
    run = tmp_path / "run"
    (run / "weights").mkdir(parents=True)
    atomic_save({"a": 1}, run / "weights" / "last.pt")
    assert torch.load(run / "weights" / "last.pt")["a"] == 1
    assert not (run / "weights" / "last.pt.tmp").exists()
    dst = archive_run(run)
    assert dst.exists() and not run.exists() and dst.name.startswith("run_old_")


def test_ultralytics_resumable(tmp_path):
    w = tmp_path / "weights"
    w.mkdir()
    torch.save({"epoch": 4, "optimizer": {"x": 1}, "train_args": {"epochs": 10}}, w / "last.pt")
    ck, done, total = ultralytics_resumable(tmp_path)
    assert (done, total) == (5, 10)
    torch.save({"epoch": -1, "optimizer": None}, w / "last.pt")  # finished (stripped)
    assert ultralytics_resumable(tmp_path) is None
    (w / "last.pt").write_bytes(b"truncated")  # cut mid-write -> falls back to best.pt
    torch.save({"epoch": 2, "optimizer": {"x": 1}, "train_args": {"epochs": 10}}, w / "best.pt")
    assert ultralytics_resumable(tmp_path)[1] == 3

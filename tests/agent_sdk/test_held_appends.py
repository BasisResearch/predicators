"""Tests for holding the lines that forked children append to files."""

import builtins
from pathlib import Path
from typing import Any, Iterator, List

import pytest

from predicators.agent_sdk import held_appends
from predicators.agent_sdk.parallel_rollouts import \
    parallel_rollouts_available, run_forked_rollouts

# pylint: disable=consider-using-with,unspecified-encoding


@pytest.fixture(name="real_opens")
def _real_opens(monkeypatch: Any) -> Iterator[List[str]]:
    """Hold appends during the test; yields the mode of each real opening."""
    modes: List[str] = []
    real = builtins.open

    def counted(file: Any, *args: Any, **kwargs: Any) -> Any:
        modes.append(args[0] if args else "r")
        return real(file, *args, **kwargs)

    monkeypatch.setattr(held_appends, "_REAL_OPEN", counted)
    held_appends.hold()
    try:
        yield modes
    finally:
        held_appends.save()
        builtins.open = real


def test_many_appends_are_saved_once(tmp_path: Path,
                                     real_opens: List[str]) -> None:
    """A line appended at every step costs one check and one save, after what
    the file already held, also when the caller never closes it."""
    path = tmp_path / "debug.txt"
    path.write_text("before\n")
    for i in range(100):
        with open(path, "a") as f:
            print("step", i, file=f)
    open(str(path), "a", encoding="utf-8").write("né\n")
    assert path.read_text() == "before\n"
    held_appends.save()
    assert path.read_text(
        encoding="utf-8") == "before\n" + "".join(f"step {i}\n"
                                                  for i in range(100)) + "né\n"
    assert real_opens == ["a", "ab"]


def test_a_reader_sees_held_text(tmp_path: Path,
                                 real_opens: List[str]) -> None:
    """Opening the file in another mode, or asking where it ends, saves the
    held text first; an overwrite replaces it."""
    path = tmp_path / "debug.txt"
    with open(path, "a") as f:
        assert f.tell() == 0
        f.writelines(["one\n", "two\n"])
        assert f.tell() == 8
        f.write("three\n")
    with open(path) as f:
        assert f.read() == "one\ntwo\nthree\n"
    with open(path, "a") as f:
        f.write("four\n")
    with open(path, "w") as f:
        f.write("new\n")
    with open(path, "a") as f:
        f.write("end\n")
    held_appends.save()
    assert path.read_text() == "new\nend\n"
    assert "w" in real_opens


def test_errors_reach_the_caller(tmp_path: Path,
                                 real_opens: List[str]) -> None:
    """A missing folder, unencodable text and a closed file raise as they do
    without holding."""
    del real_opens
    with pytest.raises(FileNotFoundError):
        open(tmp_path / "missing" / "debug.txt", "a")
    with open(tmp_path / "debug.txt", "a", encoding="ascii") as f:
        with pytest.raises(UnicodeEncodeError):
            f.write("né")
        f.write("ok")
    with pytest.raises(ValueError):
        f.write("late")


def test_forked_children_save_their_lines(tmp_path: Path) -> None:
    """Every child's lines reach the file, together, before its result does,
    whether or not its job fails; the parent's ``open`` is untouched."""
    if not parallel_rollouts_available():
        pytest.skip("fork not available on this platform")
    path = tmp_path / "debug.txt"
    before = builtins.open

    def make_job(i: int) -> Any:

        def job() -> int:
            for step in range(50):
                with open(path, "a") as f:
                    f.write(f"{i} {step}\n")
            if i == 2:
                raise RuntimeError("boom")
            return i

        return job

    out = run_forked_rollouts([make_job(i) for i in range(4)],
                              max_workers=4,
                              label="test")
    assert out == [0, 1, None, 3]
    assert builtins.open is before
    lines = [line.split() for line in path.read_text().splitlines()]
    assert len(lines) == 200
    for start in range(0, 200, 50):
        block = lines[start:start + 50]
        assert len({i for i, _step in block}) == 1
        assert [int(step) for _i, step in block] == list(range(50))

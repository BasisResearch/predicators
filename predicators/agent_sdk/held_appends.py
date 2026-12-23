"""Hold the lines a forked child appends to files, and save them in one go.

An agent's model may log to a file from its step function: open for append,
write a line, close, at every simulation step. On a network disk each of
those takes milliseconds, and the forked children of a wave wait for one
another there, so a fit of a few minutes can take over an hour. Between
:func:`hold` and :func:`save`, text that this process appends through the
built-in ``open`` stays in memory, and each file is written once. The text
that ends up in the file is the same. Only appending is held: a file opened
in any other mode is opened as usual, after its held text is saved.
"""

import builtins
import io
import logging
import os
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

_REAL_OPEN = builtins.open
_APPEND_MODES = ("a", "at", "ta")
_ENCODINGS = (None, "utf-8", "utf8", "ascii")
# A file's held text is saved early once it passes this many bytes.
_MAX_HELD_BYTES = 1 << 20


class _HeldFile:
    """What this process appended to one file and has not saved yet."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._parts: List[bytes] = []
        self._size = 0

    def add(self, data: bytes) -> None:
        """Hold ``data``, after everything held before it."""
        self._parts.append(data)
        self._size += len(data)
        if self._size > _MAX_HELD_BYTES:
            self.save()

    def save(self) -> None:
        """Append the held text to the file."""
        if not self._parts:
            return
        data = b"".join(self._parts)
        self._parts, self._size = [], 0
        try:
            with _REAL_OPEN(self.path, "ab") as f:
                f.write(data)
        except OSError as e:
            logger.error("Could not append to %s: %s", self.path, e)


class _Appender(io.TextIOBase):
    """What ``open(path, "a")`` returns while appends are held."""

    def __init__(self, held: _HeldFile, name: Any, mode: str, encoding: str,
                 errors: str) -> None:
        super().__init__()
        self._held = held
        self.name = name
        self.mode = mode
        self._codec = (encoding, errors)

    @property
    def encoding(self) -> str:  # type: ignore[override]
        """The encoding the text is saved in."""
        return self._codec[0]

    def writable(self) -> bool:
        return True

    def write(self, s: str, /) -> int:
        if self.closed:  # pylint: disable=using-constant-test
            raise ValueError("I/O operation on closed file.")
        self._held.add(s.encode(*self._codec))
        return len(s)

    def tell(self) -> int:
        self._held.save()
        return os.path.getsize(self._held.path)


_HELD: Dict[str, _HeldFile] = {}


def _held_open(file: Any,
               mode: str = "r",
               buffering: int = -1,
               encoding: Any = None,
               errors: Any = None,
               newline: Any = None,
               closefd: bool = True,
               opener: Any = None) -> Any:
    """The built-in ``open``, except that appended text is held."""
    path = None
    if isinstance(file, (str, os.PathLike)):
        name = os.fspath(file)
        path = os.path.abspath(name) if isinstance(name, str) else None
    if path is None or mode not in _APPEND_MODES or buffering != -1 or \
            encoding not in _ENCODINGS or newline is not None or \
            opener is not None:
        if path in _HELD:
            _HELD[path].save()
        return _REAL_OPEN(file, mode, buffering, encoding, errors, newline,
                          closefd, opener)
    if path not in _HELD:
        # The first opening is real: it creates the file, and raises what
        # the caller would have seen (no such folder, no permission).
        real = _REAL_OPEN(file, mode, encoding=encoding, errors=errors)
        if not os.path.isfile(path):  # a device or a pipe
            return real
        real.close()
        _HELD[path] = _HeldFile(path)
    return _Appender(_HELD[path], file, mode, encoding or "utf-8", errors
                     or "strict")


def hold() -> None:
    """Hold what this process appends from now on.

    Only for a forked child, which must call :func:`save` before it
    exits.
    """
    _HELD.clear()
    builtins.open = _held_open


def save() -> None:
    """Append all held text to its files, and hold no more."""
    builtins.open = _REAL_OPEN
    for held in _HELD.values():
        held.save()
    _HELD.clear()

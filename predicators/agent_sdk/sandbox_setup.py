"""Sandbox directory scaffolding shared by the session managers.

Creates and populates the per-run sandbox (reference files, CLAUDE.md,
PreToolUse hook, git repo for Glob visibility) and owns the embedded
hook script. Prompt *text* lives in :mod:`sandbox_prompts`; this module
is filesystem and git.
"""
import json
import logging
import os
import pickle
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from predicators.agent_sdk.tools.sandbox_guard import \
    SANDBOX_ALLOWED_MODULES_PATTERN, SANDBOX_HIDDEN_MODULES_PATTERN, \
    SANDBOX_INTROSPECTION, SANDBOX_PYTHON_BYPASS_PATTERN, \
    SANDBOX_SHARED_DISKS, SANDBOX_SYSTEM_ROOTS, SANDBOX_UNAVAILABLE_SUFFIX

logger = logging.getLogger(__name__)

# Timeout for the git calls that make sandbox files Glob-visible.
GIT_TIMEOUT_S = 60

# ---------------------------------------------------------------------------
# Hook script that blocks Read/Write/Edit/Glob/Grep outside the sandbox.
# Python imports (via the PYTHONPATH mount) are NOT affected by this hook
# since they go through the Python interpreter, not Claude's built-in tools.
# ---------------------------------------------------------------------------

# NOTE: raw string so the embedded regex backslashes (\\s, \\.) survive
# verbatim. The Bash screening mirrors ``tools._screen_text_for_sandbox
# _escape`` (which guards ``run_python``); the shared constants are
# injected below so the two guards cannot drift on WHAT they block, only
# on how they anchor it (Python source vs. shell command strings).
# How a shell spells a path without writing it out. Both guards below hold
# this text: the hook for the agent's Bash commands, and the python guard
# for the commands a script starts.
_SHELL_PATHS = r'''
_VAR_RE = re.compile(r"\$(?:\{(\w+)[^}]*\}|(\w+))")
_PWD_RE = re.compile(r"\$\(\s*pwd\s*\)|`\s*pwd\s*`")
_HOME_RE = re.compile(r"""(?:^|(?<=[\s'"`(=:]))~[\w.-]*(?=/)""")
_QUOTED_RE = re.compile(r"""'[^']*'|"(?:\\.|[^"\\])*\"""")
# A bare ``/`` or ``~`` is a path only as the argument of a command that
# takes one: elsewhere it is a division, or a match in awk.
_WALK_RE = re.compile(
    r"\b(?:cd|pushd|find|fd|ls|du|tree|cat|cp|tar|rsync|grep|rg)\b"
    r"[^;&|\n]*?\s(~|/)(?=$|[\s;&|)'\"`])")
_BARE_CD_RE = re.compile(r"(?:^|[;&|(\n])\s*cd\s*(?=$|[;&|)\n])")


def expand_shell_paths(command, cwd):
    # ``command`` with ``~/``, ``$NAME`` and ``$(pwd)`` written out, for the
    # variables that hold paths. PATH stays: it only names programs.
    def value(match):
        name = match.group(1) or match.group(2)
        if name == "PWD":
            return cwd
        entries = [e for e in os.environ.get(name, "").split(os.pathsep)
                   if e.startswith("/")]
        if name == "PATH" or not entries:
            return match.group(0)
        return " ".join(entries)

    command = _PWD_RE.sub(lambda m: cwd, command)
    command = _VAR_RE.sub(value, command)
    return _HOME_RE.sub(lambda m: os.path.expanduser(m.group(0)), command)


def walked_root(command):
    # The home or the root directory when the command goes there by a bare
    # ``~``, ``/`` or ``cd``; else None.
    if not re.search(r"sh\s+-\w*c\b", command):
        command = _QUOTED_RE.sub("quoted", command)
    match = _WALK_RE.search(command)
    if match:
        return os.path.expanduser(match.group(1))
    return os.path.expanduser("~") if _BARE_CD_RE.search(command) else None
'''

_VALIDATE_SANDBOX_TEMPLATE = r'''#!/usr/bin/env python3
"""Sandbox PreToolUse guard.

Blocks built-in file tools (Read/Write/Edit/Glob/Grep) whose target path
resolves outside the sandbox, and heuristically screens Bash commands for
out-of-sandbox reads / predicators-source introspection. Best effort: a
determined script can still escape (env vars, subprocess, computed paths);
OS-level isolation is the hard boundary. Kept dependency-free so it stays
cheap to run on every tool call.
"""
import json
import os
import re
import sys

SYSTEM_ROOTS = __SYSTEM_ROOTS__
INTROSPECTION = __INTROSPECTION__
# Interpreter forms that would start a python without the sandbox's
# sitecustomize guard (see sandbox_setup.write_pyguard).
PYTHON_BYPASS_RE = re.compile(__PYTHON_BYPASS_PATTERN__)
PATH_RE = re.compile(r"""(?:^|(?<=[\s'"`(=]))((?:/|\.\.)[^\s'"`)<>|;:,]*)""")
# Hidden-implementation imports (e.g. inside `python -c`); the public
# authoring surface (predicators.structs / predicators.utils) stays
# importable. The module alternation is injected from tools.py.
# Anywhere in the command: a hidden module path has no legitimate use in
# a shell command, however it is imported (python -c, __import__,
# importlib), and the runtime guard is the real barrier behind this.
HIDDEN_IMPORT_RE = re.compile(r"(?<![\w.])" + __HIDDEN_MODULES_PATTERN__)
__SHELL_PATHS__

data = json.load(sys.stdin)
tool_name = data.get("tool_name", "")
tool_input = data.get("tool_input", {})
MOUNTS_FILE = "/proc/self/mounts"


def _mount_spellings(path):
    # Other mount points of the source holding ``path`` (one export
    # mounted twice, a bind mount): the same tree under other names,
    # which realpath cannot see through. Linux only; elsewhere the mount
    # table is absent and there is nothing to add.
    try:
        with open(MOUNTS_FILE, "r", encoding="utf-8") as f:
            rows = [line.split() for line in f]
    except OSError:
        return []
    mounts = [(r[1], r[0], r[2]) for r in rows if len(r) >= 3 and "/" in r[0]]
    holder = None
    for mnt, src, fs in mounts:
        if (path == mnt or path.startswith(mnt.rstrip("/") + "/")) and (
                holder is None or len(mnt) > len(holder[0])):
            holder = (mnt, src, fs)
    if holder is None:
        return []
    rel = path[len(holder[0].rstrip("/")):]
    return sorted(other.rstrip("/") + rel for other, src, fs in mounts
                  if other != holder[0] and (src, fs) == holder[1:])


# The sandbox is the directory this script guards: the one holding its
# .claude/, wherever the session has since cd'ed. Relative paths resolve
# against the session's working directory, which the hook input names.
_here = os.path.dirname(os.path.realpath(__file__))
sandbox = (os.path.dirname(_here)
           if os.path.basename(_here) == ".claude" else _here)
session_cwd = os.path.realpath(data.get("cwd") or sandbox)
SANDBOX_SPELLINGS = [sandbox] + _mount_spellings(sandbox)
try:
    _SANDBOX_STAT = os.stat(sandbox)
except OSError:
    _SANDBOX_STAT = None
# The mounts holding the sandbox count as real filesystem roots too.
REAL_ROOTS = tuple(SYSTEM_ROOTS) + tuple(
    r for r in {"/" + s.split(os.sep)[1] for s in SANDBOX_SPELLINGS}
    if len(r) > 1)


def _inside_by_inode(path):
    # True when ``path`` or one of its existing ancestors is the sandbox
    # directory itself, under any spelling of it.
    if _SANDBOX_STAT is None:
        return False
    cur = path
    while True:
        try:
            if os.path.samestat(os.stat(cur), _SANDBOX_STAT):
                return True
        except OSError:
            pass
        parent = os.path.dirname(cur)
        if parent == cur:
            return False
        cur = parent


def within(path):
    resolved = os.path.realpath(
        path if os.path.isabs(path) else os.path.join(session_cwd, path))
    return (any(resolved == s or resolved.startswith(s + os.sep)
                for s in SANDBOX_SPELLINGS) or _inside_by_inode(resolved))


def _real_path(token):
    # An absolute token names a real location when it starts with a known
    # root or when it, or an ancestor below "/", exists on disk; anything
    # else is printed data that merely looks like a path.
    if any(token == r or token.startswith(r + "/") for r in REAL_ROOTS):
        return True
    cur = token.rstrip("/")
    while cur and cur != "/":
        if os.path.lexists(cur):
            return True
        cur = os.path.dirname(cur)
    return False


def deny(reason):
    json.dump({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }, sys.stdout)
    sys.exit(0)


# File-path tools: validate the single target path (empty -> cwd, allow).
if tool_name in ("Read", "Write", "Edit", "Glob", "Grep"):
    key = "file_path" if tool_name in ("Read", "Write", "Edit") else "path"
    file_path = tool_input.get(key, "")
    if file_path and not within(file_path):
        deny("Blocked: " + file_path +
             " resolves outside the sandbox directory")
    sys.exit(0)

# Bash: heuristically screen the command string for escapes.
if tool_name == "Bash":
    command = tool_input.get("command", "")
    for needle in INTROSPECTION:
        if needle in command:
            deny("Blocked: '" + needle + "' may read predicators source "
                 "outside the sandbox; use ./reference/ and the MCP tools")
    if HIDDEN_IMPORT_RE.search(command):
        deny("Blocked: importing predicators env/ground-truth modules "
             "would expose implementation the sandbox hides; use "
             "./reference/ and the MCP tools")
    if PYTHON_BYPASS_RE.search(command):
        deny("Blocked: PYTHONPATH edits, env -i and the -S/-I/-E "
             "interpreter flags would start a python without the "
             "sandbox guard; run python3 plainly")
    walked = walked_root(command)
    if walked is not None and not within(walked):
        deny("Blocked: the command goes to '" + walked +
             "', outside the sandbox directory")
    for match in PATH_RE.finditer(expand_shell_paths(command, session_cwd)):
        token = match.group(1)
        if within(token):
            continue
        if token.startswith("/") and not _real_path(token):
            # Absolute but not a real filesystem path (printed data): skip.
            continue
        deny("Blocked: path '" + token +
             "' in the command resolves outside the sandbox directory")
    sys.exit(0)

# Anything else: allow.
sys.exit(0)
'''

VALIDATE_SANDBOX_SCRIPT = (_VALIDATE_SANDBOX_TEMPLATE.replace(
    "__SYSTEM_ROOTS__", repr(SANDBOX_SYSTEM_ROOTS)).replace(
        "__INTROSPECTION__", repr(SANDBOX_INTROSPECTION)).replace(
            "__HIDDEN_MODULES_PATTERN__",
            repr(SANDBOX_HIDDEN_MODULES_PATTERN)).replace(
                "__PYTHON_BYPASS_PATTERN__",
                repr(SANDBOX_PYTHON_BYPASS_PATTERN)).replace(
                    "__SHELL_PATHS__", _SHELL_PATHS))

# ---------------------------------------------------------------------------
# Python-level guard: a ``sitecustomize`` module that every python the
# agent starts from the sandbox loads through PYTHONPATH (the session's
# env, see ``pyguard_env``). Where the Bash hook screens command strings,
# this vetoes the interpreter's own import and open events, so a script
# cannot reach the hidden predicators modules, any predicators module
# off the allowlist (SANDBOX_ALLOWED_MODULES_PATTERN), their
# source, or the harness's run artifacts through computed paths or
# ``importlib``. Still best effort: it is not OS-level isolation.
# ---------------------------------------------------------------------------

PYGUARD_DIRNAME = os.path.join(".claude", "pyguard")

# Repo-relative directories a sandboxed python may never open: the hidden
# implementation, and where runs, checkpoints and datasets live.
HIDDEN_REPO_DIRS = (
    ".git",
    os.path.join("predicators", "envs"),
    os.path.join("predicators", "ground_truth_models"),
    "logs",
    "saved_approaches",
    "saved_datasets",
    "scripts",
    "tests",
    "docs",
)

_PYGUARD_TEMPLATE = r'''
"""Sandbox python guard, loaded as ``sitecustomize`` via PYTHONPATH.

Vetoes imports of the hidden predicators modules and of every predicators
module off the allowlist, reads of their source and of the harness's run
artifacts, reads of any predicators source outside the import system, and
child interpreters started without this guard. Raises ImportError /
PermissionError at the offending call.
"""
import importlib.util
import os
import re
import sys

HIDDEN_MODULE_RE = re.compile(__HIDDEN_MODULES_PATTERN__)
# The predicators modules a sandboxed python may import; no other module
# of the package loads here, whoever imports it.
ALLOWED_MODULE_RE = re.compile(__ALLOWED_MODULES_PATTERN__)
UNAVAILABLE_SUFFIX = __UNAVAILABLE_SUFFIX__
REPO_ROOT = __REPO_ROOT__
HIDDEN_DIRS = __HIDDEN_DIRS__
SHARED_DISKS = __SHARED_DISKS__
SANDBOX_DIR = __SANDBOX_DIR__
GUARD_DIR = __GUARD_DIR__
PYTHON_BYPASS_RE = re.compile(__PYTHON_BYPASS_PATTERN__)
MOUNTS_FILE = __MOUNTS_FILE__
# The environment of another process, which may hold credentials.
PROCESS_ENV_RE = re.compile(r"/proc/\d+(?:/task/\d+)?/environ")
__SHELL_PATHS__

def _mount_spellings(path):
    # Other mount points of the source holding ``path`` (one export
    # mounted twice, a bind mount): the same tree under other names,
    # which realpath cannot see through. Linux only; elsewhere the mount
    # table is absent and there is nothing to add.
    try:
        with open(MOUNTS_FILE, "r", encoding="utf-8") as f:
            rows = [line.split() for line in f]
    except OSError:
        return []
    mounts = [(r[1], r[0], r[2]) for r in rows if len(r) >= 3 and "/" in r[0]]
    holder = None
    for mnt, src, fs in mounts:
        if (path == mnt or path.startswith(mnt.rstrip("/") + "/")) and (
                holder is None or len(mnt) > len(holder[0])):
            holder = (mnt, src, fs)
    if holder is None:
        return []
    rel = path[len(holder[0].rstrip("/")):]
    return sorted(other.rstrip("/") + rel for other, src, fs in mounts
                  if other != holder[0] and (src, fs) == holder[1:])


def _root_spellings():
    # The repo can be reachable under several spellings (bind mounts,
    # symlinks realpath cannot see through): the one the harness ran
    # from, the one the installed package resolves to here, and every
    # other mount of the same source.
    roots = {REPO_ROOT}
    try:
        spec = importlib.util.find_spec("predicators")
        locations = list(spec.submodule_search_locations or []) if spec \
            else []
    except Exception:  # pylint: disable=broad-except
        locations = []
    for loc in locations:
        roots.add(os.path.dirname(os.path.realpath(loc)))
    for root in list(roots):
        roots.update(_mount_spellings(root))
    return sorted(roots)


def _under(path, prefix):
    return path == prefix or path.startswith(prefix + os.sep)


def _spellings(path):
    out = {path}
    for a in ROOTS:
        if _under(path, a):
            for b in ROOTS:
                out.add(b + path[len(a):])
    return sorted(out)


ROOTS = _root_spellings()
SANDBOX_PREFIXES = sorted(
    set(_spellings(SANDBOX_DIR)) | set(_mount_spellings(SANDBOX_DIR)))
DENY_PREFIXES = [
    p for d in HIDDEN_DIRS for p in _spellings(os.path.join(REPO_ROOT, d))
]
SOURCE_PREFIXES = _spellings(os.path.join(REPO_ROOT, "predicators"))


def _resolve(path):
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    elif not isinstance(path, str):
        path = os.fspath(path)
    return os.path.realpath(path)


def _ident(path):
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    return (st.st_dev, st.st_ino)


# The same directories by identity, for spellings the prefixes miss: a
# bind mount presents one tree under several paths and realpath cannot
# unify them, but the inode can.
IDENTS = [(ident, label) for label, paths in (
    ("sandbox", [SANDBOX_DIR]),
    ("deny", [os.path.join(REPO_ROOT, d) for d in HIDDEN_DIRS]),
    ("source", [os.path.join(REPO_ROOT, "predicators")]),
) for path in paths for ident in [_ident(path)] if ident is not None]
_INODE_CACHE = {}


def _classify_by_inode(path):
    # Walk up from the deepest existing ancestor; the deepest match wins,
    # so the sandbox (under the repo tree) beats the directories above it.
    cur = path
    chain = []
    label = None
    while True:
        if cur in _INODE_CACHE:
            label = _INODE_CACHE[cur]
            break
        chain.append(cur)
        ident = _ident(cur)
        if ident is not None:
            hit = [lbl for known, lbl in IDENTS if known == ident]
            if hit:
                label = hit[0]
                break
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    if len(_INODE_CACHE) > 4096:
        _INODE_CACHE.clear()
    for c in chain:
        if os.path.isdir(c):
            _INODE_CACHE[c] = label
    return label


def _classify(path):
    # 'sandbox', 'deny', 'source' or None; the sandbox (which lives under
    # the repo's logs/ tree) wins over the directories it sits in.
    for group, label in ((SANDBOX_PREFIXES, "sandbox"),
                         (DENY_PREFIXES, "deny"),
                         (SOURCE_PREFIXES, "source")):
        for prefix in group:
            if _under(path, prefix):
                return label
    label = _classify_by_inode(path) or _classify_other_checkout(path)
    if label is None and any(_under(path, d) for d in SHARED_DISKS) and \
            not any(_under(path, root) for root in ROOTS):
        return "deny"  # other runs, and this run's own logs
    return label


_CHECKOUTS = {}


def _classify_other_checkout(path):
    # 'deny' for the hidden parts of another checkout of the repo on this
    # machine: it holds the same code.
    cur = os.path.dirname(path)
    while cur != os.path.dirname(cur):
        if cur not in _CHECKOUTS:
            _CHECKOUTS[cur] = (os.path.isfile(os.path.join(cur, "setup.py"))
                               and os.path.isdir(
                                   os.path.join(cur, "predicators", "envs")))
        if _CHECKOUTS[cur]:
            if any(_under(path, os.path.join(cur, d))
                   for d in HIDDEN_DIRS + ["predicators"]):
                return "deny"
            return None
        cur = os.path.dirname(cur)
    return None


def _check_command(argv, cwd=None):
    # Veto a child process that would read what this python may not: the
    # guard does not follow it into ``cat`` or ``git``. A directory above
    # the repo counts too, since a search from there reads the repo.
    if isinstance(argv, (str, bytes)):
        argv = [argv]
    argv = [os.fsdecode(a) if isinstance(a, (bytes, os.PathLike)) else str(a)
            for a in argv]
    if PYTHON_BYPASS_RE.search(" ".join(argv)):
        raise PermissionError(
            "sandbox guard: child interpreters must keep the sandbox "
            "guard (no -S/-I/-E, env -i or PYTHONPATH edits)")
    base = _resolve(cwd if cwd is not None else os.getcwd())
    paths = [base]
    # The first word is the program, unless it is the whole command line.
    for arg in argv[1:] or argv:
        paths.append(arg)
        paths.extend(w for w in re.split(r"[\s'\"`();|&<>=,:]+",
                                         expand_shell_paths(arg, base))
                     if w.strip("/"))
        paths.append(walked_root(arg) or base)
    for path in paths:
        try:
            path = _resolve(os.path.join(base, path))
        except (OSError, ValueError):
            continue
        kind = _classify(path)
        if kind in ("deny", "source") or (kind is None and any(
                _under(root, path.rstrip(os.sep)) for root in ROOTS)):
            raise PermissionError(
                "sandbox guard: a child process may not use " + path +
                ", which is outside the sandbox; use ./reference/ and the "
                "tools")


def _check_module(name):
    # Veto a predicators module that is hidden or off the allowlist.
    if HIDDEN_MODULE_RE.match(name):
        raise ImportError(
            "sandbox guard: importing " + name + " would expose the "
            "hidden environment implementation; use ./reference/ and "
            "the tools")
    if (name == "predicators" or name.startswith("predicators.")) and \
            not ALLOWED_MODULE_RE.fullmatch(name):
        raise ImportError("sandbox guard: " + name + UNAVAILABLE_SUFFIX)


def _source_module(path):
    # The module a file of the predicators package holds (its source or
    # its cached bytecode), or None when the file is neither.
    rel = None
    for prefix in SOURCE_PREFIXES:
        if _under(path, prefix):
            rel = path[len(prefix):].strip(os.sep)
            break
    if rel is None:
        # A spelling the prefixes miss: walk up to the package directory.
        source = _ident(os.path.join(REPO_ROOT, "predicators"))
        names = []
        cur = path
        while source is not None:
            parent = os.path.dirname(cur)
            if parent == cur:
                return None
            names.append(os.path.basename(cur))
            if _ident(parent) == source:
                break
            cur = parent
        rel = os.sep.join(reversed(names))
    parts = rel.split(os.sep) if rel else []
    if not parts:
        return None
    leaf = parts.pop()
    if parts and parts[-1] == "__pycache__":
        parts.pop()
        leaf = leaf.split(".")[0]
    elif leaf.endswith(".py"):
        leaf = leaf[:-3]
    else:
        return None
    if leaf != "__init__":
        parts.append(leaf)
    return ".".join(["predicators"] + parts)


def _check_read(raw_path, importing=False):
    # Veto reads of the hidden directories, and of any predicators source
    # unless ``importing`` (the import machinery loading an allowed
    # module). ``importlib.import_module`` raises no import event, and a
    # spec built from a file path names the module as it likes, so the
    # file being loaded is checked against the allowlist here too.
    try:
        path = _resolve(raw_path)
    except (TypeError, ValueError):
        return
    kind = _classify(path)
    if kind == "deny" or PROCESS_ENV_RE.fullmatch(path):
        raise PermissionError("sandbox guard: " + path + " is outside the "
                              "sandbox and hidden from the agent")
    if kind == "source":
        module = _source_module(path) if importing else None
        if module is None:
            raise PermissionError(
                "sandbox guard: reading predicators source (" + path +
                ") is not allowed; use ./reference/ and the tools")
        _check_module(module)


def _importing():
    # True only for importlib's get_code -> get_data read of a module
    # (``io.open_code`` raises the "open" event straight from get_data).
    # loader.get_source, linecache and inspect reach get_data by other
    # routes and stay refused, so source lines cached for warnings or
    # tracebacks never pass either.
    try:
        caller = sys._getframe(2)
    except ValueError:
        # No Python frames yet: the interpreter opening the script named
        # on its command line. That read is not an import, and an
        # exception here would make ``python script.py`` fail to start.
        return False
    outer = caller.f_back
    return ("importlib._bootstrap_external" in caller.f_code.co_filename
            and caller.f_code.co_name == "get_data" and outer is not None
            and outer.f_code.co_name == "get_code")


def _guard(event, args):
    if event == "import":
        name = args[0]
        if isinstance(name, str):
            _check_module(name)
    elif event == "open":
        _check_read(args[0], _importing())
    elif event == "subprocess.Popen":
        env = args[3]
        _check_command(args[1], args[2])
        if env is not None:
            child_path = env.get("PYTHONPATH", "") if hasattr(
                env, "get") else ""
            if GUARD_DIR not in str(child_path).split(os.pathsep):
                raise PermissionError(
                    "sandbox guard: child processes must inherit "
                    "PYTHONPATH (it carries the sandbox guard)")
    elif event == "os.system":
        _check_command(["sh", args[0]])
    elif event in ("os.exec", "os.posix_spawn"):
        _check_command(args[1])
    elif event == "os.chdir" and not isinstance(args[0], int):
        _check_command(["cd", args[0]])
    elif event in ("os.link", "os.symlink", "os.rename"):
        _check_read(args[0])
    elif event in ("os.listdir", "os.scandir") and isinstance(
            args[0], (str, bytes, os.PathLike)):
        if _classify(_resolve(args[0])) == "deny":
            raise PermissionError("sandbox guard: this directory is hidden "
                                  "from the agent")


class _ModuleGate:
    # First finder on sys.meta_path. Every import spelling asks it,
    # ``importlib.import_module`` too, before any file lookup. So a
    # refused module gets the same message if its file exists or not.
    # The audit hook below stays the boundary: it still holds if a
    # script removes this finder.

    @staticmethod
    def find_spec(name, path=None, target=None):
        del path, target  # unused
        _check_module(name)


sys.meta_path.insert(0, _ModuleGate)
sys.addaudithook(_guard)
'''

_BASH_ENV_FILENAME = "bash_env.sh"
# What Claude Code signs in with. Its own process keeps them.
_CREDENTIAL_VARS = ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY",
                    "ANTHROPIC_AUTH_TOKEN")
_credentials: Dict[str, str] = {}


def session_credentials() -> Dict[str, str]:
    """What Claude Code signs in with, for the environment of its process.

    The first call takes it out of this process's environment, where the
    code of ``run_python`` and the agent's model file run. Later
    sessions of the process get the same values.
    """
    for name in _CREDENTIAL_VARS:
        value = os.environ.pop(name, None)
        if value is not None:
            _credentials[name] = value
    return dict(_credentials)


def pyguard_dir(sandbox_dir: str) -> str:
    """Where the sandbox's ``sitecustomize`` guard lives."""
    return os.path.join(os.path.realpath(sandbox_dir), PYGUARD_DIRNAME)


def pyguard_env(sandbox_dir: str) -> Dict[str, str]:
    """Environment overrides that load the guard into every python the agent
    starts: the guard directory first on ``PYTHONPATH``.

    Claude Code runs ``CLAUDE_ENV_FILE`` before each Bash command, and the
    file takes its credentials out of the command's environment, and the
    directory that ``cd -`` would go to: the harness's own.
    Git stops its search for a repository at the sandbox, which may sit
    inside the repo's own tree.
    """
    guard = pyguard_dir(sandbox_dir)
    existing = os.environ.get("PYTHONPATH", "")
    # The agent's python starts in the sandbox, not in this process's
    # directory. Make each entry absolute, or a relative one (".") points
    # at the sandbox there and another predicators install gets imported.
    entries = [os.path.abspath(p) for p in existing.split(os.pathsep) if p]
    parts = [guard] + entries
    return {
        "PYTHONPATH": os.pathsep.join(parts),
        "CLAUDE_ENV_FILE": os.path.join(guard, _BASH_ENV_FILENAME),
        "GIT_CEILING_DIRECTORIES":
        os.path.dirname(os.path.realpath(sandbox_dir)),
    }


def write_pyguard(sandbox_dir: str,
                  repo_root: str,
                  mounts_file: str = "/proc/self/mounts") -> str:
    """Write the ``sitecustomize`` guard for ``sandbox_dir``; returns its
    directory (the value ``pyguard_env`` puts on PYTHONPATH).

    ``mounts_file`` is the mount table the guard reads for other
    spellings of the repo (tests pass a fake one).
    """
    root = os.path.realpath(repo_root)
    guard = pyguard_dir(sandbox_dir)
    os.makedirs(guard, exist_ok=True)
    substitutions = {
        "__HIDDEN_MODULES_PATTERN__": SANDBOX_HIDDEN_MODULES_PATTERN,
        "__ALLOWED_MODULES_PATTERN__": SANDBOX_ALLOWED_MODULES_PATTERN,
        "__UNAVAILABLE_SUFFIX__": SANDBOX_UNAVAILABLE_SUFFIX,
        "__REPO_ROOT__": root,
        "__HIDDEN_DIRS__": list(HIDDEN_REPO_DIRS),
        "__SHARED_DISKS__": SANDBOX_SHARED_DISKS,
        "__SANDBOX_DIR__": os.path.realpath(sandbox_dir),
        "__GUARD_DIR__": guard,
        "__PYTHON_BYPASS_PATTERN__": SANDBOX_PYTHON_BYPASS_PATTERN,
        "__MOUNTS_FILE__": mounts_file,
    }
    script = _PYGUARD_TEMPLATE.replace("__SHELL_PATHS__", _SHELL_PATHS)
    for marker, value in substitutions.items():
        script = script.replace(marker, repr(value))
    with open(os.path.join(guard, "sitecustomize.py"), "w",
              encoding="utf-8") as f:
        f.write(script)
    with open(os.path.join(guard, _BASH_ENV_FILENAME), "w",
              encoding="utf-8") as f:
        f.write("unset OLDPWD " + " ".join(_CREDENTIAL_VARS) + "\n")
    return guard


def sandbox_settings(sandbox_dir: str) -> Dict[str, Any]:
    """The sandbox's ``.claude/settings.json``: the PreToolUse guard.

    The guard runs by absolute path: a hook command runs in the
    session's current directory, so a relative one stops resolving once
    the agent cd's into a subdirectory, and every guarded tool, the Bash
    call that would cd back included, then fails for the rest of the
    session.
    """
    script = os.path.join(os.path.realpath(sandbox_dir), ".claude",
                          "validate_sandbox.py")
    return {
        "hooks": {
            "PreToolUse": [{
                "matcher":
                "Read|Write|Edit|Glob|Grep|Bash",
                "hooks": [{
                    "type": "command",
                    "command": "python3 " + shlex.quote(script),
                }],
            }]
        }
    }


def find_repo_root() -> Path:
    """Return the repository root by locating ``setup.py`` upward."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "setup.py").exists():
            return parent
    raise RuntimeError(
        "Could not find predicators repo root: no setup.py found in any "
        f"parent of {__file__}")


def git_commit_all(sandbox_dir: str,
                   message: str,
                   paths: Optional[list] = None,
                   check: bool = False) -> None:
    """Stage ``paths`` (default: everything) and commit as the sandbox user.

    Claude Code indexes git-tracked files at session startup, so files
    must be committed before the session starts to be Glob-visible.
    """
    add_target = paths if paths is not None else ["-A"]
    subprocess.run(["git", "add", *add_target],
                   cwd=sandbox_dir,
                   capture_output=True,
                   timeout=GIT_TIMEOUT_S,
                   check=check)
    subprocess.run(
        [
            "git", "commit", "-q", "-m", message, "--author",
            "sandbox <sandbox@local>"
        ],
        cwd=sandbox_dir,
        capture_output=True,
        timeout=GIT_TIMEOUT_S,
        check=check,
        env={
            **os.environ, "GIT_COMMITTER_NAME": "sandbox",
            "GIT_COMMITTER_EMAIL": "sandbox@local"
        },
    )


@dataclass(frozen=True)
class GeneratedReference:
    """A reference file the harness writes from text when the sandbox opens.

    For files that exist nowhere on disk in the form the agent reads: a
    module rewritten to import its copies under ``reference/``, or a
    document built from the level being played (the scene manifest).
    ``origin`` says what it was made from, for listings.
    """
    text: str
    origin: str


# Sandbox reference path -> a source file (relative to the repo root, or
# absolute) or text the harness generates.
ReferenceFiles = Dict[str, Union[str, GeneratedReference]]


def reword_reference(name: str, source: Union[str, GeneratedReference],
                     wording: Sequence[Tuple[str, str]]) -> GeneratedReference:
    """The reference file ``name`` with its passages reworded.

    Each passage of ``wording`` is replaced by its new text, and
    ``source`` is the file's path or its generated text. Each passage
    must occur once, so that a change of the source's text cannot leave
    a passage in place unseen.
    """
    if isinstance(source, GeneratedReference):
        text, origin = source.text, source.origin
    else:
        path = Path(source)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        text, origin = path.read_text(encoding="utf-8"), str(source)
    for old, new in wording:
        if text.count(old) != 1:
            raise ValueError(f"reference/{name}: the passage {old!r} occurs "
                             f"{text.count(old)} times, not once; update "
                             "_REFERENCE_WORDING to the source's current text")
        text = text.replace(old, new)
    return GeneratedReference(text, f"{origin}, its comments reworded")


def write_reference_copies(root: Path, files: ReferenceFiles) -> None:
    """Bring the copies of ``files`` under ``root`` up to date.

    Generated text is written when it differs, and a source file is
    copied once.
    """
    repo_root = find_repo_root()
    for relative, source in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(source, GeneratedReference):
            if not target.is_file() or \
                    target.read_text(encoding="utf-8") != source.text:
                target.write_text(source.text, encoding="utf-8")
        elif not target.is_file():
            shutil.copy2(str(repo_root / source), str(target))


def setup_sandbox_directory(
    sandbox_dir: str,
    repo_root: str,
    extra_reference_files: ReferenceFiles,
    claude_md_content: str,
    system_prompt: str,
    log_dir: str,
    phase: Optional[str] = None,
) -> None:
    """Create and populate a sandbox directory for the agent.

    Sets up:
    - ``reference/`` with curated files copied from the host repo
    - ``CLAUDE.md`` with agent instructions
    - ``.claude/settings.json`` with PreToolUse hooks
    - ``.claude/validate_sandbox.py`` hook script
    - ``.git/`` marker so Claude CLI treats the sandbox as project root
    - ``session_logs/``, ``test_images/`` subdirectories
    - ``full_system_prompt[_{phase}].md`` in *log_dir* for easy inspection

    Args:
        sandbox_dir: Absolute path to the sandbox directory.
        repo_root: Absolute path to the predicators repository root.
        extra_reference_files: Mapping of destination paths (relative to
            ``sandbox/reference/``) to source paths (relative to repo root)
            or to :class:`GeneratedReference` text, written as is.
        claude_md_content: Content for the ``CLAUDE.md`` file.
        system_prompt: Full system prompt to log for inspection.
        log_dir: Directory for host-visible logs.
        phase: Optional phase tag (e.g. ``"solve"``, ``"synthesis"``). When
            provided, the logged prompt is suffixed so solve and synthesis
            prompts don't overwrite each other across phase switches.
    """
    os.makedirs(sandbox_dir, exist_ok=True)
    sandbox = Path(sandbox_dir)
    logger.info("Setting up sandbox directory: %s", sandbox_dir)

    # 1. Copy reference files from host repo
    registry = dict(extra_reference_files)
    ref_dir = sandbox / "reference"
    # References are harness-owned. Rebuild them when a session reopens so
    # a removed implementation export cannot survive a changed contract.
    if ref_dir.is_symlink():
        ref_dir.unlink()
    elif ref_dir.exists():
        shutil.rmtree(ref_dir)
    written = 0
    for dest_rel, source in registry.items():
        dest = ref_dir / dest_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(source, GeneratedReference):
            dest.write_text(source.text, encoding="utf-8")
            written += 1
            continue
        src = Path(repo_root) / source
        if src.exists():
            shutil.copy2(str(src), str(dest))
            written += 1
        else:
            logger.warning("Reference file not found: %s", src)

    # 2. Real git repo so Claude CLI treats sandbox as project root
    #    (A plain .git file isn't recognised; Glob/Read resolve from the
    #    project root, so we need an actual repo here.)
    git_dir = sandbox / ".git"
    need_initial_commit = False
    if not git_dir.is_dir():
        if git_dir.exists():
            git_dir.unlink()  # remove old marker file
        subprocess.run(["git", "init", "-q"], cwd=str(sandbox), check=True)
        need_initial_commit = True

    # 3. .claude/settings.json with PreToolUse hooks
    #    Every write below is explicitly utf-8: these strings carry em dashes,
    #    and bare write_text() encodes with the locale's preferred encoding,
    #    so on a C/POSIX locale the whole sandbox setup dies with
    #    "'ascii' codec can't encode character '—'" -- and because setup
    #    runs once per query, every solve attempt fails identically.
    claude_dir = sandbox / ".claude"
    claude_dir.mkdir(exist_ok=True)
    (claude_dir / "settings.json").write_text(
        json.dumps(sandbox_settings(str(sandbox)), indent=2) + "\n",
        encoding="utf-8")

    # 4. validate_sandbox.py hook script, and the python-level guard
    #    (loaded through the session env, see pyguard_env).
    (claude_dir / "validate_sandbox.py").write_text(VALIDATE_SANDBOX_SCRIPT,
                                                    encoding="utf-8")
    write_pyguard(str(sandbox), repo_root)

    # 5. CLAUDE.md
    (sandbox / "CLAUDE.md").write_text(claude_md_content, encoding="utf-8")

    # 6. Create subdirectories and seed files
    for subdir in ("session_logs", "test_images"):
        (sandbox / subdir).mkdir(exist_ok=True)

    # 7. Log full system prompt to main log dir for easy inspection.
    #    Suffix with the phase tag when provided so solve and synthesis
    #    prompts don't overwrite each other across phase switches.
    os.makedirs(log_dir, exist_ok=True)
    prompt_filename = ("full_system_prompt.md"
                       if not phase else f"full_system_prompt_{phase}.md")
    with open(os.path.join(log_dir, prompt_filename), "w",
              encoding="utf-8") as f:
        f.write(system_prompt)

    # 8. Initial commit so files are git-tracked (Glob-visible).
    if need_initial_commit:
        git_commit_all(str(sandbox), "sandbox init", check=True)

    logger.info("Sandbox directory ready: %d reference files written", written)


# ---------------------------------------------------------------------------
# Data on disk: the agent's own scripts (Bash ``python3``) read the same
# trajectories the prompts and probe namespace expose.
# ---------------------------------------------------------------------------

DATA_DIRNAME = "data"
TRAJECTORIES_FILENAME = "trajectories.pkl"


def trajectories_path(sandbox_dir: str) -> str:
    """Where the sandbox's pickled trajectory list lives."""
    return os.path.join(sandbox_dir, DATA_DIRNAME, TRAJECTORIES_FILENAME)


def _option_label(action: Any) -> Optional[str]:
    if not action.has_option():
        return None
    option = action.get_option()
    objects = ", ".join(o.name for o in option.objects)
    params = ", ".join(f"{float(v):.4g}" for v in option.params)
    return f"{option.name}({objects})[{params}]"


def _wrist_reading(state: Any) -> Optional[List[float]]:
    """The hand's force and torque reading ``state`` carries, if any."""
    carried = state.simulator_state
    reading = (carried.get("wrist_wrench")
               if isinstance(carried, dict) else None)
    return None if reading is None else [float(v) for v in reading]


def sanitize_trajectory(trajectory: Any) -> Dict[str, Any]:
    """A plain record of ``trajectory`` that is safe to hand to the agent.

    States keep only their observable ``data`` (no ``privileged`` ground
    truth, no simulator bookkeeping). Actions become ``{"arr", "option"}``
    dicts: the array and the grounded option as a text label, since the
    live ``Action``/``_Option`` objects close over the harness and do not
    pickle. Under ``pybullet_wrist_wrench``, ``"wrist_wrench"`` lists each
    state's reading of the hand's force and torque sensor.
    """
    # pylint: disable-next=import-outside-toplevel
    from predicators.structs import State

    # pylint: disable-next=protected-access
    task_idx = trajectory._train_task_idx
    readings = [_wrist_reading(s) for s in trajectory.states]
    sensed = ({
        "wrist_wrench": readings
    } if any(r is not None for r in readings) else {})
    return {
        "states": [State(dict(s.data)) for s in trajectory.states],
        "actions": [{
            "arr": a.arr,
            "option": _option_label(a)
        } for a in trajectory.actions],
        "is_demo":
        trajectory.is_demo,
        "train_task_idx":
        task_idx,
        **sensed,
    }


def export_trajectories(sandbox_dir: str,
                        trajectories: Sequence[Any],
                        commit: bool = True) -> bool:
    """Pickle sanitized copies of ``trajectories`` (see
    :func:`sanitize_trajectory`) into the sandbox's ``data/`` directory.

    Rewrites only when the bytes changed, and then git-commits the file
    (for Glob visibility) unless ``commit`` is off: a refresh inside a
    round rewrites the same tracked file after every environment call,
    and a commit each time would only bloat the sandbox's history.
    Returns whether the file was rewritten.
    """
    path = trajectories_path(sandbox_dir)
    payload = pickle.dumps([sanitize_trajectory(t) for t in trajectories],
                           protocol=pickle.HIGHEST_PROTOCOL)
    in_git = os.path.isdir(os.path.join(sandbox_dir, ".git"))
    if os.path.isfile(path):
        with open(path, "rb") as f:
            if f.read() == payload:
                # An earlier uncommitted refresh may have left the file
                # dirty; a committing refresh settles it.
                if commit and in_git and _is_dirty(sandbox_dir, path):
                    git_commit_all(sandbox_dir, "refresh data", paths=[path])
                return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(payload)
    os.replace(tmp, path)
    if commit and in_git:
        git_commit_all(sandbox_dir, "refresh data", paths=[path])
    return True


def _is_dirty(sandbox_dir: str, path: str) -> bool:
    """Whether ``path`` differs from the sandbox's git HEAD (or is
    untracked)."""
    try:
        res = subprocess.run(["git", "status", "--porcelain", "--", path],
                             cwd=sandbox_dir,
                             capture_output=True,
                             text=True,
                             timeout=GIT_TIMEOUT_S,
                             check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(res.stdout.strip())

"""Run predicators experiments on Runpod CPU Pods, one pod per seed.

    python scripts/runpod/launch.py account
    python scripts/runpod/launch.py price
    python scripts/runpod/launch.py run --command-file cmd.txt \
        --experiment-id my_pilot --seeds 0 --cpu <type> --claude-secret <name>
    python scripts/runpod/launch.py list
    python scripts/runpod/launch.py attach <state file>
    python scripts/runpod/launch.py delete <state file>

``run`` creates a pod, copies the committed code to it, runs the command,
copies the logs back while it runs, and deletes the pod. Three things stop a
pod, so that none is left billed:

1. this launcher deletes it at the end, also after an error or Ctrl-C;
2. the pod deletes itself when its main process exits (``restarts`` NEVER with
   ``terminateOnExit``), which needs no launcher;
3. Runpod stops it at ``stopAt``, the latest time the run can need.

The account may hold other people's pods. ``list`` and ``delete`` work from
this launcher's state files, so they touch only pods that it created.

A run that ends with exit code 75 (Claude account limit) is not restarted.

``--backend docker`` runs the same steps in a local container, for tests.

``--backend manual`` needs no Runpod API key, for a team member who may not
create one. The launcher prints the settings for a pod; the user deploys it in
the console and pastes its SSH command. The launcher then installs the pod
over SSH and runs as above. Such a pod cannot be deleted from here: the pod
deletes itself with its own pod key when the run is over (self_delete.sh). If
that fails, the launcher says so, and the user terminates it in the console.
The Claude token goes to the pod over SSH from ``--claude-token-file``, so it
is not kept in the team's secrets.

The API key comes from RUNPOD_API_KEY, from ~/.runpod/api_key (mode 600), or
from ``rp login``. ``account`` shows which account the key belongs to.
The Claude token is a Runpod secret, named with ``--claude-secret``. This
script never sees its value.
"""
from __future__ import annotations

import argparse
import base64
import datetime
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests
import tomli

API_URL = "https://api.runpod.io/v2"
KEY_FILE = Path.home() / ".runpod" / "api_key"
LOGIN_FILE = Path.home() / ".runpod" / "config.toml"  # from `rp login`
REPO_ROOT = Path(__file__).resolve().parents[2]
POD_FILES = REPO_ROOT / "docker" / "runpod"
BASE_IMAGE = "python:3.10.14-slim-bookworm"  # as in docker/runpod/Dockerfile
# The start command without a custom image: unpack the pod files from the
# environment, install the packages, then go on as the custom image does.
BOOT_COMMAND = ("mkdir -p /opt/runpod && echo \"$POD_FILES\" | base64 -d | "
                "tar -xz -C /opt/runpod && unset POD_FILES && "
                "bash /opt/runpod/setup.sh && "
                "exec tini -- /opt/runpod/entrypoint.sh")
ACCOUNT_LIMITED_EXIT_CODE = 75
TIMEOUT_EXIT_CODES = (124, 137)
VCPU_LIMIT = 64  # vCPUs a new Runpod account may use at once
SETUP_SECONDS = 1800
CLAUDE_TOKEN_FILE = "~/.runpod/claude_token"
CLAUDE_TOKEN_DIR = "~/.runpod/claude_tokens"
MANUAL_COST_PER_HOUR = 0.16  # cpu3g with 4 vCPUs, December 2026
# The console start command of a manual pod: an SSH server that lets in the
# launcher's key, as the container's main process. Runs on BASE_IMAGE.
MANUAL_START = ("bash -c 'apt-get update -qq && apt-get install -y -qq "
                "--no-install-recommends openssh-server > /dev/null && "
                "mkdir -p -m 700 /root/.ssh && mkdir -p /run/sshd && "
                "echo \"{key}\" >> /root/.ssh/authorized_keys && "
                "ssh-keygen -A && exec /usr/sbin/sshd -D -e "
                "-o PasswordAuthentication=no'")
SSH_LINE_RE = re.compile(r"@([A-Za-z0-9.-]+)\b.*?-p\s*(\d+)")
POLL_SECONDS = 60
DEFAULT_STATE_DIR = "~/.runpod/predicators"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
NO_STOCK_TEXT = "no longer any instances available"  # in Runpod's 400 answer
STOCK_WAIT_SECONDS = 120
POD_PREFIX_FILE = Path.home() / ".runpod" / "pod_prefix"


class LaunchError(Exception):
    """The launch cannot go on."""


def pod_name_prefix() -> str:
    """The start of the user's pod names, which tells them apart in a team.

    It comes from RUNPOD_POD_PREFIX, else from ~/.runpod/pod_prefix.
    """
    prefix = os.environ.get("RUNPOD_POD_PREFIX")
    if prefix is None and POD_PREFIX_FILE.exists():
        prefix = POD_PREFIX_FILE.read_text(encoding="utf-8")
    return (prefix or "").strip()


def _run(cmd: List[str], **kwargs: Any) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(cmd,
                          check=True,
                          text=True,
                          capture_output=True,
                          **kwargs)


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


def read_api_key() -> str:
    """The Runpod API key: RUNPOD_API_KEY, ~/.runpod/api_key, or the key that
    ``rp login`` saved."""
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if key:
        return key
    for path in (KEY_FILE, LOGIN_FILE):
        if not path.is_file():
            continue
        if path.stat().st_mode & 0o077:
            raise LaunchError(f"Other users can read {path}; chmod 600 it.")
        text = path.read_text(encoding="utf-8")
        if path == LOGIN_FILE:
            text = tomli.loads(text).get("default", {}).get("api_key", "")
        if text.strip():
            return text.strip()
    raise LaunchError("No Runpod API key. Run `rp login`, or save a key in "
                      f"{KEY_FILE}.")


class RunpodBackend:
    """Pods through the Runpod REST API v2."""

    def __init__(self) -> None:
        self._headers = {"Authorization": f"Bearer {read_api_key()}"}

    def call(self,
             method: str,
             path: str,
             ok_missing: bool = False,
             **kwargs: Any) -> Any:
        """One API call; None for a 404 under ``ok_missing``.

        Only calls that are safe to repeat are retried: a repeated
        create could make a second billed pod.
        """
        tries = 1 if method == "POST" else 5
        for attempt in range(tries):
            last = attempt == tries - 1
            try:
                reply = requests.request(method,
                                         API_URL + path,
                                         headers=self._headers,
                                         timeout=60,
                                         **kwargs)
            except requests.RequestException as e:
                if last:
                    raise LaunchError(f"{method} {path}: {e}") from e
            else:
                if reply.status_code == 404 and ok_missing:
                    return None
                if reply.ok:
                    return reply.json() if reply.content else {}
                if last or (reply.status_code != 429
                            and reply.status_code < 500):
                    raise LaunchError(f"{method} {path}: {reply.status_code} "
                                      f"{reply.text[:600]}")
            time.sleep(5 * 2**attempt)
        raise AssertionError("unreachable")

    def create(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Create a pod."""
        return self.call("POST", "/pods", json=body)

    def get(self, pod_id: str) -> Optional[Dict[str, Any]]:
        """The pod, or None when it no longer exists."""
        pod = self.call("GET", f"/pods/{pod_id}", ok_missing=True)
        return None if pod and pod["status"] == "TERMINATED" else pod

    def delete(self, pod_id: str) -> None:
        """Delete the pod; no error when it is already gone."""
        self.call("DELETE", f"/pods/{pod_id}", ok_missing=True)

    def cpu_types(self) -> List[Dict[str, Any]]:
        """The CPU catalog with prices and stock."""
        return self.call("GET",
                         "/catalog/cpus",
                         params={
                             "include": "AVAILABILITY",
                             "product": "POD"
                         })["cpus"]


class DockerBackend:
    """Local containers with the same interface, for tests without cost."""

    def create(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Start a container that removes itself on exit."""
        cmd = [
            "docker", "run", "--detach", "--rm", "--platform", "linux/amd64",
            "--name", body["name"], "--publish", "127.0.0.1::22",
            f"--cpus={body['cpu']['vcpuCount']}"
        ]
        for key, value in body["env"].items():
            cmd += ["--env", f"{key}={value}"]
        entrypoint = body.get("entrypoint", [])
        if entrypoint:
            cmd += ["--entrypoint", entrypoint[0]]
        _run(cmd + [body["image"], *entrypoint[1:]])
        pod = self.get(body["name"])
        if pod is None:
            raise LaunchError("The container exited at once.")
        return pod

    def get(self, pod_id: str) -> Optional[Dict[str, Any]]:
        """The container as a pod, or None when it no longer exists."""
        try:
            address = _run(["docker", "port", pod_id, "22/tcp"]).stdout
        except subprocess.CalledProcessError:
            return None
        host, port = address.split()[0].rsplit(":", 1)
        return {
            "id": pod_id,
            "status": "RUNNING",
            "cost": 0.0,
            "ssh": {
                "direct": {
                    "host": host,
                    "port": int(port)
                }
            },
        }

    def delete(self, pod_id: str) -> None:
        """Remove the container; no error when it is already gone."""
        subprocess.run(["docker", "rm", "--force", pod_id],
                       check=False,
                       capture_output=True)


def read_secret_file(path: Path) -> str:
    """The text of a file that only its owner may read."""
    if not path.is_file():
        raise LaunchError(f"No file {path}.")
    if path.stat().st_mode & 0o077:
        raise LaunchError(f"Other users can read {path}; chmod 600 it.")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise LaunchError(f"{path} is empty.")
    return text


def parse_ssh_line(line: str) -> Tuple[str, int]:
    """Host and port from the console's "SSH over exposed TCP" command."""
    match = SSH_LINE_RE.search(line)
    if not match:
        raise LaunchError("That is not an SSH command with -p <port>.")
    return match.group(1), int(match.group(2))


class ManualBackend:
    """A pod that the user deploys in the Runpod console, for a team member
    without an API key.

    ``state`` is the pod's state; it holds the key, the address and the
    token file.
    """

    def __init__(self, state: Dict[str, Any]) -> None:
        self.state = state

    def _ssh(self, command: str, **kwargs: Any) -> str:
        options = [
            "-F", "/dev/null", "-i", self.state["key"], "-p",
            str(self.state["port"]), "-o", "BatchMode=yes", "-o",
            "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"UserKnownHostsFile={self.state['key']}.known_hosts", "-o",
            "ConnectTimeout=15", "-o", "LogLevel=ERROR"
        ]
        return _run(["ssh", *options, f"root@{self.state['host']}", command],
                    **kwargs).stdout

    def create(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Ask the user for the pod, then install it over SSH."""
        env = body["env"]
        print(manual_instructions(body), flush=True)
        line = self.state.get("ssh_line") or input(
            "Paste the SSH over exposed TCP command: ")
        host, port = parse_ssh_line(line)
        self.state.update(host=host, port=port)
        end = time.time() + SETUP_SECONDS
        while True:
            try:
                self._ssh("true", timeout=30)
                break
            except subprocess.SubprocessError as e:
                if time.time() > end:
                    raise LaunchError("The pod's SSH server did not answer. "
                                      "Terminate it in the console.") from e
                time.sleep(5)
        token = read_secret_file(Path(self.state["token_file"]).expanduser())
        print(
            f"{time.strftime('%H:%M:%S')} installing the pod (a few "
            "minutes)",
            flush=True)
        self._ssh("mkdir -p /opt/runpod && base64 -d | tar -xz -C /opt/runpod",
                  input=pack_pod_files(),
                  timeout=120)
        try:
            self._ssh(
                "KEEP_SSH_HOST_KEYS=1 bash /opt/runpod/setup.sh "
                "> /var/log/predicators-setup.log 2>&1",
                timeout=SETUP_SECONDS)
        except subprocess.SubprocessError as e:
            log = self._ssh("tail -20 /var/log/predicators-setup.log",
                            timeout=60)
            raise LaunchError(f"Setup failed:\n{log}") from e
        self._ssh(
            "install -d -m 700 /run/job && umask 077 && "
            "cat > /run/job/claude_token",
            input=token,
            timeout=60)
        variables = dict(env, SSHD_RUNNING="1", SELF_DELETE="1")
        variables.pop("POD_FILES", None)  # the files are there already
        variables["CLAUDE_CODE_OAUTH_TOKEN"] = ""  # it is in claude_token
        self._ssh(
            "nohup setsid env " +
            " ".join(shlex.quote(f"{k}={v}") for k, v in variables.items()) +
            " /opt/runpod/entrypoint.sh > /var/log/predicators-pod.log 2>&1 "
            "< /dev/null &",
            timeout=60)
        return {"id": "manual", "cost": self.state["cost_per_hour"]}

    def get(self, pod_id: str) -> Optional[Dict[str, Any]]:
        """The pod as far as the launcher knows; None once it deleted
        itself."""
        del pod_id  # one manual pod per backend
        if self.state.get("gone"):
            return None
        return {
            "id": "manual",
            "status": "RUNNING",
            "cost": self.state["cost_per_hour"],
            "ssh": {
                "direct": {
                    "host": self.state["host"],
                    "port": self.state["port"]
                }
            },
        }

    def delete(self, pod_id: str) -> None:
        """Have the pod delete itself, then check that it is gone."""
        del pod_id
        if self.state.get("gone"):
            return
        try:
            out = self._ssh("/opt/runpod/self_delete.sh", timeout=180)
        except subprocess.CalledProcessError as e:
            raise LaunchError(f"The pod could not delete itself: "
                              f"{(e.stdout or '')[-400:]}") from e
        except subprocess.SubprocessError:
            out = "no answer"  # the pod may have gone while it answered
        for _ in range(24):
            try:
                self._ssh("true", timeout=20)
            except subprocess.SubprocessError:
                self.state["gone"] = True
                return
            time.sleep(5)
        raise LaunchError(f"The pod still answers after: {out[-400:]}")


def manual_instructions(body: Dict[str, Any]) -> str:
    """What the user enters in the console to deploy a manual pod."""
    return "\n".join([
        "",
        "Deploy this pod in the Runpod console (team selected):",
        "  Pods > Deploy > CPU, Secure Cloud, General Purpose, "
        f"{body['cpu']['vcpuCount']} vCPUs",
        f"  Pod name:         {body['name']}",
        f"  Container image:  {body['image']}",
        f"  Container disk:   {body['disk']} GB, no volume",
        "  Expose TCP ports: 22    (no HTTP ports)",
        "  Container start command, all of it on one line:",
        "",
        MANUAL_START.format(key=body["env"]["PUBLIC_KEY"]),
        "",
        "  No environment variables.",
        "When it runs, open Connect and copy the line under",
        "\"SSH over exposed TCP\".",
        "",
    ])


def get_backend(state: Dict[str, Any]) -> Any:
    """The backend of a pod's state."""
    if state["backend"] == "docker":
        return DockerBackend()
    if state["backend"] == "manual":
        return ManualBackend(state)
    return RunpodBackend()


# ---------------------------------------------------------------------------
# What to run
# ---------------------------------------------------------------------------


def set_flag(args: List[str], flag: str, value: str) -> List[str]:
    """``args`` with the value of ``flag`` replaced, or the flag added."""
    if flag not in args:
        return args + [flag, value]
    args = list(args)
    args[args.index(flag) + 1] = value
    return args


def build_command(text: str, seed: int, experiment_id: str,
                  work_dir: str) -> str:
    """The pod's command, from the text of a Slurm run's command.

    Only the seed, the experiment id and the two log paths change.
    """
    args = shlex.split(text)
    if args and args[-1] == "&":
        args.pop()
    # Settings such as NAME=value may stand in front of `python`.
    settings = []
    while args and re.match(r"[A-Z_]+=", args[0]):
        settings.append(args.pop(0))
    if not args or args[0] != "python":
        raise LaunchError("The command file must start with `python`.")
    logs = f"{work_dir}/logs"
    for flag, value in (("--seed", str(seed)), ("--experiment_id",
                                                experiment_id),
                        ("--log", logs + "/"), ("--continual_runs_dir", logs)):
        args = set_flag(args, flag, value)
    left = [a for a in args if "$" in a or a == "&"]
    if left:
        raise LaunchError(f"Shell syntax left in the command: {left}")
    return shlex.join((["env"] + settings if settings else []) + args)


def pack_code(directory: Path,
              commit: Optional[str] = None,
              data: Optional[Path] = None) -> Tuple[Path, str]:
    """The committed code as a tar file, and its commit.

    The tar holds a one-commit git clone, because a run records its
    commit. Without ``commit`` it is HEAD. The files of ``data`` go
    beside the code, in logs/data, so that what a job writes there comes
    back with the logs.
    """
    if commit is None:
        dirty = _run(["git", "status", "--porcelain", "-uno"], cwd=REPO_ROOT)
        if dirty.stdout.strip():
            raise LaunchError("Commit the changes first: a pod runs HEAD, and "
                              f"these differ from it:\n{dirty.stdout}")
    try:
        sha = _run(
            ["git", "rev-parse", "--verify", f"{commit or 'HEAD'}^{{commit}}"],
            cwd=REPO_ROOT).stdout.strip()
    except subprocess.CalledProcessError as e:
        raise LaunchError(f"No commit {commit!r} in this repository.") from e
    clone = directory / "repo"
    _run(["git", "init", "--quiet", str(clone)])
    _run([
        "git", "fetch", "--quiet", "--depth", "1", f"file://{REPO_ROOT}", sha
    ],
         cwd=clone)
    _run(["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=clone)
    members = ["repo"]
    if data is not None:
        (directory / "logs").mkdir()
        shutil.copytree(data, directory / "logs" / "data")
        members.append("logs")
    tar = directory / "repo.tar.gz"
    # COPYFILE_DISABLE: no ._* files from macOS tar.
    _run(["tar", "-C", f"{directory}", "-czf", f"{tar}", *members],
         env={
             **os.environ, "COPYFILE_DISABLE": "1"
         })
    for member in members:  # The tar holds them; the clone alone is 0.5 GB.
        shutil.rmtree(directory / member)
    return tar, sha


def pack_pod_files() -> str:
    """The pod's own files as base64 text, for an environment variable."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name in ("setup.sh", "entrypoint.sh", "run_seed.sh",
                     "self_delete.sh", "requirements.lock"):
            tar.add(POD_FILES / name, arcname=name)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def pod_request(args: argparse.Namespace, label: str, public_key: str,
                work_dir: str) -> Dict[str, Any]:
    """The body of the create call."""
    run_seconds = int(args.max_hours * 3600)
    collect_seconds = int(args.collect_hours * 3600)
    stop_at = datetime.datetime.now(
        datetime.timezone.utc) + datetime.timedelta(
            seconds=2 * SETUP_SECONDS + run_seconds + collect_seconds)
    env = {
        "PUBLIC_KEY": public_key,
        "WORK_DIR": work_dir,
        "MAX_RUN_SECONDS": str(run_seconds),
        "SETUP_SECONDS": str(SETUP_SECONDS),
        "COLLECT_SECONDS": str(collect_seconds),
        "PREDICATORS_CLAUDE_ACCOUNT": args.claude_account,
    }
    if args.claude_secret:
        env["CLAUDE_CODE_OAUTH_TOKEN"] = \
            "{{ RUNPOD_SECRET_" + args.claude_secret + " }}"
    body: Dict[str, Any] = {
        "name": f"{args.name_prefix}{args.experiment_id}-{label}",
        "image": args.image or BASE_IMAGE,
        "cpu": {
            "id": args.cpu,
            "vcpuCount": args.vcpu
        },
        "cloud": "SECURE",  # the community cloud may have no public SSH port
        "disk": args.disk,
        "ports": ["22/tcp"],
        "env": env,
        "stopAt": stop_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "restarts": {
            "policy": "NEVER",
            "terminateOnExit": True
        },
    }
    if not args.image:
        env["POD_FILES"] = pack_pod_files()
        body["entrypoint"] = ["bash", "-c", BOOT_COMMAND]
        body["cmd"] = []
    if args.registry:
        body["registry"] = args.registry
    if args.network_volume:
        body["mounts"] = {
            "network": [{
                "volumeId": args.network_volume,
                "path": "/workspace"
            }]
        }
        body["dataCenterIds"] = [args.data_center]
    return body


# ---------------------------------------------------------------------------
# One pod
# ---------------------------------------------------------------------------


class Pod:
    """One pod (a seed or a job), from its state file."""

    def __init__(self, state: Dict[str, Any], state_path: Path) -> None:
        self.state = state
        self.state_path = state_path
        self.backend = get_backend(state)
        # State files from before jobs have only a seed.
        self.label = state.get("label") or f"seed{state['seed']}"
        self.local_dir = Path(state["local_dir"])

    def save(self) -> None:
        """Write the state file, which ``attach`` needs."""
        self.state_path.write_text(json.dumps(self.state, indent=2) + "\n",
                                   encoding="utf-8")

    def say(self, message: str) -> None:
        """Print a line with the time and the pod's label."""
        print(f"{time.strftime('%H:%M:%S')} {self.label}: {message}",
              flush=True)

    def _ssh_options(self) -> List[str]:
        return [
            "-F", "/dev/null", "-i", self.state["key"], "-p",
            str(self.state["port"]), "-o", "BatchMode=yes", "-o",
            "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"UserKnownHostsFile={self.state['key']}.known_hosts", "-o",
            "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o",
            "ServerAliveCountMax=4", "-o", "LogLevel=ERROR"
        ]

    def ssh(self, command: str, **kwargs: Any) -> str:
        """Run a shell command in the pod and return its output."""
        return _run([
            "ssh", *self._ssh_options(), f"pred@{self.state['host']}", command
        ], **kwargs).stdout

    def wait_until_reachable(self) -> None:
        """Wait for the pod's SSH server."""
        end = time.time() + SETUP_SECONDS
        status = ""
        while time.time() < end:
            pod = self.backend.get(self.state["pod_id"])
            if pod is None or pod["status"] in ("EXITED", "ERROR"):
                raise LaunchError("The pod ended before it was reachable.")
            if pod["status"] != status:
                status = pod["status"]
                self.say(f"pod is {status}")
            direct = pod["ssh"]["direct"]
            if direct:
                self.state.update(host=direct["host"], port=direct["port"])
                try:
                    self.ssh("true", timeout=30)
                    self.save()
                    return
                except subprocess.SubprocessError:
                    pass
            time.sleep(5)
        raise LaunchError("The pod was not reachable in time.")

    def send_tokens(self) -> None:
        """Copy the Claude token of each account to the pod, in order.

        Each file goes from the laptop's token folder to the pod through
        the SSH connection. No value is printed or put on a command
        line.
        """
        folder = Path(self.state.get("token_dir", "")).expanduser()
        for order, account in enumerate(self.state.get("accounts", [])):
            read_secret_file(folder / account)
            name = shlex.quote(f"{order:02d}_{account}")
            with open(folder / account, "rb") as f:
                self.ssh(
                    "umask 077 && mkdir -p /run/job/tokens && "
                    f"cat > /run/job/tokens/{name}",
                    stdin=f,
                    timeout=60)

    def send(self, tar: Path, command: str) -> None:
        """Copy the code and the command, then start the run."""
        self.send_tokens()
        work = shlex.quote(self.state["work_dir"])
        with open(tar, "rb") as f:
            # The code goes on the pod's own disk; only what a resumed run
            # needs stays on the volume. A run that already has its code on
            # the volume keeps it there.
            self.ssh(
                f"set -e; if [ -d {work}/repo ] && [ ! -L {work}/repo ]; "
                f"then tar -C {work} -xzf -; else "
                "mkdir -p /home/pred/code && tar -C /home/pred/code -xzf - && "
                "for d in saved_approaches saved_datasets; do "
                f"mkdir -p {work}/$d && "
                f"ln -s {work}/$d /home/pred/code/repo/$d; done && "
                f"ln -sfn /home/pred/code/repo {work}/repo; fi",
                stdin=f,
                timeout=SETUP_SECONDS)
        self.ssh(
            f"mkdir -p {work}/logs && cat > {work}/command.sh && "
            "touch /run/job/go",
            input=command + "\n",
            timeout=60)

    def copy_logs(self) -> None:
        """Copy the run's logs to the laptop; only changes are sent."""
        self.local_dir.mkdir(parents=True, exist_ok=True)
        _run([
            "rsync", "-az", "--partial", "--exclude=*.tmp.mp4", "-e",
            shlex.join(["ssh", *self._ssh_options()]),
            f"pred@{self.state['host']}:{self.state['work_dir']}/logs/",
            f"{self.local_dir}/"
        ],
             timeout=1800)

    def watch(self) -> int:
        """Copy logs until the run ends; return its exit code.

        A failed contact is not an error while the pod exists: the
        laptop may have slept or changed network.
        """
        contact_lost = False
        while True:
            try:
                result = self.ssh("cat /run/job/result 2>/dev/null || true",
                                  timeout=60).split()
                self.copy_logs()
                if contact_lost:
                    self.say("contact is back")
                contact_lost = False
                if result:
                    self.state.update(exit_code=int(result[0]),
                                      run_seconds=int(result[1]))
                    self.save()
                    return int(result[0])
            except subprocess.SubprocessError as e:
                if not contact_lost:
                    detail = str(getattr(e, "stderr", "") or e).strip()
                    self.say(f"no contact, will try again: {detail[-300:]}")
                contact_lost = True
                pod = self.backend.get(self.state["pod_id"])
                if pod is None or pod["status"] in ("EXITED", "ERROR"):
                    raise LaunchError(
                        "The pod ended before its last logs were copied. "
                        "Use the network volume, if it had one.") from e
            time.sleep(self.state["poll_seconds"])

    def delete(self) -> None:
        """Delete the pod and check that it is gone."""
        pod_id = self.state["pod_id"]
        for _ in range(5):
            try:
                self.backend.delete(pod_id)
                if self.backend.get(pod_id) is None:
                    self.state["deleted_at"] = time.time()
                    self.save()
                    self.say("pod is deleted")
                    return
            except LaunchError as e:
                self.say(f"delete failed, will try again: {e}")
            time.sleep(5)
        self.say(f"WARNING: POD {pod_id} MAY STILL EXIST. Delete it in the "
                 "Runpod console.")

    def finish(self) -> bool:
        """Watch the run, then delete the pod; True when the run succeeded."""
        try:
            code = self.watch()
        except BaseException:
            try:
                self.copy_logs()
            except subprocess.SubprocessError:
                self.say("the last logs could not be copied")
            raise
        finally:
            self.delete()
        self.report(code)
        return code == 0

    def report(self, code: int) -> None:
        """Print the result, time and cost of the run."""
        if code == ACCOUNT_LIMITED_EXIT_CODE:
            self.say("the Claude account hit its limit. Not restarted.")
        elif code in TIMEOUT_EXIT_CODES:
            self.say("the run was stopped at its time limit, or killed.")
        if "deleted_at" not in self.state:
            self.say("the pod may still be running and billed")
        end = self.state.get("deleted_at", time.time())
        hours = (end - self.state["created_at"]) / 3600
        self.say(f"exit code {code}, run {self.state['run_seconds']} s, pod "
                 f"{hours:.2f} h at ${self.state['cost_per_hour']:.3f}/h = "
                 f"${hours * self.state['cost_per_hour']:.2f} (estimate)")
        # Not the scorecards in a job's data folder: those are its input.
        cards = sorted(card for card in self.local_dir.rglob("scorecard.json")
                       if "data" not in card.relative_to(self.local_dir).parts)
        if not cards:
            self.say(f"logs in {self.local_dir}")
            return
        card = json.loads(cards[-1].read_text(encoding="utf-8"))
        levels = [
            f"{level['split']}: won={level['won']} steps={level['steps']}"
            for level in card["levels"]
        ]
        videos = len(list(cards[-1].parent.rglob("*.mp4")))
        self.say(f"{'; '.join(levels)}; {videos} video(s); {cards[-1]}")


def pod_sizes(args: argparse.Namespace) -> List[Tuple[str, int]]:
    """The CPU type and vCPU count to ask for, then each fallback."""
    sizes = [(args.cpu, args.vcpu)]
    for item in args.fallback or []:
        cpu, _, vcpu = item.partition(":")
        if not cpu or not vcpu.isdigit():
            raise LaunchError(f"Write a fallback as <cpu type>:<vCPUs>, "
                              f"not {item!r}.")
        sizes.append((cpu, int(vcpu)))
    return sizes


def create_with_fallback(pod: "Pod", args: argparse.Namespace, label: str,
                         public_key: str, work_dir: str) -> Dict[str, Any]:
    """Create the pod; when Runpod has no stock, try the next size.

    After the last size it waits and starts again, ``--stock-rounds``
    times in all. Any other error ends the launch at once.
    """
    error: Optional[LaunchError] = None
    for round_number in range(args.stock_rounds):
        if round_number:
            pod.say("no stock in any size; waiting before the next try")
            time.sleep(STOCK_WAIT_SECONDS)
        for cpu, vcpu in pod_sizes(args):
            sized = argparse.Namespace(**{
                **vars(args), "cpu": cpu,
                "vcpu": vcpu
            })
            try:
                info = pod.backend.create(
                    pod_request(sized, label, public_key, work_dir))
            except LaunchError as e:
                if NO_STOCK_TEXT not in str(e):
                    raise
                error = e
                continue
            if (cpu, vcpu) != (args.cpu, args.vcpu):
                pod.say(f"no stock for {args.cpu}; using {cpu} with {vcpu} "
                        "vCPUs")
            return info
    assert error is not None
    raise error


def pod_work_dir(args: argparse.Namespace, label: str) -> str:
    """Where a pod keeps the code and the logs."""
    return f"/workspace/{args.experiment_id}/{label}"


def launch_pod(args: argparse.Namespace,
               label: str,
               tar: Path,
               sha: str,
               command: str,
               on_sent: Callable[[], None] = lambda: None) -> bool:
    """Run one command in its own pod; True when it succeeded."""
    work_dir = pod_work_dir(args, label)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    name = f"{args.experiment_id}-{label}-{stamp}"
    state_dir = Path(args.state_dir).expanduser()
    state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = state_dir / f"{name}.key"
    _run([
        "ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", name, "-f",
        str(key)
    ])
    public_key = Path(f"{key}.pub").read_text(encoding="utf-8").strip()
    pod = Pod(
        {
            "backend":
            args.backend,
            "label":
            label,
            "sha":
            sha,
            "command":
            command,
            "key":
            str(key),
            "work_dir":
            work_dir,
            "local_dir":
            str(
                Path(args.output_dir).expanduser() / args.experiment_id /
                f"{label}_{stamp}"),
            "poll_seconds":
            args.poll_seconds,
            "created_at":
            time.time(),
        }, state_dir / f"{name}.json")
    if args.backend != "manual" and args.claude_accounts:
        pod.state.update(accounts=list(args.claude_accounts),
                         token_dir=args.claude_token_dir)
    if args.backend == "manual":
        pod.state.update(token_file=args.claude_token_file,
                         cost_per_hour=args.cost_per_hour,
                         ssh_line=args.ssh or "",
                         pod_id="manual")
        pod.save()  # before the long install: `delete` needs the address
    try:
        info = create_with_fallback(pod, args, label, public_key, work_dir)
    except BaseException:
        if args.backend == "manual":
            if "host" in pod.state:
                pod.delete()
            else:
                pod.say("if you deployed the pod, terminate it in the "
                        "console")
        raise
    pod.state.update(pod_id=info["id"], cost_per_hour=info["cost"])
    try:
        pod.save()
        pod.say(f"pod {info['id']} created, ${info['cost']:.3f}/h, state file "
                f"{pod.state_path}")
        pod.wait_until_reachable()
        pod.say(f"sending code {sha[:9]}")
        pod.send(tar, command)
        pod.say("run started")
        on_sent()
    except BaseException:
        pod.delete()
        raise
    return pod.finish()


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cpu_price(cpu_types: List[Dict[str, Any]], cpu: str) -> float:
    """Dollars per vCPU and hour on the secure cloud."""
    for entry in cpu_types:
        if entry["id"] == cpu:
            return entry["price"]["securePerVcpu"]
    raise LaunchError(f"No CPU type {cpu!r}. See `launch.py price`.")


def command_account() -> None:
    """Print the account that the API key belongs to, and its balance."""
    backend = RunpodBackend()
    for path in ("/account", "/billing/balance"):
        try:
            print(json.dumps(backend.call("GET", path)))
        except LaunchError as e:
            print(e)  # the key may lack the scope for one of them


def command_price() -> None:
    """Print the CPU types."""
    for entry in RunpodBackend().cpu_types():
        price = entry["price"]["securePerVcpu"]
        print(f"{entry['id']:<12} {entry['name']:<22} ${price:.4f}/vCPU/h  "
              f"4 vCPU ${4 * price:.3f}/h  8 vCPU ${8 * price:.3f}/h  "
              f"{entry['ramGbPerVcpu']} GB/vCPU  disk max "
              f"{entry['maxContainerDiskGbPerVcpu']} GB/vCPU  "
              f"stock {entry.get('availability', '?')}")


def check_names(args: argparse.Namespace, labels: List[str]) -> None:
    """Refuse names and sizes that Runpod or this launcher cannot use."""
    if not NAME_RE.match(args.experiment_id):
        raise LaunchError("Use only letters, digits and _.- in the id.")
    if args.name_prefix and not NAME_RE.match(args.name_prefix):
        raise LaunchError("Use only letters, digits and _.- in the prefix.")
    if len(set(labels)) != len(labels):
        raise LaunchError("A seed or a name is listed twice.")
    if args.network_volume and not args.data_center:
        raise LaunchError("--network-volume needs its --data-center.")
    if max(vcpu for _, vcpu in pod_sizes(args)) * len(labels) > VCPU_LIMIT:
        raise LaunchError(f"That is more than {VCPU_LIMIT} vCPUs at once.")


def confirm_cost(args: argparse.Namespace, count: int) -> bool:
    """Print the highest cost of ``count`` Runpod pods and ask to go on."""
    cpu_types = RunpodBackend().cpu_types()
    rate = max(vcpu * cpu_price(cpu_types, cpu)
               for cpu, vcpu in pod_sizes(args))
    most = rate * (args.max_hours + args.collect_hours +
                   2 * SETUP_SECONDS / 3600)
    print(f"{count} pod(s) at up to ${rate:.3f}/h each. Each costs at most "
          f"${most:.2f}, all together ${most * count:.2f}, without storage.")
    if args.yes or input("Type yes to start: ").strip() == "yes":
        return True
    print("Nothing was started.")
    return False


def launch_all(args: argparse.Namespace, commands: Dict[str, str],
               commit: Optional[str], data: Optional[Path]) -> int:
    """Run each label's command in its own pod; 0 when all succeeded."""
    with tempfile.TemporaryDirectory() as tmp:
        tar, sha = pack_code(Path(tmp), commit, data)
        print(f"code {sha[:9]}, {tar.stat().st_size / 1e6:.0f} MB")

        waiting = set(commands)
        lock = threading.Lock()

        def sent(label: str) -> None:
            """Delete the tar once no pod waits for it.

            A launcher lives as long as its run, so a tar kept until the
            end fills the disk.
            """
            with lock:
                waiting.discard(label)
                if not waiting:
                    tar.unlink(missing_ok=True)

        def one(label: str) -> bool:
            try:
                return launch_pod(args, label, tar, sha, commands[label],
                                  lambda: sent(label))
            except (LaunchError, OSError, subprocess.SubprocessError) as e:
                detail = str(getattr(e, "stderr", "") or "")[-600:]
                print(f"{label}: FAILED: {e} {detail}", flush=True)
                return False
            finally:
                sent(label)

        labels = list(commands)
        if len(labels) == 1:
            # In the main thread, where Ctrl-C reaches the clean-up code.
            return 0 if one(labels[0]) else 1
        with ThreadPoolExecutor(len(labels)) as pool:
            return 0 if all(list(pool.map(one, labels))) else 1


def command_run(args: argparse.Namespace) -> int:
    """Run every seed, each in its own pod."""
    labels = [f"seed{seed}" for seed in args.seeds]
    check_names(args, labels)
    command_text = Path(args.command_file).read_text(encoding="utf-8")
    commands = {
        label: build_command(command_text, seed, args.experiment_id,
                             pod_work_dir(args, label))
        for seed, label in zip(args.seeds, labels)
    }
    if args.backend == "manual":
        if len(args.seeds) != 1:
            raise LaunchError("--backend manual runs one seed at a time.")
        read_secret_file(Path(args.claude_token_file).expanduser())
        most = args.cost_per_hour * (args.max_hours + args.collect_hours +
                                     2 * SETUP_SECONDS / 3600)
        print(f"At ${args.cost_per_hour:.2f}/h the pod costs at most about "
              f"${most:.2f}, if it deletes itself at the end. If it cannot, "
              "it runs on until you terminate it.")
    if args.backend != "manual":
        for account in args.claude_accounts or []:
            if not NAME_RE.match(account):
                raise LaunchError(f"{account!r} is not an account name.")
            read_secret_file(
                Path(args.claude_token_dir).expanduser() / account)
    if args.backend == "runpod":
        if not args.claude_secret and not args.claude_accounts:
            raise LaunchError("--claude-accounts or --claude-secret is "
                              "needed.")
        if not confirm_cost(args, len(labels)):
            return 1
    return launch_all(args, commands, args.commit, None)


def job_command(script: str, name: str) -> str:
    """The pod's command for one job: the script, told its name.

    The script runs in the code's folder. It reads JOB_NAME and
    DATA_DIR, and what it writes under $WORK_DIR/logs comes back.
    """
    return (f"export JOB_NAME={shlex.quote(name)}\n"
            'export DATA_DIR="$WORK_DIR/logs/data"\n' + script)


def command_job(args: argparse.Namespace) -> int:
    """Run a script once per name, each in its own pod."""
    check_names(args, args.names)
    for name in args.names:
        if not NAME_RE.match(name):
            raise LaunchError(f"Use only letters, digits and _.- in {name!r}.")
    script = Path(args.script).expanduser().read_text(encoding="utf-8")
    data = Path(args.data).expanduser() if args.data else None
    if data is not None and not data.is_dir():
        raise LaunchError(f"{data} is not a folder.")
    if args.backend == "runpod" and not confirm_cost(args, len(args.names)):
        return 1
    commands = {name: job_command(script, name) for name in args.names}
    return launch_all(args, commands, args.commit, data)


def command_attach(state_file: str) -> int:
    """Go on with a pod whose launcher stopped."""
    pod = load_pod(state_file)
    if "host" not in pod.state:
        raise LaunchError("That pod never became reachable. Delete it.")
    return 0 if pod.finish() else 1


def load_pod(state_file: str) -> Pod:
    """The pod of a state file."""
    path = Path(state_file).expanduser()
    return Pod(json.loads(path.read_text(encoding="utf-8")), path)


def command_list(state_dir: str) -> None:
    """Print the pods that this launcher created and that still exist."""
    count = 0
    for path in sorted(Path(state_dir).expanduser().glob("*.json")):
        pod = load_pod(str(path))
        info = pod.backend.get(pod.state["pod_id"])
        if info is not None:
            count += 1
            print(f"{info['id']}  {info['status']:<12} "
                  f"${info['cost']:.3f}/h  stops at {info.get('stopAt')}  "
                  f"{path}")
    print(f"{count} pod(s) of this launcher exist")


def add_pod_options(sub: argparse.ArgumentParser) -> None:
    """The options that `run` and `job` share."""
    sub.add_argument("--experiment-id", required=True)
    sub.add_argument("--image",
                     help="image built from docker/runpod; without it the pod "
                     "installs the packages at boot")
    sub.add_argument("--registry", help="Runpod id of registry credentials")
    sub.add_argument("--cpu", default="", help="CPU type id from `price`")
    sub.add_argument("--vcpu", type=int, default=4)
    sub.add_argument("--fallback",
                     nargs="*",
                     metavar="CPU:VCPU",
                     help="sizes to try when Runpod has no stock, in order")
    sub.add_argument("--stock-rounds",
                     type=int,
                     default=5,
                     help="how often to go through all sizes")
    sub.add_argument("--disk", type=int, default=20, help="GB")
    sub.add_argument("--max-hours", type=float, default=6.0)
    sub.add_argument("--collect-hours",
                     type=float,
                     default=2.0,
                     help="how long a finished pod waits for the launcher")
    sub.add_argument("--claude-secret", help="name of the Runpod secret")
    sub.add_argument("--claude-accounts",
                     nargs="*",
                     metavar="NAME",
                     help="Claude accounts to use, in order: the next one "
                     "takes over when one hits its usage limit. Each is a "
                     "token file (mode 600) in --claude-token-dir")
    sub.add_argument("--claude-token-dir", default=CLAUDE_TOKEN_DIR)
    sub.add_argument("--commit", help="commit to run instead of HEAD")
    sub.add_argument("--name-prefix",
                     default=pod_name_prefix(),
                     help="start of each pod name (default %(default)s)")
    sub.add_argument("--claude-account",
                     default="",
                     help="account name to record in the scorecard")
    sub.add_argument("--network-volume", help="volume id; logs go on it")
    sub.add_argument("--data-center", help="the volume's data center")
    sub.add_argument("--output-dir", default="~/runpod_setup/results")
    sub.add_argument("--state-dir", default=DEFAULT_STATE_DIR)
    sub.add_argument("--poll-seconds", type=int, default=POLL_SECONDS)
    sub.add_argument("--yes", action="store_true", help="do not ask")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("account", help="print whose API key this is")
    commands.add_parser("price", help="print CPU types and prices")
    listing = commands.add_parser("list", help="print this launcher's pods")
    listing.add_argument("--state-dir", default=DEFAULT_STATE_DIR)
    attach = commands.add_parser("attach", help="go on with a running pod")
    attach.add_argument("state_file")
    delete = commands.add_parser("delete", help="delete a pod")
    delete.add_argument("state_file")
    run = commands.add_parser("run", help="run seeds, one pod each")
    run.add_argument("--command-file", required=True)
    run.add_argument("--seeds", type=int, nargs="+", required=True)
    run.add_argument("--backend",
                     choices=("runpod", "docker", "manual"),
                     default="runpod")
    run.add_argument("--claude-token-file",
                     default=CLAUDE_TOKEN_FILE,
                     help="manual: file (mode 600) with the Claude token")
    run.add_argument("--cost-per-hour",
                     type=float,
                     default=MANUAL_COST_PER_HOUR,
                     help="manual: the pod's price, for the estimates")
    run.add_argument("--ssh",
                     help="manual: the pod's SSH command, instead of asking")
    job = commands.add_parser("job", help="run a script, one pod per name")
    job.add_argument("--script",
                     required=True,
                     help="bash script; it reads JOB_NAME and DATA_DIR")
    job.add_argument("--names", nargs="+", required=True)
    job.add_argument("--data", help="folder to put in the pod as DATA_DIR")
    job.add_argument("--backend",
                     choices=("runpod", "docker"),
                     default="runpod")
    for sub in (run, job):
        add_pod_options(sub)
    return parser.parse_args(argv)


def main() -> int:
    """Run the chosen command."""
    args = parse_args()
    try:
        if args.action == "account":
            command_account()
        elif args.action == "price":
            command_price()
        elif args.action == "list":
            command_list(args.state_dir)
        elif args.action == "delete":
            load_pod(args.state_file).delete()
        elif args.action == "attach":
            return command_attach(args.state_file)
        elif args.action == "job":
            return command_job(args)
        else:
            return command_run(args)
    except LaunchError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

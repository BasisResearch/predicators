"""Tests for the Runpod launcher that need neither an account nor Docker."""
import shlex

import pytest

from scripts.runpod import launch

_COMMAND = ("python predicators/main.py --env pybullet_boil --auto_resume "
            "--experiment_id old --log /old/logs/ --continual_runs_dir "
            "/old/logs --boil_num_jugs_test '[2]' "
            "--seed $SLURM_ARRAY_TASK_ID &\n")


def _args(*extra):
    return launch.parse_args([
        "run", "--command-file", "x", "--experiment-id", "pilot", "--seeds",
        "0", "--image", "img", "--cpu", "c", "--claude-secret", "tok", *extra
    ])


def test_build_command_changes_only_the_named_flags():
    """The seed, id and log paths change; every other flag stays."""
    got = shlex.split(launch.build_command(_COMMAND, 3, "pilot", "/w"))
    assert got == [
        "python", "predicators/main.py", "--env", "pybullet_boil",
        "--auto_resume", "--experiment_id", "pilot", "--log", "/w/logs/",
        "--continual_runs_dir", "/w/logs", "--boil_num_jugs_test", "[2]",
        "--seed", "3"
    ]


def test_build_command_keeps_settings_before_python():
    """``NAME=value`` in front of ``python`` becomes an ``env`` command."""
    got = shlex.split(
        launch.build_command("A_B=c.d=1 " + _COMMAND, 3, "pilot", "/w"))
    assert got[:4] == ["env", "A_B=c.d=1", "python", "predicators/main.py"]


def test_build_command_refuses_shell_syntax():
    """A variable that nothing expands must not reach the pod."""
    with pytest.raises(launch.LaunchError):
        launch.build_command("python a.py --x $HOME", 0, "pilot", "/w")


def test_pod_request_always_ends_the_pod():
    """The pod removes itself, has a stop time, and holds no token value."""
    body = launch.pod_request(_args(), "seed0", "key", "/w")
    assert body["restarts"] == {"policy": "NEVER", "terminateOnExit": True}
    assert body["stopAt"].endswith("Z")
    assert body["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == \
        "{{ RUNPOD_SECRET_tok }}"
    assert "mounts" not in body
    assert "entrypoint" not in body


def test_pod_names_start_with_the_user_prefix(tmp_path, monkeypatch):
    """The prefix comes from the option, the environment or the file."""

    def name(*extra):
        return launch.pod_request(_args(*extra), "seed2", "key", "/w")["name"]

    monkeypatch.setattr(launch, "POD_PREFIX_FILE", tmp_path / "pod_prefix")
    monkeypatch.delenv("RUNPOD_POD_PREFIX", raising=False)
    assert name() == "pilot-seed2"
    (tmp_path / "pod_prefix").write_text("me-\n")
    assert name() == "me-pilot-seed2"
    monkeypatch.setenv("RUNPOD_POD_PREFIX", "env-")
    assert name() == "env-pilot-seed2"
    assert name("--name-prefix", "") == "pilot-seed2"


def test_pod_request_without_an_image_installs_at_boot():
    """The public base image gets the pod files and the boot command."""
    args = _args()
    args.image = None
    body = launch.pod_request(args, "seed0", "key", "/w")
    assert body["image"] == launch.BASE_IMAGE
    assert body["entrypoint"] == ["bash", "-c", launch.BOOT_COMMAND]
    # Linux allows 128 KiB for one variable, Runpod 100 kB for the request.
    assert len(body["env"]["POD_FILES"]) < 50000
    dockerfile = (launch.POD_FILES / "Dockerfile").read_text()
    assert f"FROM {launch.BASE_IMAGE}\n" in dockerfile


def _pod(tmp_path, backend):
    pod = launch.Pod.__new__(launch.Pod)
    pod.state = {
        "pod_id": "p",
        "created_at": 0.0,
        "cost_per_hour": 0.1,
        "run_seconds": 1,
        "poll_seconds": 0
    }
    pod.state_path = tmp_path / "state.json"
    pod.backend = backend
    pod.label = "seed0"
    pod.local_dir = tmp_path
    return pod


class _Backend:
    """Counts deletes; the first ``failures`` of them raise."""

    def __init__(self, failures=0):
        self.deletes = 0
        self.failures = failures

    def delete(self, _pod_id):
        """Record the call."""
        self.deletes += 1
        if self.deletes <= self.failures:
            raise launch.LaunchError("down")

    def get(self, _pod_id):
        """The pod is gone once a delete went through."""
        return None if self.deletes > self.failures else {"status": "RUNNING"}


@pytest.mark.parametrize("code,ok", [(0, True), (1, False), (75, False)])
def test_finish_deletes_the_pod(tmp_path, monkeypatch, code, ok):
    """Every exit code ends with one delete and no second run."""
    pod = _pod(tmp_path, _Backend())
    monkeypatch.setattr(pod, "watch", lambda: code)
    assert pod.finish() is ok
    assert pod.backend.deletes == 1


@pytest.mark.parametrize("error", [KeyboardInterrupt, launch.LaunchError])
def test_finish_deletes_the_pod_after_an_error(tmp_path, monkeypatch, error):
    """Ctrl-C and errors also delete the pod; a failed delete is repeated."""
    pod = _pod(tmp_path, _Backend(failures=2))

    def watch():
        raise error()

    monkeypatch.setattr(pod, "watch", watch)
    monkeypatch.setattr(pod, "copy_logs", lambda: None)
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    with pytest.raises(error):
        pod.finish()
    assert pod.backend.deletes == 3


def test_read_api_key_from_login_file(tmp_path, monkeypatch):
    """The key that `rp login` saved is used, but not from an open file."""
    login = tmp_path / "config.toml"
    login.write_text('[default]\napi_key = "k1"\n', encoding="utf-8")
    login.chmod(0o600)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.setattr(launch, "KEY_FILE", tmp_path / "none")
    monkeypatch.setattr(launch, "LOGIN_FILE", login)
    assert launch.read_api_key() == "k1"
    login.chmod(0o644)
    with pytest.raises(launch.LaunchError):
        launch.read_api_key()


def test_parse_ssh_line_reads_the_console_command():
    """The console's SSH line gives the host and the port."""
    line = "ssh root@203.0.113.12 -p 17445 -i ~/.ssh/id_ed25519"
    assert launch.parse_ssh_line(line) == ("203.0.113.12", 17445)
    with pytest.raises(launch.LaunchError):
        launch.parse_ssh_line("ssh abc123-64410f@ssh.runpod.io")


def test_manual_instructions_hold_the_key_and_no_secret():
    """The start command lets in the launcher's key; no token is shown."""
    args = _args("--backend", "manual")
    args.image = None
    body = launch.pod_request(args, "seed0", "ssh-ed25519 AAAA test", "/w")
    text = launch.manual_instructions(body)
    assert "ssh-ed25519 AAAA test" in text
    assert launch.BASE_IMAGE in text
    assert "RUNPOD_SECRET" not in text


def test_secret_file_must_be_private(tmp_path):
    """A token file that others can read is refused."""
    path = tmp_path / "token"
    path.write_text("abc\n")
    path.chmod(0o644)
    with pytest.raises(launch.LaunchError):
        launch.read_secret_file(path)
    path.chmod(0o600)
    assert launch.read_secret_file(path) == "abc"


def test_report_after_a_failed_delete(tmp_path, capsys):
    """A pod that may still run is reported, not a crash."""
    pod = launch.Pod(
        {
            "backend": "docker",
            "seed": 0,
            "local_dir": str(tmp_path),
            "created_at": 0.0,
            "cost_per_hour": 0.16,
            "run_seconds": 5,
        }, tmp_path / "state.json")
    pod.report(0)
    assert "may still be running" in capsys.readouterr().out


def test_job_command_names_the_job_and_its_data():
    """A job's script learns its name and data folder from two variables."""
    got = launch.job_command("bash go.sh\n", "fan_v2_seed0").splitlines()
    assert got == [
        "export JOB_NAME=fan_v2_seed0",
        'export DATA_DIR="$WORK_DIR/logs/data"', "bash go.sh"
    ]


def test_job_pods_are_named_after_the_job(monkeypatch):
    """A job pod carries the prefix, the experiment id and the job name."""
    monkeypatch.setenv("RUNPOD_POD_PREFIX", "me-")
    args = launch.parse_args([
        "job", "--script", "s.sh", "--names", "fan_v2_seed0",
        "--experiment-id", "draw_replay", "--cpu", "c"
    ])
    body = launch.pod_request(args, "fan_v2_seed0", "key", "/w")
    assert body["name"] == "me-draw_replay-fan_v2_seed0"
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in body["env"]


class _StockBackend:
    """Has stock only for the sizes in ``stocked``."""

    def __init__(self, stocked):
        self.stocked = stocked
        self.asked = []

    def create(self, body):
        """Record the size; refuse it when it is not in stock."""
        size = (body["cpu"]["id"], body["cpu"]["vcpuCount"])
        self.asked.append(size)
        if size not in self.stocked:
            raise launch.LaunchError(
                "POST /pods: 400 There are no longer any instances available")
        return {"id": "p", "cost": 0.1}


def test_create_falls_back_to_the_next_size(tmp_path):
    """Without stock for the first size, the next size is used."""
    args = _args("--fallback", "big:4", "--stock-rounds", "1")
    pod = _pod(tmp_path, _StockBackend({("big", 4)}))
    info = launch.create_with_fallback(pod, args, "seed0", "key", "/w")
    assert info["id"] == "p"
    assert pod.backend.asked == [("c", 4), ("big", 4)]


def test_create_gives_up_when_no_size_has_stock(tmp_path):
    """After the last round the stock error reaches the caller."""
    args = _args("--fallback", "big:4", "--stock-rounds", "1")
    pod = _pod(tmp_path, _StockBackend(set()))
    with pytest.raises(launch.LaunchError):
        launch.create_with_fallback(pod, args, "seed0", "key", "/w")

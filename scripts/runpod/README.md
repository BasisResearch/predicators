# Runs on Runpod CPU Pods

`launch.py` starts one pod per seed, runs one experiment command in it, copies the logs back and deletes the pod.
It replaces the Slurm launcher for runs outside the cluster.

## One-time setup

1. Run `uvx --python 3.12 --from runpod rp login` and approve it in the browser.
   Then paste the new API key in the terminal.
   You can also save a key with read and write access to pods in `~/.runpod/api_key` (mode 600).
   Check that `launch.py account` shows the account that must pay.
2. Make a Runpod secret that holds a Claude token from `claude setup-token`.
   In a shared account, other members can use that secret and can open your pods.

## Run

```bash
python scripts/runpod/launch.py price
python scripts/runpod/launch.py run --command-file command.txt --experiment-id my_pilot --seeds 0 --cpu <type> --claude-secret <name> --claude-account <account>
```

The command file holds a `python predicators/main.py ...` command from a Slurm run.
The launcher changes only the seed, the experiment id and the two log paths.
It shows the highest possible cost and asks before it creates a pod.
Each pod is named `<prefix><experiment id>-seed<seed>`.
In a shared team, set a prefix so that you can find your pods: put it in `~/.runpod/pod_prefix` or `RUNPOD_POD_PREFIX`, or pass `--name-prefix`.
The pod runs the last commit, so commit your changes first.
Keep the laptop awake with `caffeinate -i`.

| Run type | `--vcpu` | Memory needed | `--max-hours` |
| - | - | - | - |
| Direct | 4 | 8 GB | 6 (the default) |
| EMPIRIC | 8 | 16 GB | 12 |

## Run a script instead of a seed

`job` runs one bash script once per name, each in its own pod.
Use it for offline work that is not a `predicators/main.py` run.

```bash
python scripts/runpod/launch.py job --script job.sh --data ~/bundle --names a b --experiment-id my_test --commit <sha> --cpu <type> --vcpu 2
```

The script runs in the code's folder.
It reads the job's name from `JOB_NAME`.
`--data` copies a folder into the pod, and `DATA_DIR` holds its path.
The data folder is inside the logs folder, so the files that the script writes there come back to the laptop.
`--commit` runs that commit and not the last one.
A job needs no Claude token.
Each pod is named `<prefix><experiment id>-<name>`.

## Without an API key: deploy the pod by hand

A team member with the Developer role can start pods in the console but cannot create a team API key.
For them, `--backend manual` needs no Runpod key.

1. Save the Claude token in a file that only you can read:
   `claude setup-token`, then
   `(umask 077; read -s "t?Paste Claude token: " && printf '%s' "$t" > ~/.runpod/claude_token)`.
2. Start the launcher:

   ```bash
   python scripts/runpod/launch.py run --backend manual \
       --command-file cmd.txt --experiment-id my_pilot --seeds 0
   ```

3. It prints the pod's settings: image, disk, TCP port 22, and a start command.
   Deploy a CPU pod with these settings in the console, with the team selected.
4. When the pod runs, open Connect, copy the line under "SSH over exposed TCP", and paste it into the launcher.
5. The launcher installs the pod, runs the seed and copies the logs back.
   At the end the pod deletes itself with its own pod key.
6. If the launcher says that the pod may still exist, terminate it in the console.
   A pod that is not deleted is billed until you terminate it.

The token goes to the pod over SSH and is deleted there when the run starts.
It is not kept in the team's secrets, where other members could read it.
This mode runs one seed at a time.

## When something goes wrong

- The launcher stopped but the pod runs: `launch.py attach <state file>` goes on with it.
  The state files are in `~/.runpod/predicators`.
- A finished pod waits `--collect-hours` (2 by default) for the launcher, then deletes itself.
  Without a network volume, its logs are then gone.
- Exit code 75 means that the Claude account hit its limit.
  The run is not restarted.
- `--network-volume <id> --data-center <id>` keeps the logs on a network volume.
  Start the same experiment id again to resume an unfinished run from there.
- `launch.py list` and `launch.py delete <state file>` act only on pods that this launcher created.

## Test without an account

`--backend docker` runs the same steps in a local container.

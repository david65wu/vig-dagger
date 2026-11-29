#!/bin/bash
# SUCCESS-HOLD ITERATIVE (2026-11-28): the old iterative run (vast.ai r1_start_p80) redone with
# dagger.policy_success_hold = 30, through round 2, then fixed thresholds p85 / p90 with the new round-2 MoE; videos;
# the results uploaded to Hugging Face. One machine (the vast.ai 4090). From the repository root, detached:
#
#   setsid nohup scripts/success_hold_iterative.sh >> ~/vig-dagger-runs/success_hold_iterative.log 2>&1 < /dev/null &
#
# Rerun it after an interruption: every step skips what is already done (the queues resume their jobs).
#   0. stage 1's round-1 inputs: the ORIGINAL run's 50 base demos and round-1 MoE with its reference (copied from
#      $OLD_RUN, default ~/vig-dagger-runs/r1_start_p80; without it, from Hugging Face, the reference then scored here)
#   1. stage 1 (configs/success_hold_iterative.yaml): the round-1 adaptive collection with the hold, the round-2 MoE
#      and its reference; nothing else of the iteration (no round-2 adaptive collection, no dense policies)
#   2. stage 2 (configs/success_hold_iterative_r2_fixed.yaml): that round-2 MoE as seed 0 with its reference, the p85
#      and p90 collections (200 successful episodes each, the hold on, failed trajectories kept)
#   3. videos of all three collections, stage 2's SWEEP_REPORT.md
#   4. upload to $HF_REPO (public): records, videos, reports, the round-2 MoE; NOT the trajectories (images)
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
VD=$REPO/.venv/bin/vig-dagger
PY=$REPO/.venv/bin/python
C1=configs/success_hold_iterative.yaml
C2=configs/success_hold_iterative_r2_fixed.yaml
OLD=${OLD_RUN:-$HOME/vig-dagger-runs/r1_start_p80}
HF_REPO=${HF_REPO:-chengenwu/success-hold-iterative-r1-adaptive-r2-fixed-p85-p90-plug-charger}
workdir() { $PY -c "import sys; from vig_dagger import config; print(config.load(sys.argv[1])['work_dir'])" "$1"; }
W1=$(workdir $C1)
W2=$(workdir $C2)
say() { echo "$(date '+%F %T') [success-hold] $*"; }
say "repo $(git rev-parse --short HEAD), stage 1 $W1, stage 2 $W2, original run $OLD"
mkdir -p "$W1" "$W2"
free_gb=$(df --output=avail -BG "$W1" | tail -1 | tr -dc 0-9)
if [ "$free_gb" -lt 50 ]; then say "only ${free_gb} GB free in $W1 (about 50 GB needed: failed trajectories are kept); stopping"; exit 1; fi

# ---- 0. the original round-1 inputs
if [ ! -f "$W1/policies/moe/round1/latest.pt" ]; then
  mkdir -p "$W1/data/raw" "$W1/policies/moe"
  if [ -f "$OLD/policies/moe/round1/latest.pt" ] && [ -f "$OLD/policies/moe/round1/demo_scores.npz" ]; then
    say "copying the base demos and the round-1 MoE with its reference from $OLD"
    cp -a "$OLD/data/raw/planner" "$W1/data/raw/"
    mkdir -p "$W1/policies/moe/round1"
    for f in latest.pt run_config.json metrics.jsonl normalization.json thresholds.json demo_scores.npz; do
      if [ -e "$OLD/policies/moe/round1/$f" ]; then cp -a "$OLD/policies/moe/round1/$f" "$W1/policies/moe/round1/"; fi
    done
  else
    say "no original run at $OLD: the base demos and the round-1 MoE from Hugging Face (its reference is scored here)"
    $PY - "$W1" <<'EOF'
import shutil, sys
from pathlib import Path
from huggingface_hub import snapshot_download
w = Path(sys.argv[1])
d = Path(snapshot_download("chengenwu/fast-exp-plug-charger", repo_type="dataset", allow_patterns=["raw/planner/part_000*"]))
(w / "data/raw/planner").mkdir(parents=True, exist_ok=True)
for f in (d / "raw/planner").glob("part_000*"):
    shutil.copy(f, w / "data/raw/planner" / f.name)
m = Path(snapshot_download("chengenwu/r1-moe-fast-expert", allow_patterns=["base/moe/*"]))
(w / "policies/moe/round1").mkdir(parents=True, exist_ok=True)
for f in (m / "base/moe").iterdir():
    shutil.copy(f, w / "policies/moe/round1" / ("train_config.json" if f.name == "run_config.json" else f.name))
EOF
  fi
fi
say "round-1 MoE sha256 $(sha256sum "$W1/policies/moe/round1/latest.pt" | cut -c1-16)"

# ---- 1. stage 1: the round-1 collection with the hold, the round-2 MoE and its reference
RE1='^(dagger_prepare_round1_|dagger_round1_|analyze_round1_|videos_round1_|round_dataset_2$|train/moe/round2$|score_round2_|thresholds_round2$)'
if [ ! -f "$W1/policies/moe/round2/thresholds.json" ]; then
  say "stage 1"
  $VD run -c $C1 --only "$RE1" --dry-run | grep -v " done " || true
  $VD run -c $C1 --only "$RE1"
fi
[ -f "$W1/policies/moe/round2/demo_scores.npz" ] || { say "stage 1 has no round-2 reference; stopping"; exit 1; }

# ---- 2. stage 2: the round-2 MoE as seed 0, p85 and p90
mkdir -p "$W2/data/raw" "$W2/policies/moe/sd0"
[ -e "$W2/data/raw/planner" ] || ln -s "$W1/data/raw/planner" "$W2/data/raw/planner"
if [ ! -f "$W2/policies/moe/sd0/latest.pt" ]; then
  cp -a "$W1/policies/moe/round2/latest.pt" "$W2/policies/moe/sd0/latest.pt"
  for f in thresholds.json demo_scores.npz metrics.jsonl normalization.json; do
    if [ -e "$W1/policies/moe/round2/$f" ]; then cp -a "$W1/policies/moe/round2/$f" "$W2/policies/moe/sd0/"; fi
  done
  # the training config under the name a training does not resume from
  if [ -e "$W1/policies/moe/round2/run_config.json" ]; then
    cp -a "$W1/policies/moe/round2/run_config.json" "$W2/policies/moe/sd0/train_config.json"
  fi
fi
say "stage 2"
$VD run -c $C2 --tasks 2 3 --dry-run | grep -v " done " || true
$VD run -c $C2 --tasks 2 3

# ---- 3. videos and reports
$VD videos -c $C1
$VD videos -c $C2
$VD sweep-report -c $C2 || say "sweep-report failed (the collections are fine; see above)"

# ---- 4. upload (no trajectories)
say "uploading to $HF_REPO"
$PY - "$W1" "$W2" "$HF_REPO" "$(git rev-parse HEAD)" <<'EOF'
import sys
from pathlib import Path
from huggingface_hub import HfApi
w1, w2, repo, commit = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
api = HfApi()
api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
readme = f"""# Success-hold iterative: round 1 adaptive, round-2 MoE, round 2 at fixed p85 / p90 (PlugCharger)

The OLD ITERATIVE run (vast.ai r1_start_p80; its round-1 collection: chengenwu/r1-dagger-collection-plug-charger, its
round-2 MoE: chengenwu/r2-moe-fast-expert-plug-charger) redone with **dagger.policy_success_hold = 30**: when the policy
seats the plug, the expert takes over whatever the score and holds it for 30 steps (arm at its current joint positions,
gripper closed), as at the end of its own plan, so every successful DAgger episode ends with the planner demos' hold.
Code: github.com/david65wu/vig-dagger, branch plugcharger-threshold-sweep, commit {commit[:10]}.

- `stage1/` (configs/success_hold_iterative.yaml): round 1 with the ORIGINAL round-1 MoE and reference, adaptive
  threshold from p80, 100 successful episodes, scenes from 1,000,000; the round-2 MoE trained on the 50 base demos +
  those 100 episodes (random-move steps cut) and its reference (`policies/moe/round2/`)
- `stage2/` (configs/success_hold_iterative_r2_fixed.yaml): that round-2 MoE at fixed p85 and p90 of its reference,
  200 successful episodes each, scenes from 1,100,000, the hold on, failed attempts' videos included; compare the old
  iterative round 2 fixed-threshold sweep (chengenwu/old-iterative-r2-threshold-sweeping-plug-charger)

Per collection: settings.json, episodes/ (one line per attempt), attempts/ (per-step record), videos/. The
trajectories (camera images) are not uploaded.
"""
api.upload_file(path_or_fileobj=readme.encode(), path_in_repo="README.md", repo_id=repo, repo_type="dataset")
records = ["dagger/*/settings.json", "dagger/*/threshold_log.jsonl", "dagger/*/threshold_state.json",
           "dagger/*/episodes/*", "dagger/*/attempts/*", "videos/**", "results/**", "config.json"]
moe = [f"policies/moe/round2/{f}" for f in ("latest.pt", "run_config.json", "metrics.jsonl", "normalization.json",
                                            "thresholds.json", "demo_scores.npz")]
for w, name, extra in ((w1, "stage1", moe), (w2, "stage2", [])):
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(w), path_in_repo=name,
                      allow_patterns=records + extra, commit_message=f"{name} of the success-hold iterative run")
files = [f for f in api.list_repo_files(repo, repo_type="dataset")]
print(f"{repo}: {len(files)} files", flush=True)
EOF
say "done"

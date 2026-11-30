#!/bin/bash
# UPLOAD THE 150-DEMO SWEEP'S TRAJECTORIES AND DENSE POLICIES (2026-11-29): adds to the public dataset
# chengenwu/threshold-sweep-planner150-plug-charger (which so far has the records, videos, reports and the MoE) what
# another machine needs to retrain the sweep's dense policies with the policy's steps cut out of the DAgger data and to
# evaluate the existing dense policies on its own scenes:
#   - dagger/<c>/trajectories/* (the successful DAgger episodes with their camera images) for the seven collections
#   - policies/retrain/<c>/seed0/ (latest.pt, run_config.json, normalization.json, metrics.jsonl, segment-*.json; no
#     step-*.pt) and eval/retrain/<c>/seed0/level1/*.jsonl (their evaluations on this machine)
#   - data/datasets/base/dataset_manifest.json and data/datasets/base/plug_charger/demo_manifest.json (to check that the
#     other machine rebuilds the same 150 base demos)
# Read only on the work directory. One commit per collection; rerun it after an interruption (files already uploaded
# are skipped). It ends by comparing every uploaded file with the local one (size; sha256 for the large files) and
# prints "verified: N files, 0 bad, 0 missing". From the repository root, detached:
#
#   setsid nohup scripts/upload_planner150_trajectories.sh >> ~/vig-dagger-runs/upload_planner150_trajectories.log 2>&1 < /dev/null &
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=$REPO/.venv/bin/python
W=${W:-$HOME/vig-dagger-runs/plugcharger_threshold_planner150}
HF_REPO=${HF_REPO:-chengenwu/threshold-sweep-planner150-plug-charger}
say() { echo "$(date '+%F %T') [upload 150] $*"; }
say "work dir $W -> $HF_REPO"
$PY - "$W" "$HF_REPO" <<'EOF'
import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi

w, repo = Path(sys.argv[1]).expanduser(), sys.argv[2]
api = HfApi()
names = [f"sd0_vig_p{t}_random_move" for t in (65, 70, 75, 80, 85, 90, 95)]

# check everything is there before uploading anything
problems = []
for c in names:
    traj = w / "dagger" / c / "trajectories"
    h5, js = sorted(traj.glob("*.h5")), sorted(traj.glob("*.json"))
    eps = sum(len(json.loads(p.read_text())["episodes"]) for p in js)
    run = w / "policies" / "retrain" / c / "seed0"
    ev = sorted((w / "eval" / "retrain" / c / "seed0" / "level1").glob("*.jsonl"))
    n_ev = sum(len(p.read_text().splitlines()) for p in ev)
    print(f"{c}: {len(h5)} trajectory files, {eps} successful episodes, latest.pt {(run / 'latest.pt').exists()}, "
          f"{n_ev} evaluation episodes", flush=True)
    if not h5 or len(h5) != len(js) or eps < 200:
        problems.append(f"{c}: trajectories incomplete")
    if not (run / "latest.pt").exists() or n_ev < 200:
        problems.append(f"{c}: dense policy or its evaluation missing")
for p in ("data/datasets/base/dataset_manifest.json", "data/datasets/base/plug_charger/demo_manifest.json"):
    if not (w / p).exists():
        problems.append(f"missing {p}")
if problems:
    sys.exit("NOT UPLOADING: " + "; ".join(problems))

api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(w),
                  allow_patterns=["data/datasets/base/dataset_manifest.json",
                                  "data/datasets/base/plug_charger/demo_manifest.json"],
                  commit_message="150-demo sweep: base dataset manifests")
for c in names:
    allow = [f"dagger/{c}/trajectories/*",
             *[f"policies/retrain/{c}/seed0/{f}" for f in ("latest.pt", "run_config.json", "normalization.json",
                                                         "metrics.jsonl", "segment-*.json")],
             f"eval/retrain/{c}/seed0/level1/*.jsonl"]
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(w), allow_patterns=allow,
                      commit_message=f"150-demo sweep {c}: trajectories, dense policy and its evaluation")
    print(f"uploaded {c}", flush=True)

# verify: every local file in the upload against the repo (size; sha256 of the large files)
remote = {f.rfilename: f for f in api.repo_info(repo, repo_type="dataset", files_metadata=True).siblings}
local = [w / "data/datasets/base/dataset_manifest.json", w / "data/datasets/base/plug_charger/demo_manifest.json"]
for c in names:
    local += sorted((w / "dagger" / c / "trajectories").glob("*"))
    run = w / "policies" / "retrain" / c / "seed0"
    local += [run / f for f in ("latest.pt", "run_config.json", "normalization.json", "metrics.jsonl") if (run / f).exists()]
    local += sorted(run.glob("segment-*.json"))
    local += sorted((w / "eval" / "retrain" / c / "seed0" / "level1").glob("*.jsonl"))
ok = bad = missing = 0
for p in local:
    r = remote.get(str(p.relative_to(w)))
    if r is None:
        missing += 1
        print("missing", p, flush=True)
        continue
    good = r.size == p.stat().st_size
    if good and r.lfs is not None:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        good = h.hexdigest() == r.lfs.sha256
    ok, bad = ok + good, bad + (not good)
    if not good:
        print("bad", p, flush=True)
print(f"verified: {ok} files, {bad} bad, {missing} missing", flush=True)
EOF
say "done"

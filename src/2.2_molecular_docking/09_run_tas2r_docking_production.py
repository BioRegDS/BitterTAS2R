from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime
import argparse
import hashlib
import json
import math
import os
import subprocess
import time

import pandas as pd

RECEPTOR_DIR = ROOT / Path("data/receptors/pdbqt")
LIGAND_DIR = ROOT / Path("data/ligands/full")
CENTER_FILE = ROOT / Path("data/receptors/tas2r_pocket_centers.csv")

OUT = ROOT / Path("results/docking_full")
POSE_DIR = OUT / "poses"
LOG_DIR = OUT / "logs"
STATUS_DIR = OUT / "status"

CONFIG = {
    "box_size": 22,
    "exhaustiveness": 8,
    "num_modes": 10,
    "seed": 42,
    "cpu": 1,
}

for directory in (POSE_DIR, LOG_DIR, STATUS_DIR):
    directory.mkdir(parents=True, exist_ok=True)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def get_score(pose):
    if not pose.exists() or pose.stat().st_size == 0:
        return None

    with open(pose) as f:
        for line in f:
            if line.startswith("REMARK VINA RESULT:"):
                try:
                    score = float(line.split()[3])
                    return score if math.isfinite(score) else None
                except (ValueError, IndexError):
                    return None
    return None


def write_json_atomic(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def run_job(job):
    receptor, cid, center, receptor_hash, ligand_hash = job

    receptor_file = RECEPTOR_DIR / f"{receptor}.pdbqt"
    ligand_file = LIGAND_DIR / f"{cid}.pdbqt"

    pose_dir = POSE_DIR / receptor
    log_dir = LOG_DIR / receptor
    status_dir = STATUS_DIR / receptor

    for d in (pose_dir, log_dir, status_dir):
        d.mkdir(parents=True, exist_ok=True)

    pose = pose_dir / f"{cid}.pdbqt"
    log = log_dir / f"{cid}.log"
    status_file = status_dir / f"{cid}.json"

    identity = {
        "config": CONFIG,
        "center": list(center),
        "receptor_sha256": receptor_hash,
        "ligand_sha256": ligand_hash,
    }

    # Reuse results from the pilot only if their score is valid.
    # Pilot results were generated with the same frozen settings.
    if status_file.exists() and pose.exists():
        try:
            old = json.loads(status_file.read_text())
            score = get_score(pose)

            if old.get("success") and score is not None:
                if old.get("identity") == identity:
                    return receptor, cid, "skipped", score, 0.0

                if "identity" not in old and old.get("score") == score:
                    old["identity"] = identity
                    write_json_atomic(status_file, old)
                    return receptor, cid, "skipped", score, 0.0
        except (OSError, ValueError, TypeError):
            pass

    cmd = [
        "vina",
        "--receptor", str(receptor_file),
        "--ligand", str(ligand_file),
        "--center_x", str(center[0]),
        "--center_y", str(center[1]),
        "--center_z", str(center[2]),
        "--size_x", "22",
        "--size_y", "22",
        "--size_z", "22",
        "--exhaustiveness", "8",
        "--num_modes", "10",
        "--seed", "42",
        "--cpu", "1",
        "--out", str(pose),
    ]

    start = time.monotonic()
    returncode = None
    error = None

    try:
        with open(log, "w") as f:
            proc = subprocess.run(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                check=False,
            )
        returncode = proc.returncode
    except Exception as e:
        error = repr(e)

    elapsed = round(time.monotonic() - start, 2)
    score = get_score(pose) if returncode == 0 else None
    success = returncode == 0 and score is not None

    if not success and pose.exists():
        pose.unlink()

    record = {
        "receptor": receptor,
        "compound_id": cid,
        "success": success,
        "score": score,
        "seconds": elapsed,
        "returncode": returncode,
        "error": error,
        "identity": identity,
        "completed_at": datetime.now().isoformat(),
    }

    write_json_atomic(status_file, record)

    return (
        receptor,
        cid,
        "success" if success else "failed",
        score,
        elapsed,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be >= 1")

    centers = pd.read_csv(CENTER_FILE)

    ligands = sorted(
        p for p in LIGAND_DIR.glob("BT*.pdbqt")
        if p.is_file()
    )

    receptors = []
    for _, row in centers.iterrows():
        receptor = str(row.receptor)
        path = RECEPTOR_DIR / f"{receptor}.pdbqt"

        if not path.exists():
            raise FileNotFoundError(path)

        center = (
            float(row.center_x),
            float(row.center_y),
            float(row.center_z),
        )
        receptors.append((receptor, center, file_hash(path)))

    ligand_hashes = {
        p.stem: file_hash(p) for p in ligands
    }

    jobs = [
        (receptor, p.stem, center, rhash, ligand_hashes[p.stem])
        for receptor, center, rhash in receptors
        for p in ligands
    ]

    if args.limit > 0:
        jobs = jobs[:args.limit]

    total = len(jobs)

    print("Receptors:", len(receptors))
    print("Ligands:", len(ligands))
    print("Total jobs:", total)
    print("Workers:", args.workers, flush=True)

    if total != 58475 and args.limit == 0:
        raise RuntimeError(
            f"Expected 58475 jobs, found {total}. "
            "Check input files before proceeding."
        )

    start = time.monotonic()
    completed = 0
    counts = {"success": 0, "failed": 0, "skipped": 0}

    # Keep only a limited number of jobs submitted at once.
    iterator = iter(jobs)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = set()

        def submit_next():
            try:
                job = next(iterator)
            except StopIteration:
                return False
            pending.add(pool.submit(run_job, job))
            return True

        for _ in range(min(args.workers * 2, total)):
            submit_next()

        while pending:
            done, pending = wait(
                pending,
                return_when=FIRST_COMPLETED,
            )

            for future in done:
                try:
                    receptor, cid, status, score, seconds = future.result()
                except Exception as e:
                    print("Worker exception:", repr(e), flush=True)
                    status = "failed"

                counts[status] += 1
                completed += 1

                submit_next()

                if completed % 250 == 0 or completed == total:
                    elapsed_h = (
                        time.monotonic() - start
                    ) / 3600

                    print(
                        f"[{completed}/{total}] "
                        f"success={counts['success']} "
                        f"failed={counts['failed']} "
                        f"skipped={counts['skipped']} "
                        f"elapsed={elapsed_h:.2f}h",
                        flush=True,
                    )

    print("\n=== Final summary ===")
    print(counts)
    print(
        "Wall time (hours):",
        round((time.monotonic() - start) / 3600, 2),
    )
    print("Status directory:", STATUS_DIR)


if __name__ == "__main__":
    main()

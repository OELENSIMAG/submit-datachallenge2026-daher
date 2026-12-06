import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp

import pandas as pd

ROOT = Path(__file__).resolve().parent
EVALUATOR = ROOT / "evaluate_future_soh.py"
METRICS = ["mae_macro_cell_pts", "inference_seconds", "n_origins", "n_pairs", "n_cells"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature(folder):
    return {
        path.relative_to(folder).as_posix(): digest(path)
        for path in sorted(folder.rglob("*"))
        if path.is_file()
        and "__pycache__" not in path.relative_to(folder).parts
        and path.suffix != ".pyc"
    }


def write(path, content, encoding="utf-8"):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding=encoding)
    temporary.replace(path)


def save(run, state):
    write(run / "state.json", json.dumps(state, indent=2, ensure_ascii=False, allow_nan=False))
    rows = [{"submission": name, **item["result"]} for name, item in state["entries"].items()]
    ranking = pd.DataFrame(rows).reindex(columns=["submission", "status", "attempt", *METRICS])
    for column, rank in [("mae_macro_cell_pts", "rank_mae"), ("inference_seconds", "rank_inference")]:
        values = pd.to_numeric(ranking[column], errors="coerce")
        ranking[rank] = values.where(ranking.status.eq("ok")).rank(method="min").astype("Int64")
    ranking = ranking.sort_values(["rank_mae", "rank_inference", "submission"])
    write(run / "classement.csv", ranking.to_csv(index=False), "utf-8-sig")


def evaluate_one(args, folder, attempt):
    report = attempt / "report.json"
    with TemporaryDirectory(prefix="challenge_venv_") as environment, (
        attempt / "evaluation.log"
    ).open("w", encoding="utf-8") as log:
        phase = "installation"
        try:
            if args.launcher is None:
                venv = Path(environment)
                python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
                subprocess.run(
                    [sys.executable, "-m", "venv", "--system-site-packages", str(venv)],
                    check=True, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout,
                )
                subprocess.run(
                    [str(python), "-m", "pip", "--disable-pip-version-check", "install",
                     "--only-binary=:all:", "-r", str(folder / "requirements.txt")],
                    check=True, cwd=folder, stdout=log, stderr=subprocess.STDOUT,
                    timeout=args.timeout,
                )
                worker = [str(python), str(EVALUATOR), "--worker", str(folder / "submission.py")]
            else:
                worker = [sys.executable, str(args.launcher.resolve()), str(folder), str(EVALUATOR)]
            phase = "évaluation"
            command = [
                sys.executable, str(EVALUATOR), "--data-dir", str(args.data_dir),
                "--origin-stride", str(args.origin_stride), "--target-stride", str(args.target_stride),
                "--report", str(report), "--", *worker,
            ]
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
            if process.returncode:
                return {"status": f"échec (code {process.returncode})"}
            data = json.loads(report.read_text(encoding="utf-8"))
            metrics = {key: data[key] for key in METRICS}
            if not all(math.isfinite(value) and value >= 0 for value in metrics.values()):
                raise ValueError("Rapport invalide.")
            return {"status": "ok", **metrics}
        except subprocess.TimeoutExpired:
            return {"status": f"délai dépassé ({phase})"}
        except subprocess.CalledProcessError as exc:
            return {"status": f"installation échouée (code {exc.returncode})"}
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(f"{type(exc).__name__}: {exc}", file=log)
            return {"status": "rapport ou exécution invalide"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--submissions", type=Path, default=ROOT / "submissions")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation_runs")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--origin-stride", type=int, default=8)
    parser.add_argument("--target-stride", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--launcher", type=Path)
    mode.add_argument("--local-trusted", action="store_true")
    args = parser.parse_args()
    if min(args.origin_stride, args.target_stride) < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Strides et délai positifs requis.")

    args.data_dir = args.data_dir.resolve()
    folders = sorted(path.resolve() for path in args.submissions.iterdir() if path.is_dir())
    if not folders:
        parser.error("Aucun dossier de soumission.")
    protocol = {
        "test": digest(args.data_dir / "test.parquet"),
        "schema": digest(args.data_dir / "schema.json"),
        "evaluator": digest(EVALUATOR),
        "launcher": digest(args.launcher) if args.launcher else None,
        "batch": digest(Path(__file__)),
        "origin_stride": args.origin_stride,
        "target_stride": args.target_stride,
    }
    if args.resume:
        run = args.resume.resolve()
        state = json.loads((run / "state.json").read_text(encoding="utf-8"))
        if state["protocol"] != protocol:
            parser.error("Données ou protocole modifiés. Lancez un nouveau lot.")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        run = Path(mkdtemp(prefix="run_", dir=args.output.resolve()))
        state = {"protocol": protocol, "entries": {}}

    print(f"Résultats dans {run}", flush=True)
    previous = state["entries"]
    state["entries"] = {}
    for folder in folders:
        fingerprint = signature(folder)
        entry = previous.get(folder.name)
        if not entry or entry["signature"] != fingerprint:
            entry = {"signature": fingerprint, "result": {"status": "en attente"}}
        state["entries"][folder.name] = entry
    save(run, state)

    for folder in folders:
        entry = state["entries"][folder.name]
        if entry["result"]["status"] == "ok":
            print(f"{folder.name} | résultat réutilisé", flush=True)
            continue

        team = run / folder.name
        team.mkdir(exist_ok=True)
        attempt = Path(mkdtemp(prefix="tentative_", dir=team))
        name = attempt.relative_to(run).as_posix()
        entry["result"] = {"status": "en cours", "attempt": name}
        save(run, state)
        print(f"{folder.name} | évaluation", flush=True)

        try:
            files = entry["signature"]
            if "submission.py" not in files:
                result = {"status": "submission.py absent"}
            elif "requirements.txt" not in files:
                result = {"status": "requirements.txt absent"}
            else:
                result = evaluate_one(args, folder, attempt)
        except KeyboardInterrupt:
            entry["result"] = {"status": "interrompue", "attempt": name}
            save(run, state)
            return 130

        entry["result"] = {**result, "attempt": name}
        save(run, state)
        print(f"{folder.name} | {result['status']}", flush=True)

    print(f"Classement dans {run / 'classement.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

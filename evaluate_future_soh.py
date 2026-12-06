import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd


def send(stream, message):
    stream.write(json.dumps(message, allow_nan=False) + "\n")
    stream.flush()


def run_worker(path):
    protocol = sys.stdout
    with redirect_stdout(sys.stderr):
        sys.path.insert(0, str(path.resolve().parent))
        spec = importlib.util.spec_from_file_location("submission", path)
        submission = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = submission
        spec.loader.exec_module(submission)
        trained = submission.load_model()
        send(protocol, {"ok": True})
        model = history = None

        for line in sys.stdin:
            request = json.loads(line)
            if request["action"] == "start_cell":
                model = deepcopy(trained)
                history = None
                send(protocol, {"ok": True})
            elif request["action"] == "predict":
                rows = pd.DataFrame(request["rows"], columns=request["columns"])
                history = rows if history is None else pd.concat(
                    [history, rows], ignore_index=True
                )
                targets = np.asarray(request["target_efc"], dtype=float)
                predicted = np.asarray(
                    submission.predict(model, history.copy(), targets), dtype=float
                )
                if predicted.shape != targets.shape or not np.isfinite(predicted).all():
                    raise ValueError("Une prédiction finie par cible est requise.")
                send(protocol, {"prediction": predicted.tolist()})
            else:
                raise ValueError("Action inconnue.")


def evaluate(args):
    schema = json.loads((args.data_dir / "schema.json").read_text(encoding="utf-8-sig"))
    features = schema["features"]
    private = ["cell_id", "domain_id", "point_index", "soh_pct"]
    if set(private) & set(features):
        raise ValueError("Une colonne privée figure dans les caractéristiques.")
    test = pd.read_parquet(args.data_dir / "test.parquet", columns=private + features)
    scores = []
    elapsed = 0.0
    n_origins = n_pairs = 0

    with subprocess.Popen(
        args.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, encoding="utf-8",
    ) as worker:
        def receive():
            line = worker.stdout.readline()
            if not line:
                raise RuntimeError("Le worker a fermé la connexion.")
            return json.loads(line)

        try:
            if receive() != {"ok": True}:
                raise RuntimeError("Le worker n'a pas confirmé le chargement.")

            for cell_id, group in test.groupby("cell_id", sort=False):
                group = group.sort_values("point_index")
                efc = group["EFC"].to_numpy(dtype=float)
                truth = group["soh_pct"].to_numpy(dtype=float)
                if not (np.isfinite(efc).all() and np.isfinite(truth).all()):
                    raise ValueError(f"EFC ou SoH non fini pour {cell_id}.")

                rows = json.loads(group[features].to_json(orient="values", double_precision=15))
                send(worker.stdin, {"action": "start_cell"})
                if receive() != {"ok": True}:
                    raise RuntimeError("Le worker n'a pas confirmé le début de cellule.")

                sent = count = 0
                errors = 0.0
                for origin in range(0, len(group), args.origin_stride):
                    targets = np.arange(origin + args.target_stride, len(group), args.target_stride)
                    targets = targets[efc[targets] > efc[origin]]
                    if not targets.size:
                        continue

                    request = {
                        "action": "predict", "columns": features,
                        "rows": rows[sent:origin + 1], "target_efc": efc[targets].tolist(),
                    }
                    start = perf_counter()
                    send(worker.stdin, request)
                    reply = receive()
                    elapsed += perf_counter() - start
                    predicted = np.asarray(reply["prediction"], dtype=float)
                    if predicted.shape != targets.shape or not np.isfinite(predicted).all():
                        raise ValueError(f"Réponse invalide pour {cell_id}.")
                    errors += float(np.abs(predicted - truth[targets]).sum())
                    count += len(targets)
                    n_origins += 1
                    sent = origin + 1

                if count:
                    scores.append((group["domain_id"].iloc[0], errors / count))
                    n_pairs += count

            worker.stdin.close()
            if worker.wait():
                raise RuntimeError("Le worker s'est terminé en erreur.")
        except BaseException:
            if worker.poll() is None:
                worker.kill()
            raise

    if not scores:
        raise ValueError("Aucune paire évaluée.")
    per_cell = pd.DataFrame(scores, columns=["domain_id", "mae"])
    report = {
        "mae_macro_cell_pts": float(per_cell["mae"].mean()),
        "mae_by_domain_pts": per_cell.groupby("domain_id")["mae"].mean().to_dict(),
        "inference_seconds": elapsed,
        "n_origins": n_origins, "n_pairs": n_pairs, "n_cells": len(scores),
    }
    if args.report:
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"MAE macro cellule : {report['mae_macro_cell_pts']:.5f} points")
    for domain, mae in report["mae_by_domain_pts"].items():
        print(f"{domain} : {mae:.5f} points")
    print(f"Temps total de prédiction : {elapsed:.2f} s")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        run_worker(Path(sys.argv[2]))
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--origin-stride", type=int, default=8)
    parser.add_argument("--target-stride", type=int, default=8)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command[:1] == ["--"]:
        args.command.pop(0)
    if not args.command or min(args.origin_stride, args.target_stride) < 1:
        parser.error("Commande worker et strides positifs requis.")
    evaluate(args)


if __name__ == "__main__":
    main()

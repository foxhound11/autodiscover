from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import traceback
import uuid
from pathlib import Path


def load_candidate(candidate_path: Path):
    module_name = f"candidate_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, candidate_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load candidate from {candidate_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate_candidate(candidate_path: str | Path, seeds: list[int]) -> dict[str, object]:
    resolved_path = Path(candidate_path).resolve()
    try:
        module = load_candidate(resolved_path)
        if not hasattr(module, "run_trial"):
            raise AttributeError("Candidate must define run_trial(seed: int).")

        runs: list[dict[str, float | int]] = []
        for seed in seeds:
            raw = module.run_trial(seed=seed)
            if not isinstance(raw, dict):
                raise TypeError("run_trial must return a dictionary of metrics.")
            runs.append(
                {
                    "seed": seed,
                    "train_bpc": float(raw["train_bpc"]),
                    "val_bpc": float(raw["val_bpc"]),
                    "runtime_seconds": float(raw["runtime_seconds"]),
                    "parameter_count": int(raw["parameter_count"]),
                }
            )

        val_bpcs = [float(run["val_bpc"]) for run in runs]
        train_bpcs = [float(run["train_bpc"]) for run in runs]
        runtimes = [float(run["runtime_seconds"]) for run in runs]
        parameter_counts = [int(run["parameter_count"]) for run in runs]

        mean_val = statistics.fmean(val_bpcs)
        val_std = statistics.pstdev(val_bpcs) if len(val_bpcs) > 1 else 0.0
        mean_train = statistics.fmean(train_bpcs)
        mean_runtime = statistics.fmean(runtimes)
        mean_params = statistics.fmean(parameter_counts)

        runtime_penalty = mean_runtime / 120.0
        size_penalty = mean_params / 250000.0
        stability_penalty = val_std * 0.35
        combined_score = -(mean_val + stability_penalty + runtime_penalty + size_penalty)

        return {
            "status": "ok",
            "candidate_path": str(resolved_path),
            "combined_score": float(combined_score),
            "mean_val_bpc": float(mean_val),
            "mean_train_bpc": float(mean_train),
            "val_bpc_std": float(val_std),
            "mean_runtime_seconds": float(mean_runtime),
            "mean_parameter_count": int(round(mean_params)),
            "per_seed": runs,
            "score_breakdown": {
                "loss_term": float(mean_val),
                "stability_penalty": float(stability_penalty),
                "runtime_penalty": float(runtime_penalty),
                "size_penalty": float(size_penalty),
            },
        }
    except Exception as exc:
        return {
            "status": "error",
            "candidate_path": str(resolved_path),
            "combined_score": -1_000_000_000.0,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a mutable candidate program.")
    parser.add_argument("candidate_path", help="Path to a candidate Python file.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1], help="Seeds used for evaluation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_candidate(args.candidate_path, args.seeds)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


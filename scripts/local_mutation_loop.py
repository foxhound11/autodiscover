from __future__ import annotations

import argparse
import ast
import json
import pprint
import random
import re
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = ROOT / "benchmarks" / "tiny_char_mlp"
sys.path.insert(0, str(BENCHMARK_DIR))

from evaluator import evaluate_candidate

SEARCH_BLOCK = re.compile(
    r"# SEARCH_SPACE_START\nSEARCH_SPACE = (\{.*?\})\n# SEARCH_SPACE_END",
    re.DOTALL,
)

INT_BOUNDS = {
    "context_len": (4, 24),
    "embed_dim": (8, 64),
    "hidden_dim": (16, 160),
    "steps": (80, 500),
    "batch_size": (16, 256),
}

FLOAT_BOUNDS = {
    "learning_rate": (0.01, 0.8),
    "lr_decay": (0.95, 0.9995),
    "momentum": (0.0, 0.97),
    "weight_decay": (0.0, 0.02),
    "init_scale": (0.01, 0.2),
    "gradient_clip": (0.1, 5.0),
}

CHOICES = {
    "activation": ["tanh", "relu"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a cheap local mutation loop.")
    parser.add_argument(
        "--candidate",
        default=str(BENCHMARK_DIR / "initial_solution.py"),
        help="Candidate program to mutate.",
    )
    parser.add_argument("--iterations", type=int, default=12, help="How many mutations to try.")
    parser.add_argument("--seed", type=int, default=7, help="Mutation RNG seed.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1], help="Evaluation seeds.")
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "runs" / "local_search"),
        help="Directory for generated candidates and logs.",
    )
    return parser.parse_args()


def read_search_space(text: str) -> dict[str, object]:
    match = SEARCH_BLOCK.search(text)
    if match is None:
        raise ValueError("Could not locate SEARCH_SPACE block.")
    return ast.literal_eval(match.group(1))


def write_search_space(text: str, search_space: dict[str, object]) -> str:
    rendered = pprint.pformat(search_space, sort_dicts=False, width=88)
    replacement = "# SEARCH_SPACE_START\nSEARCH_SPACE = " + rendered + "\n# SEARCH_SPACE_END"
    return SEARCH_BLOCK.sub(replacement, text, count=1)


def mutate_int(value: int, bounds: tuple[int, int], rng: random.Random) -> int:
    lower, upper = bounds
    candidate = int(round(value * rng.uniform(0.75, 1.35) + rng.choice([-2, -1, 1, 2])))
    candidate = max(lower, min(upper, candidate))
    if candidate == value:
        candidate = value + 1 if value < upper else value - 1
    return max(lower, min(upper, candidate))


def mutate_float(value: float, bounds: tuple[float, float], rng: random.Random) -> float:
    lower, upper = bounds
    factor = rng.uniform(0.7, 1.35)
    candidate = value * factor
    candidate = max(lower, min(upper, candidate))
    if abs(candidate - value) < 1e-12:
        candidate = min(upper, value + 0.01) if value < upper else max(lower, value - 0.01)
    return round(candidate, 6)


def mutate_choice(value: str, choices: list[str], rng: random.Random) -> str:
    options = [choice for choice in choices if choice != value]
    if not options:
        return value
    return rng.choice(options)


def mutate_space(search_space: dict[str, object], rng: random.Random) -> tuple[dict[str, object], list[dict[str, object]]]:
    mutated = deepcopy(search_space)
    mutable_keys = list(search_space.keys())
    edits: list[dict[str, object]] = []
    edit_count = rng.randint(1, min(3, len(mutable_keys)))

    for key in rng.sample(mutable_keys, edit_count):
        old_value = mutated[key]
        if key in INT_BOUNDS:
            new_value = mutate_int(int(old_value), INT_BOUNDS[key], rng)
        elif key in FLOAT_BOUNDS:
            new_value = mutate_float(float(old_value), FLOAT_BOUNDS[key], rng)
        elif key in CHOICES:
            new_value = mutate_choice(str(old_value), CHOICES[key], rng)
        else:
            continue

        mutated[key] = new_value
        edits.append({"key": key, "old": old_value, "new": new_value})

    return mutated, edits


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    candidate_path = Path(args.candidate).resolve()
    output_dir = Path(args.output_dir).resolve()
    candidate_dir = output_dir / "candidates"
    ensure_directory(candidate_dir)

    rng = random.Random(args.seed)
    best_text = candidate_path.read_text(encoding="utf-8")
    best_result = evaluate_candidate(candidate_path, args.seeds)
    journal_path = output_dir / "journal.jsonl"
    best_candidate_path = candidate_path

    baseline_record = {
        "iteration": 0,
        "accepted": True,
        "candidate_path": str(candidate_path),
        "edits": [],
        "result": best_result,
    }
    journal_path.write_text(json.dumps(baseline_record) + "\n", encoding="utf-8")

    for iteration in range(1, args.iterations + 1):
        current_space = read_search_space(best_text)
        mutated_space, edits = mutate_space(current_space, rng)
        mutated_text = write_search_space(best_text, mutated_space)
        generated_candidate = candidate_dir / f"candidate_{iteration:03d}.py"
        generated_candidate.write_text(mutated_text, encoding="utf-8")

        result = evaluate_candidate(generated_candidate, args.seeds)
        accepted = float(result["combined_score"]) > float(best_result["combined_score"])
        record = {
            "iteration": iteration,
            "accepted": accepted,
            "candidate_path": str(generated_candidate),
            "edits": edits,
            "result": result,
        }
        with journal_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

        if accepted:
            best_text = mutated_text
            best_result = result
            best_candidate_path = generated_candidate
            (output_dir / "best_solution.py").write_text(best_text, encoding="utf-8")

    summary = {
        "best_candidate_path": str(best_candidate_path),
        "best_combined_score": best_result["combined_score"],
        "best_mean_val_bpc": best_result.get("mean_val_bpc"),
        "journal_path": str(journal_path),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()


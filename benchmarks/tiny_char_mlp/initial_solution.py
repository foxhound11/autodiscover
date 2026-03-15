from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORPUS_PATH = HERE / "corpus.txt"

# SEARCH_SPACE_START
SEARCH_SPACE = {
    "context_len": 12,
    "embed_dim": 24,
    "hidden_dim": 72,
    "steps": 240,
    "batch_size": 64,
    "learning_rate": 0.22,
    "lr_decay": 0.997,
    "momentum": 0.85,
    "weight_decay": 0.0005,
    "init_scale": 0.08,
    "gradient_clip": 1.2,
    "activation": "tanh",
}
# SEARCH_SPACE_END


def load_corpus() -> str:
    return CORPUS_PATH.read_text(encoding="utf-8")


def build_dataset(text: str, context_len: int) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], int]:
    chars = sorted(set(text))
    stoi = {char: idx for idx, char in enumerate(chars)}
    encoded = np.array([stoi[char] for char in text], dtype=np.int64)
    total = len(encoded) - context_len
    if total < 32:
        raise ValueError("Corpus is too small for the requested context length.")

    x = np.zeros((total, context_len), dtype=np.int64)
    y = np.zeros(total, dtype=np.int64)
    for idx in range(context_len, len(encoded)):
        row = idx - context_len
        x[row] = encoded[row:idx]
        y[row] = encoded[idx]

    split = max(int(total * 0.85), 1)
    if split >= total:
        split = total - 1
    train = (x[:split], y[:split])
    val = (x[split:], y[split:])
    return train, val, len(chars)


def init_params(rng: np.random.Generator, vocab_size: int, config: dict[str, float | int | str]) -> dict[str, np.ndarray]:
    embed_dim = int(config["embed_dim"])
    hidden_dim = int(config["hidden_dim"])
    scale = float(config["init_scale"])
    return {
        "E": rng.normal(0.0, scale, size=(vocab_size, embed_dim)),
        "W1": rng.normal(0.0, scale, size=(embed_dim, hidden_dim)),
        "b1": np.zeros(hidden_dim),
        "W2": rng.normal(0.0, scale, size=(hidden_dim, vocab_size)),
        "b2": np.zeros(vocab_size),
    }


def activation_forward(name: str, x: np.ndarray) -> np.ndarray:
    if name == "tanh":
        return np.tanh(x)
    if name == "relu":
        return np.maximum(x, 0.0)
    raise ValueError(f"Unsupported activation: {name}")


def activation_backward(name: str, pre_activation: np.ndarray, activated: np.ndarray) -> np.ndarray:
    if name == "tanh":
        return 1.0 - activated * activated
    if name == "relu":
        return (pre_activation > 0.0).astype(np.float64)
    raise ValueError(f"Unsupported activation: {name}")


def forward_only(
    params: dict[str, np.ndarray],
    batch_x: np.ndarray,
    activation_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    embedded = params["E"][batch_x]
    pooled = embedded.mean(axis=1)
    hidden_pre = pooled @ params["W1"] + params["b1"]
    hidden = activation_forward(activation_name, hidden_pre)
    logits = hidden @ params["W2"] + params["b2"]
    return pooled, hidden_pre, logits


def loss_and_grads(
    params: dict[str, np.ndarray],
    batch_x: np.ndarray,
    batch_y: np.ndarray,
    activation_name: str,
) -> tuple[float, dict[str, np.ndarray]]:
    embedded = params["E"][batch_x]
    pooled = embedded.mean(axis=1)
    hidden_pre = pooled @ params["W1"] + params["b1"]
    hidden = activation_forward(activation_name, hidden_pre)
    logits = hidden @ params["W2"] + params["b2"]

    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    batch_size = batch_x.shape[0]
    loss = -np.log(probs[np.arange(batch_size), batch_y] + 1e-12).mean()

    dlogits = probs
    dlogits[np.arange(batch_size), batch_y] -= 1.0
    dlogits /= batch_size

    grads: dict[str, np.ndarray] = {}
    grads["W2"] = hidden.T @ dlogits
    grads["b2"] = dlogits.sum(axis=0)

    dhidden = dlogits @ params["W2"].T
    dpre = dhidden * activation_backward(activation_name, hidden_pre, hidden)
    grads["W1"] = pooled.T @ dpre
    grads["b1"] = dpre.sum(axis=0)

    dpooled = dpre @ params["W1"].T
    context_len = batch_x.shape[1]
    dembedded = np.repeat((dpooled / context_len)[:, None, :], context_len, axis=1)
    grads["E"] = np.zeros_like(params["E"])
    np.add.at(grads["E"], batch_x, dembedded)
    return float(loss), grads


def add_weight_decay(
    grads: dict[str, np.ndarray],
    params: dict[str, np.ndarray],
    weight_decay: float,
) -> None:
    if weight_decay <= 0.0:
        return
    for name in ("E", "W1", "W2"):
        grads[name] = grads[name] + weight_decay * params[name]


def clip_grads(grads: dict[str, np.ndarray], clip_value: float) -> float:
    squared_norm = 0.0
    for grad in grads.values():
        squared_norm += float(np.sum(grad * grad))
    global_norm = math.sqrt(squared_norm)
    if clip_value > 0.0 and global_norm > clip_value:
        scale = clip_value / (global_norm + 1e-12)
        for name in grads:
            grads[name] *= scale
    return global_norm


def evaluate(
    params: dict[str, np.ndarray],
    data_x: np.ndarray,
    data_y: np.ndarray,
    activation_name: str,
    batch_size: int,
) -> float:
    total_loss = 0.0
    total_items = 0
    for start in range(0, len(data_x), batch_size):
        batch_x = data_x[start : start + batch_size]
        batch_y = data_y[start : start + batch_size]
        _, _, logits = forward_only(params, batch_x, activation_name)
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_partition = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        log_probs = shifted - log_partition
        loss = -log_probs[np.arange(len(batch_x)), batch_y].sum()
        total_loss += float(loss)
        total_items += len(batch_x)
    mean_nats = total_loss / max(total_items, 1)
    return mean_nats / math.log(2.0)


def run_trial(seed: int = 0) -> dict[str, float | int | str]:
    start_time = time.perf_counter()
    config = dict(SEARCH_SPACE)
    rng = np.random.default_rng(seed)

    train, val, vocab_size = build_dataset(load_corpus(), int(config["context_len"]))
    train_x, train_y = train
    val_x, val_y = val
    batch_size = min(int(config["batch_size"]), len(train_x))
    params = init_params(rng, vocab_size, config)
    velocity = {name: np.zeros_like(value) for name, value in params.items()}
    activation_name = str(config["activation"])

    base_lr = float(config["learning_rate"])
    lr_decay = float(config["lr_decay"])
    momentum = float(config["momentum"])
    weight_decay = float(config["weight_decay"])
    gradient_clip = float(config["gradient_clip"])
    steps = int(config["steps"])
    last_grad_norm = 0.0

    for step in range(steps):
        batch_indices = rng.integers(0, len(train_x), size=batch_size)
        batch_x = train_x[batch_indices]
        batch_y = train_y[batch_indices]
        _, grads = loss_and_grads(params, batch_x, batch_y, activation_name)
        add_weight_decay(grads, params, weight_decay)
        last_grad_norm = clip_grads(grads, gradient_clip)
        lr = base_lr * (lr_decay ** step)

        for name in params:
            velocity[name] = momentum * velocity[name] - lr * grads[name]
            params[name] += velocity[name]

    eval_batch_size = min(256, len(train_x))
    train_eval_count = min(1024, len(train_x))
    train_bpc = evaluate(params, train_x[:train_eval_count], train_y[:train_eval_count], activation_name, eval_batch_size)
    val_bpc = evaluate(params, val_x, val_y, activation_name, eval_batch_size)
    runtime = time.perf_counter() - start_time
    parameter_count = int(sum(value.size for value in params.values()))

    return {
        "train_bpc": float(train_bpc),
        "val_bpc": float(val_bpc),
        "runtime_seconds": float(runtime),
        "parameter_count": parameter_count,
        "last_grad_norm": float(last_grad_norm),
        "vocab_size": vocab_size,
    }


if __name__ == "__main__":
    result = run_trial(seed=0)
    for key, value in result.items():
        print(f"{key}: {value}")



from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numba import njit

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
GAMMA = 0.99
EFF = 0.85
ACTIONS = np.array([-1, 0, 1])  # battery MWh change: discharge, idle, charge
SEEDS = [1, 2, 3, 4, 5]


def load():
    """Load prices, reject gaps or duplicates, and derive the Pacific hour."""
    prices = (
        pd.read_csv(ROOT / "data/np15.csv", parse_dates=["utc_time"])
        .sort_values("utc_time")
        .reset_index(drop=True)
    )
    if prices.utc_time.duplicated().any() or prices.price_mwh.isna().any():
        raise ValueError("Duplicate timestamps or missing prices in data/np15.csv")
    intervals = prices.utc_time.diff().iloc[1:]
    if not (intervals == pd.Timedelta(hours=1)).all():
        raise ValueError(
            f"Expected hourly data; found intervals: {intervals.value_counts()}"
        )
    prices["hour"] = prices.utc_time.dt.tz_convert("America/Los_Angeles").dt.hour
    return prices


def valid(energy, action):
    """An action changes stored energy by -1, 0, or 1 MWh."""
    return 0 <= energy + action <= 4


def reward(price, action):
    """Hourly cashflow in dollars, assuming all losses occur on discharge."""
    if action == -1:
        return price * EFF  # Sell 0.85 MWh for each MWh removed.
    if action == 1:
        return -price  # Buy 1 MWh and add it to storage.
    return 0.0


def prep(data, bucket_count, alpha=1):
    """Split by time and estimate price buckets and transitions from training only.

    transitions[hour, current_bucket, next_bucket] is the estimated probability
    of the next hour's bucket. Laplace smoothing begins every count at alpha.
    """
    train = data[data.utc_time < pd.Timestamp("2026-01-01", tz="UTC")].copy()
    validation = data[
        (data.utc_time >= pd.Timestamp("2026-01-01", tz="UTC"))
        & (data.utc_time < pd.Timestamp("2026-04-01", tz="UTC"))
    ].copy()
    test = data[data.utc_time >= pd.Timestamp("2026-04-01", tz="UTC")].copy()
    edges = np.quantile(train.price_mwh, np.arange(1, bucket_count) / bucket_count)
    if len(np.unique(edges)) != bucket_count - 1:
        raise ValueError("Training quantiles do not define distinct price buckets")
    for split in (train, validation, test):
        split["bucket"] = np.searchsorted(edges, split.price_mwh, side="right")
    transitions = np.full((24, bucket_count, bucket_count), float(alpha))
    bucket_means = (
        train.groupby("bucket").price_mwh.mean().reindex(range(bucket_count)).to_numpy()
    )
    hours = train.hour.to_numpy()
    buckets = train.bucket.to_numpy()
    for t in range(len(train) - 1):
        transitions[hours[t], buckets[t], buckets[t + 1]] += 1
    transitions /= transitions.sum(axis=2, keepdims=True)
    return train, validation, test, edges, transitions, bucket_means


def q_model(values, transitions, bucket_means):
    """Return Bellman action values indexed by hour, bucket, energy, action."""
    action_values = np.full((24, len(bucket_means), 5, 3), -np.inf)
    for hour in range(24):
        # Matrix multiplication averages next-state values over next price buckets.
        expected_next = transitions[hour] @ values[(hour + 1) % 24]
        for energy in range(5):
            for action_index, action in enumerate(ACTIONS):
                if valid(energy, action):
                    action_values[hour, :, energy, action_index] = (
                        reward(bucket_means, action)
                        + GAMMA * expected_next[:, energy + action]
                    )
    return action_values


def value_iteration(transitions, bucket_means):
    """Apply the optimal Bellman update until the largest change is tiny."""
    values = np.zeros((24, len(bucket_means), 5))
    steps = 0
    while True:
        updated = q_model(values, transitions, bucket_means).max(axis=3)
        difference = np.max(np.abs(updated - values))
        values = updated
        steps += 1
        if difference < 1e-8:
            break
        if steps > 10000:
            raise RuntimeError("Value iteration did not converge")
    policy = np.argmax(q_model(values, transitions, bucket_means), axis=3)
    return policy, values, steps, float(difference)


def policy_iteration(transitions, bucket_means):
    """Alternate evaluation and improvement until the policy stops changing."""
    policy = np.ones((24, len(bucket_means), 5), dtype=int)  # Start with idle.
    values = np.zeros(policy.shape)
    rounds = 0
    while True:
        for _ in range(10000):
            action_values = q_model(values, transitions, bucket_means)
            updated = np.take_along_axis(action_values, policy[..., None], axis=3)[
                ..., 0
            ]
            if np.max(abs(updated - values)) < 1e-8:
                values = updated
                break
            values = updated
        improved = np.argmax(q_model(values, transitions, bucket_means), axis=3)
        rounds += 1
        if np.array_equal(improved, policy):
            return improved, values, rounds
        policy = improved
        if rounds > 100:
            raise RuntimeError("Policy iteration did not converge")


@njit
def learn_q_core(hours, buckets, prices, bucket_count, seed, epochs):
    """Replay observed prices using epsilon-greedy tabular Q-learning.

    Numba compiles this loop for speed. Its random seed is fixed per run.
    Each pass starts at 2 MWh and stops before the training boundary.
    """
    np.random.seed(seed)
    q_values = np.zeros((24, bucket_count, 5, 3))
    visits = np.zeros(q_values.shape, dtype=np.int64)
    for epoch in range(epochs):
        energy = 2
        epsilon = max(0.05, 0.8 * (0.96**epoch))
        for t in range(len(prices) - 1):
            hour, bucket = hours[t], buckets[t]
            allowed = np.array([i for i in range(3) if 0 <= energy + ACTIONS[i] <= 4])
            if np.random.random() < epsilon:
                action_index = allowed[np.random.randint(len(allowed))]
            else:
                action_index = allowed[
                    np.argmax(q_values[hour, bucket, energy, allowed])
                ]
            action = ACTIONS[action_index]
            next_energy = energy + action
            next_allowed = np.array(
                [i for i in range(3) if 0 <= next_energy + ACTIONS[i] <= 4]
            )
            cashflow = (
                prices[t] * EFF
                if action == -1
                else (-prices[t] if action == 1 else 0.0)
            )
            next_best = np.max(
                q_values[hours[t + 1], buckets[t + 1], next_energy, next_allowed]
            )
            target = cashflow + GAMMA * next_best
            visits[hour, bucket, energy, action_index] += 1
            rate = 0.5 / visits[hour, bucket, energy, action_index] ** 0.6
            current = q_values[hour, bucket, energy, action_index]
            q_values[hour, bucket, energy, action_index] += rate * (target - current)
            energy = next_energy
    return q_values


def q_learning(train, bucket_count, seed, epochs=100):
    """Train Q-values, forbid invalid actions, and return a greedy policy."""
    q_values = learn_q_core(
        train.hour.to_numpy(),
        train.bucket.to_numpy(),
        train.price_mwh.to_numpy(),
        bucket_count,
        seed,
        epochs,
    )
    for energy in range(5):
        for action_index, action in enumerate(ACTIONS):
            if not valid(energy, action):
                q_values[:, :, energy, action_index] = -np.inf
    return np.argmax(q_values, axis=3)


def run_policy(data, pi=None, mode="model", edges=None):
    """Replay a held-out price series and mark the final inventory to market."""
    prices = data.price_mwh.to_numpy()
    hours = data.hour.to_numpy()
    buckets = data.bucket.to_numpy()
    energy = 2
    cashflow = 0
    discharge_count = 0
    for price, hour, bucket in zip(prices, hours, buckets):
        if mode == "idle":
            action = 0
        elif mode == "threshold":
            if price < edges[0] and energy < 4:
                action = 1
            elif price >= edges[-1] and energy > 0:
                action = -1
            else:
                action = 0
        else:
            action = int(ACTIONS[pi[hour, bucket, energy]])
        if not valid(energy, action):
            raise ValueError("Policy selected an invalid battery action")
        cashflow += reward(price, action)
        energy += action
        discharge_count += action == -1
    # This terminal value is a convention, not another executable dispatch.
    terminal_value = energy * EFF * prices[-1]
    return {
        "cashflow": cashflow,
        "terminal_soc": energy,
        "terminal_value": terminal_value,
        "net_value": cashflow + terminal_value,
        "cycles": discharge_count / 4,
    }


def oracle(data):
    """Compute the perfect-future-knowledge bound by backward dynamic programming."""
    prices = data.price_mwh.to_numpy()
    future_values = np.arange(5) * EFF * prices[-1]
    for price in prices[::-1]:
        current_values = np.empty(5)
        for energy in range(5):
            current_values[energy] = max(
                reward(price, action) + future_values[energy + action]
                for action in ACTIONS
                if valid(energy, action)
            )
        future_values = current_values
    return float(future_values[2])


def main():
    """Run all configurations, save raw metrics, diagnostics, and figures."""
    start = time.time()
    d = load()
    results = []
    diag = {}
    for k in (3, 5, 8):
        train, val, test, edges, p, means = prep(d, k)
        pi, v, steps, delta = value_iteration(p, means)
        pi2, v2, iterations = policy_iteration(p, means)
        diag[str(k)] = {
            "edges": edges.tolist(),
            "means": means.tolist(),
            "value_iterations": steps,
            "policy_iterations": iterations,
            "vi_residual": delta,
            "max_value_difference": float(np.max(abs(v - v2))),
            "policy_disagreements": int(np.sum(pi != pi2)),
            "transition_row_error": float(np.max(abs(p.sum(axis=2) - 1))),
        }
        for name, part in [("validation", val), ("test", test)]:
            for label, policy, mode in [
                ("idle", None, "idle"),
                ("quantile_threshold", None, "threshold"),
                ("value_iteration", pi, "model"),
                ("policy_iteration", pi2, "model"),
            ]:
                results.append(
                    {
                        "buckets": k,
                        "split": name,
                        "method": label,
                        "seed": None,
                        **run_policy(part, policy, mode, edges),
                    }
                )
            if k == 5:
                results.append(
                    {
                        "buckets": k,
                        "split": name,
                        "method": "perfect_foresight_upper_bound",
                        "seed": None,
                        "cashflow": None,
                        "terminal_soc": None,
                        "terminal_value": None,
                        "net_value": oracle(part),
                        "cycles": None,
                    }
                )
        for seed in SEEDS:
            qp = q_learning(train, k, seed)
            for name, part in [("validation", val), ("test", test)]:
                results.append(
                    {
                        "buckets": k,
                        "split": name,
                        "method": "q_learning",
                        "seed": seed,
                        **run_policy(part, qp),
                    }
                )
        print(
            "finished buckets", k, "seconds", round(time.time() - start, 1), flush=True
        )
    pd.DataFrame(results).to_csv(OUT / "results.csv", index=False)
    summary = {
        "start_utc": str(d.utc_time.iloc[0]),
        "end_utc": str(d.utc_time.iloc[-1]),
        "hours": len(d),
        "train_hours": len(train),
        "validation_hours": len(val),
        "test_hours": len(test),
        "gamma": GAMMA,
        "round_trip_efficiency": EFF,
        "diagnostics": diag,
        "seeds": SEEDS,
        "q_epochs": 100,
    }
    (OUT / "diagnostics.json").write_text(json.dumps(summary, indent=2))
    df = pd.DataFrame(results)
    test = (
        df[(df.split == "test") & (df.buckets == 5)]
        .groupby("method")
        .net_value.agg(["mean", "std"])
        .sort_values("mean")
    )
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(test.index, test["mean"], xerr=test["std"].fillna(0), color="#457b9d")
    ax.set_xlabel("Test-period revenue plus terminal energy value ($)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "test_comparison.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3))
    train.groupby("hour").price_mwh.mean().plot(ax=ax, color="#1d3557")
    ax.set(xlabel="Pacific hour", ylabel="Training mean price ($/MWh)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "hourly_prices.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

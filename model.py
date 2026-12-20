"""Queue simulation, model training and evaluation.

The data is SIMULATED. Slot and organisation factors are assumptions, not measurements.
"""
import heapq
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

TYPES = {"Hospital": 1.10, "Bank": 0.95, "College": 1.00}
SLOTS = {"Morning": 1.15, "Afternoon": 1.00, "Evening": 0.90}


def simulate_wait(rng, people, counters, mean_service):
    """Minutes until a new arrival is served, assuming all counters are busy."""
    draw = lambda: rng.gamma(2.0, mean_service / 2.0)
    free_at = [draw() * rng.random() for _ in range(counters)]
    heapq.heapify(free_at)
    for _ in range(people):
        heapq.heappush(free_at, heapq.heappop(free_at) + draw())
    return free_at[0]


def features(org, slot, people, counters, service):
    return {"people": people, "counters": counters, "service": service,
            "org": list(TYPES).index(org), "slot": list(SLOTS).index(slot),
            "formula": people * service / counters}


def train(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    rows, waits = [], []
    for _ in range(n):
        org, slot = str(rng.choice(list(TYPES))), str(rng.choice(list(SLOTS)))
        people, counters = int(rng.integers(0, 501)), int(rng.integers(1, 51))
        service = int(rng.integers(1, 21))
        rows.append(features(org, slot, people, counters, service))
        waits.append(simulate_wait(rng, people, counters,
                                   service * TYPES[org] * SLOTS[slot]))
    X, y = pd.DataFrame(rows), np.array(waits)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    X_tr, X_cal, y_tr, y_cal = train_test_split(X_tr, y_tr, test_size=0.2,
                                                random_state=seed)

    # Learn the correction on top of the queue formula
    models = {}
    for q in (0.1, 0.5, 0.9):
        m = HistGradientBoostingRegressor(loss="quantile", quantile=q,
                                          max_iter=300, random_state=seed)
        models[q] = m.fit(X_tr, y_tr - X_tr["formula"])

    # Calibrate the range on data not used for fitting (conformal method)
    gap = np.maximum(
        X_cal["formula"] + models[0.1].predict(X_cal) - y_cal,
        y_cal - X_cal["formula"] - models[0.9].predict(X_cal))
    models["margin"] = float(np.quantile(gap, 0.8))

    pred = X_te["formula"] + models[0.5].predict(X_te)
    low = X_te["formula"] + models[0.1].predict(X_te) - models["margin"]
    high = X_te["formula"] + models[0.9].predict(X_te) + models["margin"]
    metrics = {
        "formula_mae": mean_absolute_error(y_te, X_te["formula"]),
        "model_mae": mean_absolute_error(y_te, pred),
        "coverage": float(np.mean((y_te >= low) & (y_te <= high))),
    }
    return models, metrics


def predict(models, org, slot, people, counters, service):
    X = pd.DataFrame([features(org, slot, int(people), int(counters), service)])
    values = [X["formula"][0] + models[q].predict(X)[0] for q in (0.1, 0.5, 0.9)]
    low, mid, high = sorted(float(v) for v in values)
    margin = models["margin"]
    return [max(0.0, low - margin), max(0.0, mid), max(0.0, high + margin)]

"""Cost-sensitive treatment-policy valuation and optimization."""

from __future__ import annotations

from typing import Any

import numpy as np

from uplift.config import COST_VALUE_RATIOS


def aipw_policy_value_with_se(
    y: np.ndarray,
    W: np.ndarray,
    actions: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
    propensity: np.ndarray | float,
    value_per_conversion: float = 1.0,
    treatment_cost: float = 0.0,
) -> dict[str, float]:
    """AIPW (doubly robust) estimate of a deterministic policy's value.

    ``actions`` is the binary treat/don't-treat decision per unit.
    Returns the policy value, its influence-function standard error, and
    a 95% normal confidence interval.
    """
    yv = np.asarray(y, dtype=np.float64).ravel()
    Wv = np.asarray(W).ravel().astype(np.float64)
    av = np.asarray(actions).ravel().astype(np.float64)
    mu0v = np.asarray(mu0, dtype=np.float64).ravel()
    mu1v = np.asarray(mu1, dtype=np.float64).ravel()
    if np.ndim(propensity) == 0:
        ev = np.full(len(yv), float(np.asarray(propensity, dtype=np.float64).item()))
    else:
        ev = np.asarray(propensity, dtype=np.float64).ravel()
    ev = np.clip(ev, 1e-3, 1 - 1e-3)
    n = len(yv)
    if not (n == len(Wv) == len(av) == len(mu0v) == len(mu1v) == len(ev)):
        raise ValueError("All inputs must be aligned.")

    # Doubly robust policy value:
    # V = E[ mu_{a(X)}(X) + 1{W = a(X)} / e_{a(X)}(X) * (Y - mu_W(X)) ]
    mu_a = np.where(av > 0.5, mu1v, mu0v)
    resid = yv - np.where(Wv > 0.5, mu1v, mu0v)
    chosen = av > 0.5
    e_a = np.where(chosen, ev, 1 - ev)
    e_a = np.clip(e_a, 1e-3, 1 - 1e-3)
    obs_chosen = (Wv > 0.5) == chosen
    correction = np.where(obs_chosen, resid / e_a, 0.0)
    psi = float(value_per_conversion) * (mu_a + correction) - float(treatment_cost) * av
    value = float(np.mean(psi))
    se = float(np.std(psi, ddof=1) / np.sqrt(n))
    z = 1.959964
    return {
        "policy_value": value,
        "se": se,
        "ci_low": value - z * se,
        "ci_high": value + z * se,
        "n": float(n),
        "treated_frac": float(np.mean(av)),
    }


def cost_sensitive_policy_frontier(
    y_tr: np.ndarray,
    W_tr: np.ndarray,
    X_tr: np.ndarray,
    y_te: np.ndarray,
    W_te: np.ndarray,
    X_te: np.ndarray,
    tau_by_model: dict[str, np.ndarray],
    mu0_tr: np.ndarray,
    mu1_tr: np.ndarray,
    mu0_te: np.ndarray,
    mu1_te: np.ndarray,
    propensity: np.ndarray | float,
    cost_ratios: tuple[float, ...] = COST_VALUE_RATIOS,
) -> dict[str, object]:
    """Compare treat-none/treat-all/CATE-threshold/DRPolicyTree policies.

    For each cost/value ratio ``c/v`` and each CATE model, builds the
    policy ``1[tau_hat(X) > c/v]`` plus ``treat_none`` and ``treat_all``,
    values them on the test arm via AIPW, and fits an EconML
    ``DRPolicyTree`` per depth on train DR pseudo-outcomes. Returns the
    frontier and human-readable tree rules.
    """
    ytr = np.asarray(y_tr, dtype=np.float64).ravel()
    Wtr = np.asarray(W_tr).ravel().astype(np.int64)
    yte = np.asarray(y_te, dtype=np.float64).ravel()
    Wte = np.asarray(W_te).ravel().astype(np.int64)
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xte = np.asarray(X_te, dtype=np.float64)
    n_tr = len(ytr)
    n_te = len(yte)

    frontier_rows: list[dict[str, object]] = []

    def _value(
        actions_te: np.ndarray,
        mu0: np.ndarray,
        mu1: np.ndarray,
        e: np.ndarray | float,
        cost: float,
    ) -> dict[str, float]:
        return aipw_policy_value_with_se(
            yte, Wte, actions_te, mu0, mu1, e, treatment_cost=cost
        )

    # Baselines: one row per cost ratio so treat_all's net value falls by cr.
    none_te = np.zeros(n_te)
    all_te = np.ones(n_te)
    for cr in cost_ratios:
        for name, act in (("treat_none", none_te), ("treat_all", all_te)):
            frontier_rows.append(
                {"policy": name, "cost_ratio": float(cr), "model": "baseline",
                 **_value(act, mu0_te, mu1_te, propensity, cr)}
            )

    tree_rules: dict[str, object] = {}
    for model_name, tau_hat in tau_by_model.items():
        tau_te = np.asarray(tau_hat, dtype=np.float64).ravel()
        if len(tau_te) != n_te:
            continue
        for cr in cost_ratios:
            threshold = cr  # cost per conversion normalized by value=1
            act = (tau_te > threshold).astype(np.float64)
            row = _value(act, mu0_te, mu1_te, propensity, cr)
            frontier_rows.append(
                {"policy": "cate_threshold", "cost_ratio": float(cr),
                 "model": model_name, "threshold": float(threshold), **row}
            )

    # DRPolicyTree learns a treat/don't-treat policy directly from the
    # observed (Y, T, X); fit once per depth, then value at every cost ratio.
    from econml.policy import DRPolicyTree

    Xtr32 = Xtr.astype(np.float32)
    Xte32 = Xte.astype(np.float32)
    for depth in (2, 3, 4):
        tree = DRPolicyTree(
            max_depth=depth,
            min_samples_leaf=max(20, n_tr // 100),
            random_state=0,
        )
        tree.fit(
            ytr.astype(np.float32),
            Wtr.astype(np.float32),
            X=Xtr32,
            W=Xtr32,
        )
        tree_rules[f"depth_{depth}"] = _tree_rules(tree, Xtr.shape[1])
        act_te = np.asarray(tree.predict(Xte32)).ravel().astype(np.float64)
        if set(np.unique(act_te)) <= {0.0, 1.0}:
            pass
        else:
            act_te = (act_te > 0.5).astype(np.float64)
        for cr in cost_ratios:
            row = _value(act_te, mu0_te, mu1_te, propensity, cr)
            frontier_rows.append(
                {"policy": "dr_policy_tree", "cost_ratio": float(cr),
                 "model": f"depth_{depth}", "depth": depth, **row}
            )

    return {"frontier": frontier_rows, "tree_rules": tree_rules}


def _tree_rules(tree: Any, n_features: int) -> list[str]:
    """Best-effort human-readable export of a DRPolicyTree."""
    try:
        # econml DRPolicyTree stores the fitted policy in policy_model_.tree_.
        pm = getattr(tree, "policy_model_", None)
        tree_obj = getattr(pm, "tree_", None) if pm is not None else None
        if tree_obj is None:
            est = getattr(tree, "tree_", None) or getattr(tree, "estimator_", None)
            tree_obj = getattr(est, "tree_", est) if est is not None else None
        if tree_obj is None or not hasattr(tree_obj, "feature"):
            return ["<tree internals unavailable>"]
        feature = tree_obj.feature
        threshold = tree_obj.threshold
        children_left = tree_obj.children_left
        children_right = tree_obj.children_right
        value = getattr(tree_obj, "value", None)
        if value is None:
            return ["<tree value array unavailable>"]
        lines: list[str] = []

        def walk(node: int, depth: int) -> None:
            if children_left[node] == children_right[node]:
                leaf_val = int(round(float(value[node].ravel()[0])))
                lines.append(f"{'  ' * depth}leaf -> treat={leaf_val}")
                return
            lines.append(
                f"{'  ' * depth}f{feature[node]} <= {threshold[node]:.4f}"
            )
            walk(int(children_left[node]), depth + 1)
            lines.append(f"{'  ' * depth}else")
            walk(int(children_right[node]), depth + 1)

        walk(0, 0)
        return lines
    except Exception:
        return ["<rule export unavailable>"]


def exact_policy_regret(
    tau_true: np.ndarray,
    actions: np.ndarray,
    cost_ratio: float = 0.0,
) -> dict[str, float]:
    """Exact regret of a policy against the oracle on known tau_true."""
    tau = np.asarray(tau_true, dtype=np.float64).ravel()
    act = np.asarray(actions).ravel().astype(np.float64)
    # Net benefit of treating = tau - cost_ratio (value normalized to 1).
    benefit = tau - float(cost_ratio)
    oracle = np.maximum(benefit, 0.0)
    chosen = act * benefit
    regret = float(np.mean(oracle - chosen))
    return {
        "regret": regret,
        "oracle_value": float(np.mean(oracle)),
        "policy_value": float(np.mean(chosen)),
        "treated_frac": float(np.mean(act)),
        "cost_ratio": float(cost_ratio),
    }

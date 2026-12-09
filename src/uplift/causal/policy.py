"""Cost-sensitive treatment-policy valuation and doubly robust tree optimization."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from uplift.config import COST_VALUE_RATIOS
from uplift.models.base import fit_binary_model, positive_probability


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


def crossfit_dr_scores(
    X: np.ndarray,
    W: np.ndarray,
    y: np.ndarray,
    propensity: np.ndarray | float | None = None,
    n_splits: int = 3,
    seed: int = 0,
) -> np.ndarray:
    """Compute cross-fitted AIPW/DR pseudo-outcomes ``Gamma_i`` on training data.

    ``Gamma_i = (mu1(X_i) - mu0(X_i)) + W_i*(Y_i - mu1(X_i))/e_i
                - (1 - W_i)*(Y_i - mu0(X_i))/(1 - e_i)``

    so ``E[Gamma_i | X_i] = tau(X_i)`` and ``E[Gamma_i - c | X_i] = tau(X_i) - c``.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    W_arr = np.asarray(W).ravel().astype(np.int64)
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n = len(y_arr)
    n_folds = max(2, min(n_splits, int(np.min(np.bincount(W_arr)))))
    uniq_y = np.unique(y_arr)
    is_binary = len(uniq_y) <= 2 and bool(np.all(np.isin(uniq_y, [0.0, 1.0])))

    mu0_oof = np.zeros(n, dtype=np.float64)
    mu1_oof = np.zeros(n, dtype=np.float64)
    e_oof = np.zeros(n, dtype=np.float64)

    use_known_e_scalar = propensity is not None and np.ndim(propensity) == 0
    use_known_e_vec = (
        propensity is not None
        and np.ndim(propensity) > 0
        and len(np.asarray(propensity).ravel()) == n
    )
    if use_known_e_scalar:
        e_oof[:] = float(np.asarray(propensity, dtype=np.float64).item())
    elif use_known_e_vec:
        e_oof[:] = np.asarray(propensity, dtype=np.float64).ravel()

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_arr, W_arr)):
        X_tr, X_va = X_arr[tr_idx], X_arr[va_idx]
        W_tr, y_tr = W_arr[tr_idx], y_arr[tr_idx]
        c_mask = W_tr == 0
        t_mask = W_tr == 1

        if is_binary:
            m0 = fit_binary_model(
                HistGradientBoostingClassifier(max_iter=80, random_state=seed + fold_idx),
                X_tr[c_mask],
                y_tr[c_mask].astype(np.int64),
            )
            m1 = fit_binary_model(
                HistGradientBoostingClassifier(max_iter=80, random_state=seed + 100 + fold_idx),
                X_tr[t_mask],
                y_tr[t_mask].astype(np.int64),
            )
            mu0_oof[va_idx] = positive_probability(m0, X_va)
            mu1_oof[va_idx] = positive_probability(m1, X_va)
        else:
            r0 = HistGradientBoostingRegressor(max_iter=80, random_state=seed + fold_idx)
            r1 = HistGradientBoostingRegressor(max_iter=80, random_state=seed + 100 + fold_idx)
            r0.fit(X_tr[c_mask], y_tr[c_mask])
            r1.fit(X_tr[t_mask], y_tr[t_mask])
            mu0_oof[va_idx] = r0.predict(X_va)
            mu1_oof[va_idx] = r1.predict(X_va)

        if not (use_known_e_scalar or use_known_e_vec):
            e_clf = LogisticRegression(max_iter=1000, random_state=seed + fold_idx)
            e_clf.fit(X_tr, W_tr)
            e_oof[va_idx] = e_clf.predict_proba(X_va)[:, 1]

    e_clip = np.clip(e_oof, 0.02, 0.98)
    Wf = W_arr.astype(np.float64)
    gamma = (
        (mu1_oof - mu0_oof)
        + Wf * (y_arr - mu1_oof) / e_clip
        - (1.0 - Wf) * (y_arr - mu0_oof) / (1.0 - e_clip)
    )
    return np.asarray(gamma, dtype=np.float64)


def fit_cost_sensitive_dr_policy_tree(
    X_tr: np.ndarray,
    gamma_tr: np.ndarray,
    cost_ratio: float,
    *,
    max_depth: int = 3,
    min_samples_leaf: int | None = None,
    random_state: int = 0,
) -> Any:
    """Fit an EconML PolicyTree maximizing net DR reward ``sum pi(X_i) * (Gamma_i - c)``."""
    from econml.policy import PolicyTree

    Xtr32 = np.asarray(X_tr, dtype=np.float32)
    net_reward = np.asarray(gamma_tr, dtype=np.float64).ravel() - float(cost_ratio)
    # Two-action reward matrix: action 0 -> reward 0, action 1 -> reward (Gamma_i - c).
    rewards = np.column_stack([np.zeros(len(net_reward), dtype=np.float64), net_reward])
    leaf_min = min_samples_leaf if min_samples_leaf is not None else max(20, len(Xtr32) // 100)
    tree = PolicyTree(
        max_depth=max_depth,
        min_samples_leaf=leaf_min,
        honest=True,
        random_state=random_state,
    )
    tree.fit(Xtr32, rewards)
    return tree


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
    propensity_tr: np.ndarray | float | None = None,
) -> dict[str, object]:
    """Compare treat-none/treat-all/CATE-threshold/cost-sensitive DRPolicyTree policies.

    For each cost/value ratio ``c/v`` and each CATE model, builds the
    policy ``1[tau_hat(X) > c/v]`` plus ``treat_none`` and ``treat_all``,
    and fits a cost-sensitive ``DRPolicyTree`` (EconML ``PolicyTree`` on
    cross-fitted net DR rewards ``Gamma_i - c/v``) PER depth AND PER cost
    ratio on train, evaluating every policy on the independently held-out
    test set via AIPW.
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
                {
                    "policy": name,
                    "cost_ratio": float(cr),
                    "model": "baseline",
                    **_value(act, mu0_te, mu1_te, propensity, cr),
                }
            )

    for model_name, tau_hat in tau_by_model.items():
        tau_te = np.asarray(tau_hat, dtype=np.float64).ravel()
        if len(tau_te) != n_te:
            continue
        for cr in cost_ratios:
            threshold = cr  # cost per conversion normalized by value=1
            act = (tau_te > threshold).astype(np.float64)
            row = _value(act, mu0_te, mu1_te, propensity, cr)
            frontier_rows.append(
                {
                    "policy": "cate_threshold",
                    "cost_ratio": float(cr),
                    "model": model_name,
                    "threshold": float(threshold),
                    **row,
                }
            )

    # Cross-fit DR pseudo-outcomes Gamma_i on the training set ONCE, then fit a
    # dedicated cost-sensitive PolicyTree for EVERY (depth, cost_ratio) using
    # net DR reward Gamma_i - cr, and evaluate strictly on held-out X_te.
    e_tr_src = propensity_tr if propensity_tr is not None else propensity
    gamma_tr = crossfit_dr_scores(Xtr, Wtr, ytr, propensity=e_tr_src, n_splits=3, seed=0)

    Xte32 = Xte.astype(np.float32)
    tree_rules: dict[str, dict[str, list[str]]] = {}
    for depth in (2, 3, 4):
        depth_key = f"depth_{depth}"
        tree_rules[depth_key] = {}
        for cr in cost_ratios:
            tree = fit_cost_sensitive_dr_policy_tree(
                Xtr,
                gamma_tr,
                cost_ratio=float(cr),
                max_depth=depth,
                min_samples_leaf=max(20, n_tr // 100),
                random_state=0,
            )
            tree_rules[depth_key][f"cr_{cr:g}"] = _tree_rules(tree, Xtr.shape[1])
            act_te = np.asarray(tree.predict(Xte32)).ravel().astype(np.float64)
            if not (set(np.unique(act_te)) <= {0.0, 1.0}):
                act_te = (act_te > 0.5).astype(np.float64)
            row = _value(act_te, mu0_te, mu1_te, propensity, cr)
            frontier_rows.append(
                {
                    "policy": "dr_policy_tree",
                    "cost_ratio": float(cr),
                    "model": depth_key,
                    "depth": depth,
                    **row,
                }
            )

    return {"frontier": frontier_rows, "tree_rules": tree_rules}


def _tree_rules(tree: Any, n_features: int) -> list[str]:
    """Human-readable export of a PolicyTree / DRPolicyTree.

    Determines leaf action directly from the sign of the mean net DR reward
    (``treat=1`` if ``mean_net_dr > 0`` else ``treat=0``), never via
    ``int(round(...))``.
    """
    try:
        # PolicyTree exposes tree_ directly; DRPolicyTree nests it in policy_model_.tree_.
        tree_obj = getattr(tree, "tree_", None)
        if tree_obj is None:
            pm = getattr(tree, "policy_model_", None)
            tree_obj = getattr(pm, "tree_", None) if pm is not None else None
        if tree_obj is None:
            est = getattr(tree, "estimator_", None)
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
                vals = np.asarray(value[node], dtype=np.float64).ravel()
                net_dr = float(vals[1] - vals[0]) if len(vals) >= 2 else float(vals[0])
                leaf_action = 1 if net_dr > 0.0 else 0
                lines.append(
                    f"{'  ' * depth}leaf -> treat={leaf_action} (net_dr={net_dr:+.6f})"
                )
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

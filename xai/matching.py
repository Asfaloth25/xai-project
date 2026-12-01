"""Turn predicted attribute probabilities into a ranking of animals.

Each animal row is scored by the log-likelihood of its attribute values under
the predicted (independent) probabilities, as in Direct Attribute Prediction:
    score = sum_a log p(a = v_a) + log p(legs = v_legs)
Animals with several rows (frog) take the best-scoring row.
"""
import numpy as np

EPS = 1e-4


def candidate_matrix(table, animals):
    vecs, legs, owner = [], [], []
    for i, a in enumerate(animals):
        for v, l in table.rows[a]:
            vecs.append(v)
            legs.append(l)
            owner.append(i)
    return np.stack(vecs), np.array(legs), np.array(owner)


def score_animals(attr_prob, legs_prob, table, animals, weights=None, legs_weight=1.0):
    """attr_prob: (N, A), legs_prob: (N, L) -> scores (N, len(animals)).
    weights: optional (A,) per-attribute weights on the log-likelihood terms."""
    V, Lg, owner = candidate_matrix(table, animals)
    p = np.clip(attr_prob, EPS, 1 - EPS)
    w = np.ones(p.shape[1]) if weights is None else np.asarray(weights, dtype=float)
    row_scores = (np.log(p) * w) @ V.T + (np.log(1 - p) * w) @ (1 - V).T   # (N, R)
    row_scores += legs_weight * np.log(np.clip(legs_prob, EPS, 1))[:, Lg]
    scores = np.full((len(p), len(animals)), -np.inf)
    for r, i in enumerate(owner):
        scores[:, i] = np.maximum(scores[:, i], row_scores[:, r])
    return scores


def topk_accuracy(scores, true_idx, ks):
    order = np.argsort(-scores, axis=1)
    return {k: float(np.mean([t in o[:k] for t, o in zip(true_idx, order)])) for k in ks}

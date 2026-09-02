"""Readable float64 attention: dense, blockwise, and recomputation backward.

Run from LLMExp/flashattention: python examples/attention_numpy.py
Only NumPy is required. This code demonstrates mathematics, NOT GPU speed.
Boolean allowed_mask uses True = visible. Fully masked rows return O=0,
LSE=-inf, and zero gradient contributions by an explicit tutorial convention.
"""

from __future__ import annotations

import operator
import numpy as np


def _validate(q, k, v, causal=False, allowed_mask=None):
    q, k, v = (np.asarray(x, dtype=np.float64) for x in (q, k, v))
    if any(x.ndim != 2 for x in (q, k, v)):
        raise ValueError("q, k, v must be rank-2 arrays")
    if any(0 in x.shape for x in (q, k, v)):
        raise ValueError("Empty token/feature dimensions are not supported")
    if q.shape[1] != k.shape[1] or k.shape[0] != v.shape[0]:
        raise ValueError("Expected q=(Nq,d), k=(Nk,d), v=(Nk,dv)")
    if not all(np.isfinite(x).all() for x in (q, k, v)):
        raise ValueError("q, k, v must contain finite values")
    if causal and q.shape[0] != k.shape[0]:
        raise ValueError("causal=True supports aligned, square attention only")
    if allowed_mask is not None:
        allowed_mask = np.asarray(allowed_mask)
        if allowed_mask.dtype != np.bool_:
            raise ValueError("allowed_mask must be boolean: True = visible")
        if allowed_mask.shape != (q.shape[0], k.shape[0]):
            raise ValueError("allowed_mask must have shape (Nq, Nk)")
    return q, k, v, allowed_mask


def _block_size(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Block size must be a positive integer, not bool")
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError("Block size must be a positive integer") from exc
    if value <= 0:
        raise ValueError("Block size must be a positive integer")
    return value


def _scores(qi, kj, scale, i, j, causal, allowed_mask):
    s = (qi @ kj.T) * scale
    if causal:
        rows = np.arange(i, i + len(qi))[:, None]
        cols = np.arange(j, j + len(kj))[None, :]
        s = np.where(cols <= rows, s, -np.inf)
    if allowed_mask is not None:
        visible = allowed_mask[i:i + len(qi), j:j + len(kj)]
        s = np.where(visible, s, -np.inf)
    return s


def _exp_relative(scores, reference):
    """exp(scores-reference), with all-masked rows defined as zeros.

    Avoid ever evaluating -inf - (-inf); np.where after that subtraction
    would be too late to prevent invalid arithmetic.
    """
    shifted = np.full_like(scores, -np.inf)
    np.subtract(scores, reference[:, None], out=shifted,
                where=np.isfinite(reference)[:, None])
    return np.exp(shifted)


def _normalize(acc, denominator):
    result = np.zeros_like(acc)
    np.divide(acc, denominator[:, None], out=result,
              where=denominator[:, None] > 0)
    return result


def _lse(m, denominator):
    result = np.full_like(m, -np.inf)
    valid = denominator > 0
    result[valid] = m[valid] + np.log(denominator[valid])
    return result


def dense_forward(q, k, v, *, causal=False, allowed_mask=None):
    """Return (O, LSE, P); explicitly allocates full score/probability arrays."""
    q, k, v, mask = _validate(q, k, v, causal, allowed_mask)
    s = _scores(q, k, 1 / np.sqrt(q.shape[1]), 0, 0, causal, mask)
    m = np.max(s, axis=1)
    w = _exp_relative(s, m)
    denominator = w.sum(axis=1)
    p = _normalize(w, denominator)
    return p @ v, _lse(m, denominator), p


def blockwise_forward(q, k, v, *, query_block_size=2, key_block_size=2,
                      causal=False, allowed_mask=None, trace=False):
    """Return (O, LSE, trace_records) without constructing full S or P.

    Q-block outer loop, K/V-block inner loop. `acc` is UNNORMALIZED.
    Passing a full allowed_mask itself costs O(Nq*Nk) memory; causal masks
    are instead generated per tile. Trace copies are for tiny examples only.
    """
    q, k, v, mask = _validate(q, k, v, causal, allowed_mask)
    br, bc = _block_size(query_block_size), _block_size(key_block_size)
    scale = 1 / np.sqrt(q.shape[1])
    out = np.zeros((len(q), v.shape[1]), dtype=np.float64)
    lse = np.full(len(q), -np.inf)
    records = []
    for i in range(0, len(q), br):
        qi = q[i:i + br]
        m = np.full(len(qi), -np.inf)
        denominator = np.zeros(len(qi))
        acc = np.zeros((len(qi), v.shape[1]))
        for j in range(0, len(k), bc):
            kj, vj = k[j:j + bc], v[j:j + bc]
            scores = _scores(qi, kj, scale, i, j, causal, mask)
            m_new = np.maximum(m, scores.max(axis=1))
            alpha = np.zeros_like(m)
            seen = np.isfinite(m)
            alpha[seen] = np.exp(m[seen] - m_new[seen])
            weights = _exp_relative(scores, m_new)
            denominator = alpha * denominator + weights.sum(axis=1)
            acc = alpha[:, None] * acc + weights @ vj
            m = m_new
            if trace:
                records.append({
                    "query_range": (i, i + len(qi)),
                    "key_range": (j, j + len(kj)),
                    "m": m.copy(), "alpha": alpha.copy(),
                    "l": denominator.copy(), "acc": acc.copy(),
                    "normalized": _normalize(acc, denominator),
                })
        out[i:i + len(qi)] = _normalize(acc, denominator)
        lse[i:i + len(qi)] = _lse(m, denominator)
    return out, lse, records


def dense_backward(q, k, v, d_out, *, causal=False, allowed_mask=None):
    """Dense mathematical reference for dQ, dK, dV (no dropout)."""
    q, k, v, mask = _validate(q, k, v, causal, allowed_mask)
    out, _, p = dense_forward(q, k, v, causal=causal, allowed_mask=mask)
    d_out = np.asarray(d_out, dtype=np.float64)
    if d_out.shape != out.shape or not np.isfinite(d_out).all():
        raise ValueError("d_out must be finite and have the output shape")
    d_p = d_out @ v.T
    d_s = p * (d_p - np.sum(p * d_p, axis=1, keepdims=True))
    scale = 1 / np.sqrt(q.shape[1])
    return (d_s @ k) * scale, (d_s.T @ q) * scale, p.T @ d_out


def blockwise_backward(q, k, v, out, lse, d_out, *, query_block_size=2,
                       key_block_size=2, causal=False, allowed_mask=None):
    """Reconstruct P per tile using saved O/LSE, then accumulate gradients.

    Caller must pass O/LSE from the matching forward inputs and mask.
    This function does not need the forward trace or full probability array.
    """
    q, k, v, mask = _validate(q, k, v, causal, allowed_mask)
    br, bc = _block_size(query_block_size), _block_size(key_block_size)
    out, lse, d_out = (np.asarray(x, dtype=np.float64)
                       for x in (out, lse, d_out))
    shape = (len(q), v.shape[1])
    if out.shape != shape or d_out.shape != shape or lse.shape != (len(q),):
        raise ValueError("Incorrect O, LSE, or d_out shape")
    if not np.isfinite(out).all() or not np.isfinite(d_out).all():
        raise ValueError("O and d_out must be finite")
    if np.isnan(lse).any() or np.isposinf(lse).any():
        raise ValueError("LSE must be finite or -inf for fully masked rows")
    d_q, d_k, d_v = np.zeros_like(q), np.zeros_like(k), np.zeros_like(v)
    scale = 1 / np.sqrt(q.shape[1])
    delta = np.sum(d_out * out, axis=1)  # D_i = dO_i dot O_i
    for i in range(0, len(q), br):
        qi, doi = q[i:i + br], d_out[i:i + br]
        for j in range(0, len(k), bc):
            kj, vj = k[j:j + bc], v[j:j + bc]
            scores = _scores(qi, kj, scale, i, j, causal, mask)
            p = _exp_relative(scores, lse[i:i + len(qi)])
            d_p = doi @ vj.T
            d_s = p * (d_p - delta[i:i + len(qi), None])
            d_q[i:i + len(qi)] += (d_s @ kj) * scale
            d_k[j:j + len(kj)] += (d_s.T @ qi) * scale
            d_v[j:j + len(vj)] += p.T @ doi
    return d_q, d_k, d_v


def worked_inputs():
    q = np.array([[np.sqrt(2), 0.]])
    k = np.array([[np.log(2), 0.], [0., 0.],
                  [np.log(4), 0.], [0., 0.]])
    v = np.array([[1., 0.], [0., 2.], [3., 1.], [2., 4.]])
    return q, k, v


def main():
    np.set_printoptions(precision=8, suppress=True)
    q, k, v = worked_inputs()
    standard, _, _ = dense_forward(q, k, v)
    out, lse, states = blockwise_forward(q, k, v, trace=True)
    for state in states:
        print(f"\nKeys {state['key_range']} (zero-based, end-exclusive)")
        for name in ("m", "alpha", "l", "acc", "normalized"):
            print(f"  {name:10s} = {state[name]}")
    print("\nStandard output:      ", standard)
    print("Blockwise output:     ", out)
    np.testing.assert_allclose(out, standard, rtol=1e-12, atol=1e-12)
    block_a = dense_forward(q, k[:2], v[:2])[0][0]
    block_b = dense_forward(q, k[2:], v[2:])[0][0]
    print("Wrong block average:  ", (block_a + block_b) / 2)
    mask = np.array([[True, True, True, False]])
    masked, _, _ = blockwise_forward(q, k, v, allowed_mask=mask)
    print("Masked output:       ", masked)
    np.testing.assert_allclose(masked, [[2., 6/7]])
    d_out = np.array([[1., 0.]])
    gradients = blockwise_backward(q, k, v, out, lse, d_out)
    reference = dense_backward(q, k, v, d_out)
    print("\nLSE:", lse)
    for name, actual, expected in zip(("dQ", "dK", "dV"), gradients, reference):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        print(f"{name}:\n{actual}")
    print("\nForward and backward checks passed. This is NOT a speed benchmark.")


if __name__ == "__main__":
    main()

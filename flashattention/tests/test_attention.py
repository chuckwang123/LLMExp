"""Independent finite differences supplement dense/blockwise cross-checks."""

import unittest
import numpy as np
from examples.attention_numpy import (
    dense_forward, blockwise_forward, dense_backward,
    blockwise_backward, worked_inputs,
)


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2026)

    def assert_close(self, a, b, **kwargs):
        np.testing.assert_allclose(a, b, rtol=kwargs.get("rtol", 2e-12),
                                   atol=kwargs.get("atol", 2e-12))

    def test_worked_example_and_states(self):
        q, k, v = worked_inputs()
        out, lse, trace = blockwise_forward(q, k, v, trace=True)
        self.assert_close(out, [[2, 1.25]])
        self.assert_close(lse, [np.log(8)])
        self.assert_close(trace[0]["l"], [1.5])
        self.assert_close(trace[0]["acc"], [[1, 1]])
        self.assert_close(trace[1]["alpha"], [.5])
        self.assert_close(trace[1]["l"], [2])
        self.assert_close(trace[1]["acc"], [[4, 2.5]])

    def test_block_sizes_rectangular_and_different_value_dim(self):
        q = self.rng.normal(size=(7, 3))
        k = self.rng.normal(size=(11, 3))
        v = self.rng.normal(size=(11, 5))
        expected, expected_lse, _ = dense_forward(q, k, v)
        for br in (1, 2, 4, 20):
            for bc in (1, 2, 3, 8, 20):
                with self.subTest(br=br, bc=bc):
                    out, lse, trace = blockwise_forward(
                        q, k, v, query_block_size=br, key_block_size=bc)
                    self.assert_close(out, expected)
                    self.assert_close(lse, expected_lse)
                    self.assertEqual(trace, [])

    def test_key_value_permutation_preserves_output(self):
        q, k, v = worked_inputs()
        perm = [3, 2, 1, 0]
        expected = dense_forward(q, k, v)[0]
        actual = blockwise_forward(q, k[perm], v[perm], key_block_size=3)[0]
        self.assert_close(actual, expected)

    def test_causal_tiles_and_first_token(self):
        q, k, v = (self.rng.normal(size=(7, 4)) for _ in range(3))
        expected = dense_forward(q, k, v, causal=True)[0]
        for br, bc in ((1, 1), (3, 2), (2, 4), (9, 9)):
            actual = blockwise_forward(q, k, v, causal=True,
                        query_block_size=br, key_block_size=bc)[0]
            self.assert_close(actual, expected)
            self.assert_close(actual[0], v[0])

    def test_masked_worked_example(self):
        q, k, v = worked_inputs()
        mask = np.array([[True, True, True, False]])
        out, lse, _ = blockwise_forward(q, k, v, allowed_mask=mask)
        self.assert_close(out, [[2, 6/7]])
        self.assert_close(lse, [np.log(7)])

    def test_all_masked_and_initially_masked_rows(self):
        q, k, v = (self.rng.normal(size=(4, 3)) for _ in range(3))
        mask = np.array([[False, False, False, False],
                         [False, False, True, True],
                         [True, False, False, True],
                         [False, False, False, True]])
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            expected, expected_lse, _ = dense_forward(q, k, v, allowed_mask=mask)
            out, lse, _ = blockwise_forward(q, k, v, allowed_mask=mask)
            self.assert_close(out, expected)
            self.assert_close(lse, expected_lse)
            self.assert_close(out[0], np.zeros(3))
            self.assertTrue(np.isneginf(lse[0]))
            d_out = self.rng.normal(size=out.shape)
            actual = blockwise_backward(q, k, v, out, lse, d_out, allowed_mask=mask)
            reference = dense_backward(q, k, v, d_out, allowed_mask=mask)
            for a, b in zip(actual, reference):
                self.assert_close(a, b)
            self.assert_close(actual[0][0], np.zeros(3))

    def test_all_rows_masked_return_zero_gradients(self):
        q, k, v = worked_inputs()
        mask = np.zeros((1, 4), dtype=bool)
        with np.errstate(invalid="raise", divide="raise"):
            out, lse, _ = blockwise_forward(q, k, v, allowed_mask=mask)
            grads = blockwise_backward(q, k, v, out, lse, np.ones_like(out),
                                       allowed_mask=mask)
        self.assert_close(out, np.zeros_like(out))
        for grad in grads:
            self.assert_close(grad, np.zeros_like(grad))

    def test_large_scores_and_common_shift(self):
        q = np.array([[1.]])
        k = np.array([[1000.], [1001.], [999.], [-1000.]])
        v = self.rng.normal(size=(4, 2))
        with np.errstate(over="raise", invalid="raise"):
            expected = dense_forward(q, k, v)[0]
            actual = blockwise_forward(q, k, v, key_block_size=1)[0]
            shifted = blockwise_forward(q, k - 1000, v)[0]
        self.assert_close(actual, expected)
        self.assert_close(shifted, expected)

    def test_lower_new_max_has_alpha_one(self):
        q = np.ones((1, 1))
        k = np.array([[3.], [2.], [1.], [0.]])
        v = np.ones((4, 2))
        _, _, trace = blockwise_forward(q, k, v, trace=True)
        self.assert_close(trace[1]["alpha"], [1.])

    def test_wrong_block_average_is_not_attention(self):
        q, k, v = worked_inputs()
        a = dense_forward(q, k[:2], v[:2])[0]
        b = dense_forward(q, k[2:], v[2:])[0]
        self.assert_close((a + b) / 2, [[26/15, 17/15]])
        self.assertFalse(np.allclose((a + b) / 2, [[2, 1.25]]))
        self.assert_close(3/8*a + 5/8*b, [[2, 1.25]])

    def test_analytic_worked_gradients(self):
        q, k, v = worked_inputs()
        out, lse, _ = blockwise_forward(q, k, v)
        dq, dk, dv = blockwise_backward(q, k, v, out, lse, [[1, 0]])
        self.assert_close(dq, [[3*np.log(2)/(4*np.sqrt(2)), 0]])
        self.assert_close(dk, [[-.25, 0], [-.25, 0], [.5, 0], [0, 0]])
        self.assert_close(dv, [[.25, 0], [.125, 0], [.5, 0], [.125, 0]])

    def test_random_gradients_match_dense(self):
        q, k, v = (self.rng.normal(size=(7, 3)) for _ in range(3))
        d_out = self.rng.normal(size=(7, 3))
        for causal in (False, True):
            expected = dense_backward(q, k, v, d_out, causal=causal)
            out, lse, _ = blockwise_forward(q, k, v, causal=causal)
            for br, bc in ((1, 1), (3, 2), (2, 4), (20, 20)):
                actual = blockwise_backward(q, k, v, out, lse, d_out,
                          query_block_size=br, key_block_size=bc, causal=causal)
                for a, b in zip(actual, expected):
                    self.assert_close(a, b)

    def test_gradients_against_independent_finite_differences(self):
        q = self.rng.normal(scale=.3, size=(3, 2))
        k = self.rng.normal(scale=.3, size=(4, 2))
        v = self.rng.normal(scale=.3, size=(4, 3))
        d_out = self.rng.normal(size=(3, 3))
        mask = np.array([[True, False, True, False],
                         [False, False, False, False],
                         [True, True, False, True]])
        for visible in (None, mask):
            out, lse, _ = blockwise_forward(q, k, v, allowed_mask=visible)
            analytic = blockwise_backward(q, k, v, out, lse, d_out,
                                         allowed_mask=visible)
            # Perturb loss from the dense forward; no gradient formulas here.
            def loss():
                return float(np.sum(dense_forward(q, k, v,
                                allowed_mask=visible)[0] * d_out))
            eps = 1e-6
            for array, grad in zip((q, k, v), analytic):
                numeric = np.zeros_like(array)
                for index in np.ndindex(array.shape):
                    old = array[index]
                    array[index] = old + eps
                    plus = loss()
                    array[index] = old - eps
                    minus = loss()
                    array[index] = old
                    numeric[index] = (plus - minus) / (2*eps)
                self.assert_close(grad, numeric, rtol=3e-6, atol=3e-8)

    def test_input_contracts(self):
        q, k, v = worked_inputs()
        for size in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                blockwise_forward(q, k, v, key_block_size=size)
        with self.assertRaises(ValueError):
            blockwise_forward(q, k, v, causal=True)
        with self.assertRaises(ValueError):
            dense_forward(q, k, v, allowed_mask=np.ones((1, 4)))
        with self.assertRaises(ValueError):
            dense_forward(q, k, v, allowed_mask=np.ones((4, 1), dtype=bool))
        with self.assertRaises(ValueError):
            dense_forward(q[:, :1], k, v)
        with self.assertRaises(ValueError):
            dense_forward(q * np.nan, k, v)


if __name__ == "__main__":
    unittest.main()

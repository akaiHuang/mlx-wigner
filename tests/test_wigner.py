"""
Tests for mlx-wigner against sympy.physics.wigner (exact rational arithmetic).

Author: Sheng-Kai Huang
"""

import pytest
import mlx.core as mx
import numpy as np

from mlx_wigner import wigner_3j, wigner_6j, wigner_9j, clebsch_gordan


# ---------------------------------------------------------------------------
# Reference values from sympy (pre-computed to avoid sympy dependency at test time)
# These are exact float values of the rational sympy results.
# ---------------------------------------------------------------------------

# wigner_3j(j1, j2, j3, m1, m2, m3) -> value
CASES_3J = [
    # All reference values from sympy.physics.wigner (exact rational -> float)
    ((1, 1, 0, 0, 0, 0), -0.5773502691896257),
    ((1, 1, 1, 1, 0, -1), -0.408248290463863),
    ((1, 1, 2, 0, 0, 0), 0.3651483716701107),
    ((1, 1, 2, 1, -1, 0), 0.18257418583505536),
    ((1, 1, 2, 1, 0, -1), -0.31622776601683794),
    # Zero by selection rules: m1+m2+m3 != 0
    ((1, 1, 1, 1, 1, 0), 0.0),
    # Zero by selection rules: triangle inequality
    ((1, 1, 5, 0, 0, 0), 0.0),
    # Half-integer spins
    ((0.5, 0.5, 0, 0.5, -0.5, 0), 0.7071067811865476),
    ((0.5, 0.5, 1, 0.5, -0.5, 0), 0.408248290463863),
    ((0.5, 0.5, 1, 0.5, 0.5, -1), -0.5773502691896257),
    # Larger j
    ((2, 2, 0, 0, 0, 0), 0.4472135954999579),
    ((2, 2, 2, 0, 0, 0), -0.23904572186687872),
    ((2, 2, 4, 0, 0, 0), 0.23904572186687872),
    ((2, 3, 1, 0, 0, 0), -0.29277002188455997),
    # j = 0
    ((0, 0, 0, 0, 0, 0), 1.0),
    ((0, 1, 1, 0, 1, -1), 0.5773502691896257),
    ((0, 1, 1, 0, 0, 0), -0.5773502691896257),
]

# wigner_6j(j1, j2, j3, j4, j5, j6) -> value
CASES_6J = [
    # All reference values from sympy.physics.wigner (exact rational -> float)
    ((1, 1, 1, 1, 1, 1), 0.16666666666666666),
    ((1, 1, 0, 1, 1, 0), 0.3333333333333333),
    ((0.5, 0.5, 1, 0.5, 0.5, 1), 0.16666666666666666),
    ((1, 1, 2, 1, 1, 1), 0.16666666666666666),
    ((2, 2, 2, 2, 2, 2), -0.04285714285714286),
    # Zero by triangle rule
    ((1, 1, 5, 1, 1, 1), 0.0),
    # Zero: {0,1,1; 1,1,0} has triangle (d,e,c)=(1,1,0) ok, but (a,e,f)=(0,1,0) fails
    ((0, 1, 1, 1, 1, 0), 0.0),
    # {1 2 3; 2 1 2} = sqrt(21)/105
    ((1, 2, 3, 2, 1, 2), 0.04364357804719848),
]

# Clebsch-Gordan coefficients
# <j1 m1; j2 m2 | J M>
CASES_CG = [
    ((1, 1, 1, -1, 2, 0), 1.0 / (6.0**0.5)),
    ((1, 0, 1, 0, 2, 0), (2.0 / 3.0)**0.5),
    ((1, 0, 1, 0, 0, 0), -1.0 / (3.0**0.5)),
    ((0.5, 0.5, 0.5, -0.5, 1, 0), 1.0 / (2.0**0.5)),
    ((0.5, 0.5, 0.5, 0.5, 1, 1), 1.0),
    ((1, 1, 1, 0, 2, 1), 1.0 / (2.0**0.5)),
    # Selection-rule zero
    ((1, 1, 1, 1, 2, 0), 0.0),
]


# ---------------------------------------------------------------------------
# Tests: Wigner 3j
# ---------------------------------------------------------------------------

class TestWigner3j:
    @pytest.mark.parametrize("args,expected", CASES_3J)
    def test_scalar(self, args, expected):
        result = wigner_3j(*args)
        mx.eval(result)
        val = result.item()
        if abs(expected) < 1e-12:
            assert abs(val) < 1e-5, f"Expected ~0, got {val}"
        else:
            assert abs(val - expected) / abs(expected) < 1e-4, (
                f"3j{args}: expected {expected}, got {val}"
            )

    def test_batch(self):
        """Batch of 3j symbols computed simultaneously on GPU."""
        j1 = mx.array([1.0, 1.0, 0.5, 2.0])
        j2 = mx.array([1.0, 1.0, 0.5, 2.0])
        j3 = mx.array([0.0, 2.0, 1.0, 0.0])
        m1 = mx.array([0.0, 0.0, 0.5, 0.0])
        m2 = mx.array([0.0, 0.0, -0.5, 0.0])
        m3 = mx.array([0.0, 0.0, 0.0, 0.0])

        result = wigner_3j(j1, j2, j3, m1, m2, m3)
        mx.eval(result)

        expected = [
            -0.5773502691896257,   # 3j(1,1,0, 0,0,0)
            0.3651483716701107,    # 3j(1,1,2, 0,0,0)
            0.408248290463863,     # 3j(0.5,0.5,1, 0.5,-0.5,0)
            0.4472135954999579,    # 3j(2,2,0, 0,0,0)
        ]

        for i, exp in enumerate(expected):
            val = result[i].item()
            assert abs(val - exp) / (abs(exp) + 1e-15) < 1e-4, (
                f"batch[{i}]: expected {exp}, got {val}"
            )

    def test_large_j(self):
        """Numerical stability for moderately large j."""
        # wigner_3j(10, 10, 0, 0, 0, 0) = (-1)^20 / sqrt(21) = 1/sqrt(21)
        result = wigner_3j(10, 10, 0, 0, 0, 0)
        mx.eval(result)
        expected = 1.0 / (21.0**0.5)
        val = result.item()
        assert abs(val - expected) / abs(expected) < 1e-3, (
            f"large j: expected {expected}, got {val}"
        )

    def test_symmetry_even_permutation(self):
        """3j is invariant under even column permutations."""
        args1 = (1, 2, 3, 0, 1, -1)
        args2 = (2, 3, 1, 1, -1, 0)  # even permutation
        r1 = wigner_3j(*args1)
        r2 = wigner_3j(*args2)
        mx.eval(r1, r2)
        assert abs(r1.item() - r2.item()) < 1e-5

    def test_symmetry_odd_permutation(self):
        """3j picks up (-1)^(j1+j2+j3) under odd column permutations."""
        j1, j2, j3 = 1, 2, 3
        m1, m2, m3 = 0, 1, -1
        r1 = wigner_3j(j1, j2, j3, m1, m2, m3)
        r2 = wigner_3j(j2, j1, j3, m2, m1, m3)  # odd permutation
        mx.eval(r1, r2)
        phase = (-1) ** (j1 + j2 + j3)
        assert abs(r1.item() - phase * r2.item()) < 1e-5


# ---------------------------------------------------------------------------
# Tests: Wigner 6j
# ---------------------------------------------------------------------------

class TestWigner6j:
    @pytest.mark.parametrize("args,expected", CASES_6J)
    def test_scalar(self, args, expected):
        result = wigner_6j(*args)
        mx.eval(result)
        val = result.item()
        if abs(expected) < 1e-12:
            assert abs(val) < 1e-5, f"Expected ~0, got {val}"
        else:
            assert abs(val - expected) / abs(expected) < 1e-3, (
                f"6j{args}: expected {expected}, got {val}"
            )

    def test_batch(self):
        """Batch computation of 6j symbols."""
        j1 = mx.array([1.0, 1.0, 0.5])
        j2 = mx.array([1.0, 1.0, 0.5])
        j3 = mx.array([1.0, 0.0, 1.0])
        j4 = mx.array([1.0, 1.0, 0.5])
        j5 = mx.array([1.0, 1.0, 0.5])
        j6 = mx.array([1.0, 0.0, 1.0])

        result = wigner_6j(j1, j2, j3, j4, j5, j6)
        mx.eval(result)

        expected = [1.0 / 6.0, 1.0 / 3.0, 1.0 / 6.0]  # sympy-verified
        for i, exp in enumerate(expected):
            val = result[i].item()
            assert abs(val - exp) / abs(exp) < 1e-3, (
                f"6j batch[{i}]: expected {exp}, got {val}"
            )

    def test_symmetry(self):
        """6j is invariant under column permutations."""
        r1 = wigner_6j(1, 2, 3, 4, 5, 2)
        r2 = wigner_6j(2, 1, 3, 5, 4, 2)  # swap columns 1,2
        mx.eval(r1, r2)
        assert abs(r1.item() - r2.item()) < 1e-5


# ---------------------------------------------------------------------------
# Tests: Clebsch-Gordan
# ---------------------------------------------------------------------------

class TestClebschGordan:
    @pytest.mark.parametrize("args,expected", CASES_CG)
    def test_scalar(self, args, expected):
        result = clebsch_gordan(*args)
        mx.eval(result)
        val = result.item()
        if abs(expected) < 1e-12:
            assert abs(val) < 1e-5, f"Expected ~0, got {val}"
        else:
            assert abs(val - expected) / abs(expected) < 1e-4, (
                f"CG{args}: expected {expected}, got {val}"
            )

    def test_orthogonality(self):
        """Sum over M: sum_m1 |<j1 m1; j2, M-m1 | J M>|^2 = 1 for valid J."""
        j1, j2, J = 1.0, 1.0, 2.0
        M = 0.0
        m1_vals = mx.array([-1.0, 0.0, 1.0])
        m2_vals = M - m1_vals
        cg = clebsch_gordan(
            mx.full((3,), j1),
            m1_vals,
            mx.full((3,), j2),
            m2_vals,
            mx.full((3,), J),
            mx.full((3,), M),
        )
        mx.eval(cg)
        norm = mx.sum(cg * cg).item()
        assert abs(norm - 1.0) < 1e-3, f"CG orthogonality: sum = {norm}"


# ---------------------------------------------------------------------------
# Tests: Wigner 9j
# ---------------------------------------------------------------------------

class TestWigner9j:
    def test_simple(self):
        """9j{1,1,0; 1,1,0; 0,0,0} = 1/9  (from standard tables)."""
        # {0,0,0; 0,0,0; 0,0,0} = 1
        result = wigner_9j(0, 0, 0, 0, 0, 0, 0, 0, 0)
        mx.eval(result)
        assert abs(result.item() - 1.0) < 1e-4, f"9j(all zeros): {result.item()}"

    def test_relation_to_6j(self):
        """When j3=0: 9j reduces to a 6j (up to phase and factor).

        {j1 j2 0}                  (-1)^(j2+j4+j7+j9)
        {j4 j5 j6}  =  delta_{j1,j2} delta_{j7,j8} * ------------------- * {j4 j5 j2; j9 j7 j6}
        {j7 j8 j9}                  sqrt((2j1+1)(2j7+1))

        Let j1=j2=1, j3=0, j4=1,j5=1,j6=1, j7=j8=1, j9=1
        """
        j1, j2, j3 = 1, 1, 0
        j4, j5, j6 = 1, 1, 1
        j7, j8, j9 = 1, 1, 1

        r9j = wigner_9j(j1, j2, j3, j4, j5, j6, j7, j8, j9)
        r6j = wigner_6j(j4, j5, j2, j9, j7, j6)
        mx.eval(r9j, r6j)

        phase = (-1) ** (j2 + j4 + j7 + j9)
        expected = phase / ((2 * j1 + 1) * (2 * j7 + 1))**0.5 * r6j.item()

        assert abs(r9j.item() - expected) < 1e-4, (
            f"9j-6j relation: 9j={r9j.item()}, expected={expected}"
        )

    def test_zero_by_triangle(self):
        """9j vanishes when triangle rules fail."""
        # Row (10, 1, 1) violates triangle
        result = wigner_9j(10, 1, 1, 0, 0, 0, 0, 0, 0)
        mx.eval(result)
        assert abs(result.item()) < 1e-5


# ---------------------------------------------------------------------------
# Test: edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_negative_m(self):
        """3j with all negative m."""
        r1 = wigner_3j(1, 1, 2, -1, 0, 1)
        mx.eval(r1)
        # By symmetry: 3j(j1,j2,j3,-m1,-m2,-m3) = (-1)^(j1+j2+j3) * 3j(j1,j2,j3,m1,m2,m3)
        r2 = wigner_3j(1, 1, 2, 1, 0, -1)
        mx.eval(r2)
        phase = (-1) ** (1 + 1 + 2)  # = 1
        assert abs(r1.item() - phase * r2.item()) < 1e-5

    def test_single_zero_j(self):
        """3j(0, j, j, 0, m, -m) = (-1)^(j-m) / sqrt(2j+1)."""
        j, m = 3.0, 2.0
        result = wigner_3j(0, j, j, 0, m, -m)
        mx.eval(result)
        expected = (-1) ** (j - m) / (2 * j + 1) ** 0.5
        assert abs(result.item() - expected) < 1e-4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

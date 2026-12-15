import math

import pytest
import numpy as np
from scipy.spatial import distance
from pref_voting.utility_functions import mixed_rm_utility, rm_utility, linear_utility, quadratic_utility, city_block_utility, shepsle_utility, matthews_utility


def test_mixed_rm_utility():
    v_pos = np.array([1.0, 0.0], dtype=np.float32)
    c_pos = np.array([0.0, 1.0], dtype=np.float32)
    result = mixed_rm_utility(v_pos, c_pos, beta=0.75)
    assert isinstance(result, np.floating) or isinstance(result, float)

def test_rm_utility():
    v_pos = np.array([1, 0], dtype=np.float32)
    c_pos = np.array([0, 1], dtype=np.float32)
    result = rm_utility(v_pos, c_pos)
    assert isinstance(result, np.floating) or isinstance(result, float)

def test_linear_utility():
    v_pos = np.array([1, 0], dtype=np.float32)
    c_pos = np.array([0, 1], dtype=np.float32)
    result = linear_utility(v_pos, c_pos)
    assert isinstance(result, np.floating) or isinstance(result, float)

def test_quadratic_utility():
    v_pos = np.array([1, 0], dtype=np.float32)
    c_pos = np.array([0, 1], dtype=np.float32)
    result = quadratic_utility(v_pos, c_pos)
    assert isinstance(result, np.floating) or isinstance(result, float)

def test_city_block_utility():
    v_pos = np.array([1.0, 2.0], dtype=np.float32)
    c_pos = np.array([4.0, 1.0], dtype=np.float32)
    result = city_block_utility(v_pos, c_pos)
    print(result)
    assert isinstance(result, np.floating) or isinstance(result, float)

def test_shepsle_utility():
    v_pos = np.array([0, 0], dtype=np.float32)
    c_pos = np.array([1, 1], dtype=np.float32)
    result = shepsle_utility(v_pos, c_pos)
    assert isinstance(result, np.floating) or isinstance(result, float)

def test_matthews_utility():
    v_pos = np.array([2, 2], dtype=np.float32)
    c_pos = np.array([1, 1], dtype=np.float32)
    result = matthews_utility(v_pos, c_pos)
    assert isinstance(result, np.floating) or isinstance(result, float)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_spatial_utilities_at_known_positions(dtype):
    voter = np.array([3, 4], dtype=dtype)
    candidate = np.array([0, 4], dtype=dtype)

    # Dot product 16, distance 3, vector lengths 5 and 4.
    assert mixed_rm_utility(voter, candidate) == 11.5
    assert mixed_rm_utility(voter, candidate, beta=0) == 32
    assert mixed_rm_utility(voter, candidate, beta=1) == -9
    assert shepsle_utility(voter, candidate) == math.exp(-4.5)
    assert shepsle_utility(voter, candidate, kappa=2) == math.exp(-18)
    assert matthews_utility(voter, candidate) == float(dtype(0.8))


def test_mixed_rm_rounds_the_final_subtraction_once():
    voter = np.array([1., 1.])
    candidate = np.array([4., 1.])
    # The directional score is 7 and the squared distance is 9.
    assert mixed_rm_utility(voter, candidate, beta=0.3) == 4.3


def test_matthews_preserves_tie():
    voter = np.array([1., 1., 1.])
    a = np.array([0.1, 0.1, 0.3])
    b = np.array([0.1, 0.3, 0.1])
    assert matthews_utility(voter, a) == matthews_utility(voter, b)


def test_matthews_reversed_positions():
    voter = np.array([1., 3., 0., 0.])[::-1]
    candidate = np.array([0., 1., 1., 2.])[::-1]
    assert matthews_utility(voter, candidate) == matthews_utility(
        voter.copy(), candidate.copy()
    )


def test_matthews_zero_length():
    with pytest.raises(ZeroDivisionError):
        matthews_utility(np.zeros(2), np.ones(2))


@pytest.mark.parametrize("utility", [matthews_utility, mixed_rm_utility])
def test_dot_product_requires_equal_dimensions(utility):
    with pytest.raises(ValueError):
        utility(np.ones(2), np.ones(3))


def test_empty_positions():
    empty = np.array([])
    assert mixed_rm_utility(empty, empty) == 0
    assert shepsle_utility(empty, empty) == 1
    with pytest.raises(ZeroDivisionError):
        matthews_utility(empty, empty)

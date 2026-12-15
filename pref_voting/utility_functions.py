import math

import numpy as np
from scipy.linalg.blas import ddot, dnrm2, sdot, snrm2
from scipy.spatial import distance


def _norm(position):
    """Compute the Euclidean norm in the precision of the position."""
    # Use the same BLAS operations as the previously compiled functions.
    # Even small rounding differences can turn a tie into a strict preference.
    if position.size == 0:
        return 0.0
    if position.dtype == np.float32:
        return np.float32(snrm2(position))
    return dnrm2(position)


def _dot(v_pos, c_pos):
    """Compute the dot product in the precision of the positions."""
    if v_pos.shape != c_pos.shape:
        raise ValueError("Voter and candidate positions must have the same dimensions.")
    if v_pos.size == 0:
        return 0.0
    if v_pos.dtype == np.float32:
        return np.float32(sdot(v_pos, c_pos))
    return ddot(v_pos, c_pos)


try:
    from math import fma as _fma
except ImportError:  # Python 3.10 through 3.12
    import sys
    from fractions import Fraction

    def _fma(a, b, c):
        """Compute a * b + c with one rounding for finite inputs."""
        if not all(map(math.isfinite, (a, b, c))):
            return a * b + c
        # Multiplication by a power of two is exact for a normal result.
        numerator, _ = a.as_integer_ratio()
        product = a * b
        if numerator.bit_count() == 1 and sys.float_info.min <= abs(product) <= sys.float_info.max:
            return product + c
        return float(Fraction(a) * Fraction(b) + Fraction(c))


_DEFAULT_MIXED_RM_BETA = 0.5


def mixed_rm_utility(v_pos: np.ndarray, c_pos: np.ndarray, beta=_DEFAULT_MIXED_RM_BETA):
    """Based on the Rabinowitz and Macdonald (1989) mixed model described on pages 43-44 of "A Unified Theory of Voting" by S. Merrill III and B. Grofman.

    beta = 1 is the proximity quadratic utility function
    beta = 0 is the RM directional utility function

    Args:
        v_pos (numpy array): The position(s) of the voter.
        c_pos (numpy array): The position(s) of the candidate.
        beta (float): The beta parameter of the mixed model.

    Returns:
        float: The utility of the candidate to the voter.
    """
    dot_product = float(_dot(v_pos, c_pos))
    distance = _norm(v_pos - c_pos)
    squared_distance = distance * distance

    # Preserve the original rounding when both factors are single precision.
    if isinstance(beta, np.float32) and isinstance(squared_distance, np.float32):
        directional = 2 * (1 - float(beta)) * dot_product
        return directional - float(beta * squared_distance)

    return _mixed_rm_score(dot_product, float(squared_distance), float(beta))


def _mixed_rm_score(dot_product, squared_distance, beta):
    """Subtract the distance penalty from the directional score."""
    directional = 2 * (1 - beta) * dot_product
    # Round the final multiplication and subtraction together to preserve ties.
    return _fma(-beta, squared_distance, directional)


def _mixed_rm_float64(v_pos, c_pos, beta=_DEFAULT_MIXED_RM_BETA):
    """Evaluate Mixed RM for two nonempty float64 vectors of equal length.

    The caller has already checked each position, so the dot product and
    distance can use the double-precision BLAS routines directly.
    """
    distance = dnrm2(v_pos - c_pos)
    return _mixed_rm_score(ddot(v_pos, c_pos), distance * distance, float(beta))


def rm_utility(v_pos: np.ndarray, c_pos: np.ndarray):
    """Based on the Rabinowitz and Macdonald (1989) pure directional model. See "A Unified Theory of Voting" by S. Merrill III and B. Grofman, pg. 31.

    Args:
        v_pos (numpy array): The position(s) of the voter.
        c_pos (numpy array): The position(s) of the candidate.

    Returns:
        float: The utility of the candidate to the voter.
    """
    return np.dot(v_pos, c_pos)


def linear_utility(v_pos: np.ndarray, c_pos: np.ndarray):
    """
    The utility of the candidate for the voter is negative of the Euclidean distance between the positions.

    Args:
        v_pos (numpy array): The position(s) of the voter.
        c_pos (numpy array): The position(s) of the candidate.
    Returns:
        float: The utility of the candidate to the voter.
    """
    return -np.linalg.norm(v_pos - c_pos)


def quadratic_utility(v_pos: np.ndarray, c_pos: np.ndarray):
    """
    The utility of the candidate for the voter is negative of the squared Euclidean distance between the positions.

    Args:
        v_pos (numpy array): The position(s) of the voter.
        c_pos (numpy array): The position(s) of the candidate.
    Returns:
        float: The utility of the candidate to the voter.
    """
    return -np.linalg.norm(v_pos - c_pos)**2


def city_block_utility(v_pos: np.ndarray, c_pos: np.ndarray):
    """
    The utility of the candidate for the voter is the negative of the city-block distance between the positions (also known as the Manhattan distance).

    Args:
        v_pos (numpy array): The position(s) of the voter.
        c_pos (numpy array): The position(s) of the candidate.
    Returns:
        float: The utility of the candidate to the voter.
    """
    return -distance.cityblock(v_pos, c_pos)


def shepsle_utility(v_pos: np.ndarray, c_pos: np.ndarray, kappa: float = 1):
    """
    The Shepsle utility function from "The Strategy of Ambiguity: Uncertainty and Electoral Competition" by Kenneth A. Shepsle, American Political Science Review, 1972, vol. 66, issue 2, pp. 555-568.   For a justification of this utility function, see Appendix B from *Making Multicandidate Elections More Democratic* (https://doi.org/10.1515/9781400859504.114) by S. Merrill III.

    Args:
        v_pos (numpy array): The position(s) of the voter.
        c_pos (numpy array): The position(s) of the candidate.
        kappa (float): A parameter that determines the steepness of the utility function.
    Returns:
        float: The utility of the candidate to the voter.
    """
    d = _norm(v_pos - c_pos)
    # Preserve the precision of the two squares before multiplying them.
    if isinstance(kappa, np.float32) and isinstance(d, np.float32):
        return math.exp(-float((kappa * kappa) * (d * d)) / 2)
    return math.exp(-float(kappa * kappa) * float(d * d) / 2)


def matthews_utility(v_pos: np.ndarray, c_pos: np.ndarray):
    """
    Based on the Matthews directional model.  See "A Unified Theory of Voting" by S. Merrill III and B. Grofman, pg. 26.

    Args:
        v_pos (numpy array): The position(s) of the voter.
        c_pos (numpy array): The position(s) of the candidate.
    Returns:
        float: The utility of the candidate to the voter.

    """
    denominator = _norm(v_pos) * _norm(c_pos)
    if denominator == 0:
        raise ZeroDivisionError("division by zero")
    return float(_dot(v_pos, c_pos) / denominator)

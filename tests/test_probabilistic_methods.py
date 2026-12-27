import pytest

from pref_voting.probabilistic_methods import mixture, pr_borda, random_dictator
from pref_voting.profiles import Profile


@pytest.mark.parametrize(
    "curr_cands, expected",
    [
        (None, {0: 5 / 12, 1: 3 / 8, 2: 1 / 6, 3: 1 / 24}),
        ([0, 2, 3], {0: 1 / 2, 2: 5 / 12, 3: 1 / 12}),
        ([], {}),
    ],
)
def test_mixture_respects_curr_cands(curr_cands, expected):
    profile = Profile([[0, 1, 2, 3], [1, 2, 3, 0]], rcounts=[2, 1])
    method = mixture(random_dictator, pr_borda, alpha=0.25)

    assert method(profile, curr_cands=curr_cands) == pytest.approx(expected)
    assert method.support(profile, curr_cands=curr_cands) == sorted(expected)

import math

import pytest

from clara_train.grpo import advantages, group_loss, kl, token_loss


def test_equal_rewards_give_zero_advantage():
    assert advantages([0.5, 0.5, 0.5]) == [0.0, 0.0, 0.0]


def test_advantages_are_standardised():
    a = advantages([1.0, 0.0, 1.0, 0.0])
    assert a == pytest.approx([1.0, -1.0, 1.0, -1.0], abs=1e-6)


def test_kl_zero_when_equal_positive_otherwise():
    assert kl([-1.0, -2.0], [-1.0, -2.0]) == [0.0, 0.0]
    assert all(v > 0 for v in kl([-1.0, -2.0], [-1.5, -1.0]))


def test_clipped_branch_has_zero_gradient():
    eps = 0.2
    old, ref = [-1.0], [-1.0]
    new = [-1.0 + math.log(1.5)]  # ratio 1.5 > 1 + eps
    f = lambda x: token_loss([x], old, ref, 1.0, [1], eps=eps, beta=0.0)
    h = 1e-6
    assert (f(new[0] + h) - f(new[0] - h)) / (2 * h) == pytest.approx(0.0, abs=1e-9)
    assert f(new[0]) == pytest.approx(-(1 + eps))
    # control: inside the clip range the gradient is nonzero
    g = lambda x: token_loss([x], old, ref, 1.0, [1], eps=eps, beta=0.0)
    inside = -1.0 + math.log(1.1)
    assert abs((g(inside + h) - g(inside - h)) / (2 * h)) > 0.5


def test_masked_positions_do_not_change_loss():
    new, old, ref = [-1.0, -0.5, -2.0], [-1.1, -0.4, -2.0], [-1.2, -0.6, -1.0]
    base = token_loss(new[:2], old[:2], ref[:2], 0.7, [1, 1])
    padded = token_loss(new, old, ref, 0.7, [1, 1, 0])
    assert padded == pytest.approx(base)
    changed = token_loss(new[:2] + [5.0], old[:2] + [-3.0], ref[:2] + [9.0], 0.7, [1, 1, 0])
    assert changed == pytest.approx(base)


def test_empty_mask_returns_zero():
    assert token_loss([-1.0], [-1.0], [-1.0], 1.0, [0]) == 0.0


def test_group_loss_is_mean_of_token_losses():
    new = [[-1.0, -1.2], [-0.8]]
    old = [[-1.0, -1.0], [-1.0]]
    ref = [[-1.1, -1.0], [-0.9]]
    masks = [[1, 1], [1]]
    rewards = [1.0, 0.0]
    adv = advantages(rewards)
    expected = (token_loss(new[0], old[0], ref[0], adv[0], masks[0]) + token_loss(new[1], old[1], ref[1], adv[1], masks[1])) / 2
    assert group_loss(new, old, ref, rewards, masks) == pytest.approx(expected)

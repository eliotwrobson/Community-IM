"""
Algorithms for BGFIM with arbitrary nondecreasing responses, and baselines from other papers.

The response of each user is given by its values at discounts 0, 1/m, ..., 1, and is linear in
between. Other than in gim_im.py, results are vectors with the discount of each user.
"""

from dataclasses import dataclass

import numpy as np
from cynetdiff.models import ReverseReachableSets

from gim_im import BUDGET_TOLERANCE, FloatArray


@dataclass(frozen=True)
class ResponseCurves:
    # One row for each user, and one column for each discount
    values: FloatArray
    # Cost of a discount of 1
    w: FloatArray

    def __post_init__(self) -> None:
        if self.values.ndim != 2 or self.values.shape[0] != self.w.shape[0]:
            raise ValueError("There must be one row of values for each user.")
        if self.values.shape[1] < 2:
            raise ValueError("Values for discounts 0 and 1 are required.")
        if np.any(np.diff(self.values, axis=1) < 0.0):
            raise ValueError("Responses must be nondecreasing.")
        if np.any(self.values[:, 0] < 0.0) or np.any(self.values[:, -1] > 1.0):
            raise ValueError("Responses must be between 0 and 1.")
        if not np.all(self.w > 0.0):
            raise ValueError("Every w must be positive.")

    @property
    def num_intervals(self) -> int:
        return self.values.shape[1] - 1

    def seed_probs(self, discounts: FloatArray) -> FloatArray:
        """The probability that each user is a seed."""
        position = np.clip(discounts, 0.0, 1.0) * self.num_intervals
        index = np.minimum(position.astype(int), self.num_intervals - 1)
        fraction = position - index
        users = np.arange(len(self.w))
        return (1.0 - fraction) * self.values[users, index] + fraction * self.values[
            users, index + 1
        ]

    def endpoints_only(self) -> "ResponseCurves":
        """Linear responses with the same probabilities for discounts 0 and 1."""
        return ResponseCurves(self.values[:, [0, -1]], self.w)


def best_jumps(
    values: FloatArray, start: int, max_steps: FloatArray | None = None
) -> tuple[FloatArray, np.ndarray]:
    """
    For each row, the highest average slope (per interval) from the given column to a later
    one, and the last column that attains it. This follows the upper concave envelope.
    """
    steps = np.arange(1, values.shape[1] - start)
    slopes = (values[:, start + 1 :] - values[:, [start]]) / steps
    if max_steps is not None:
        slopes = np.where(steps <= max_steps[:, None], slopes, -1.0)
    # Reversed, to get the last maximum
    best = slopes.shape[1] - 1 - np.argmax(slopes[:, ::-1], axis=1)
    return slopes[np.arange(len(values)), best], start + 1 + best


@dataclass(frozen=True)
class GeneralAllocation:
    # Feasible discounts
    discounts: FloatArray
    # Cost of the path after each step, and the estimated lift per unit of budget of the step.
    # Only includes steps that follow the envelopes, and never exceeds the budget.
    path_budgets: list[float]
    path_rates: list[float]


def general_greedy(
    rr_sets: ReverseReachableSets,
    curves: ResponseCurves,
    budget: float,
    *,
    num_threads: int = 1,
) -> GeneralAllocation:
    """
    Repeatedly raises the discount of a user to the next breakpoint of the upper concave
    envelope of its response, choosing the highest increase of the influence per unit of
    budget. Once the next step is too expensive, uses the best steps that are affordable. If
    offering a discount only to the user of the step that didn't fit is better, returns that.
    """

    num_intervals = curves.num_intervals
    slopes, targets = best_jumps(curves.values, 0)
    slopes, targets = slopes.copy(), targets.copy()
    position = np.zeros(len(curves.w), dtype=int)
    seed_probs = curves.values[:, 0].copy()
    step_costs = curves.w / num_intervals

    spent = 0.0
    path_budgets: list[float] = []
    path_rates: list[float] = []
    single: FloatArray | None = None

    while budget - spent > BUDGET_TOLERANCE:
        gains = rr_sets.compute_gains(seed_probs, num_threads=num_threads)
        rates = gains * slopes / step_costs
        user = int(rates.argmax())
        if rates[user] <= 0.0:
            break

        # The gain of a user does not depend on its own discount, and other gains can only
        # decrease. So the user stays the best choice until its rate is below the others.
        others = rates.copy()
        others[user] = -1.0
        threshold = float(others.max())
        out_of_budget = False

        while slopes[user] > 0.0 and rates[user] >= threshold:
            target = int(targets[user])
            cost = float((target - position[user]) * step_costs[user])
            if spent + cost > budget + BUDGET_TOLERANCE:
                single = np.zeros(len(curves.w))
                single[user] = target / num_intervals
                out_of_budget = True
                break

            spent += cost
            position[user] = target
            path_budgets.append(spent)
            path_rates.append(float(rates[user]))

            if target == num_intervals:
                slopes[user] = -1.0
            else:
                slope, new_target = best_jumps(curves.values[[user]], target)
                slopes[user], targets[user] = slope[0], new_target[0]
            rates[user] = gains[user] * slopes[user] / step_costs[user]

        seed_probs[user] = curves.values[user, position[user]]
        if out_of_budget:
            break

    discounts = position / num_intervals
    if single is None:
        return GeneralAllocation(discounts, path_budgets, path_rates)

    # Use the rest of the budget. Only few steps remain, so this can be slower.
    while budget - spent > BUDGET_TOLERANCE:
        gains = rr_sets.compute_gains(seed_probs, num_threads=num_threads)
        left = budget - spent
        affordable = np.floor(left / step_costs + BUDGET_TOLERANCE)
        slopes = np.full(len(curves.w), -1.0)
        for start in np.unique(position):
            rows = np.flatnonzero((position == start) & (affordable >= 1))
            if start < num_intervals and len(rows) > 0:
                slopes[rows], targets[rows] = best_jumps(
                    curves.values[rows], int(start), affordable[rows]
                )
        rates = gains * slopes / step_costs
        user = int(rates.argmax())
        if rates[user] <= 0.0:
            # Less than one interval is left for every user.
            next_position = np.minimum(position + 1, num_intervals)
            users = np.arange(len(curves.w))
            rates = (
                gains
                * (curves.values[users, next_position] - curves.values[users, position])
                / step_costs
            )
            user = int(rates.argmax())
            if rates[user] > 0.0:
                discounts[user] = min(1.0, discounts[user] + left / curves.w[user])
            break

        spent += float((targets[user] - position[user]) * step_costs[user])
        position[user] = targets[user]
        discounts[user] = position[user] / num_intervals
        seed_probs[user] = curves.values[user, position[user]]

    if single @ curves.w <= budget + BUDGET_TOLERANCE:
        influences = [
            rr_sets.compute_influence(curves.seed_probs(x), num_threads=num_threads)
            for x in (discounts, single)
        ]
        if influences[1] > influences[0]:
            discounts = single

    return GeneralAllocation(discounts, path_budgets, path_rates)


def full_discounts_greedy(
    rr_sets: ReverseReachableSets,
    curves: ResponseCurves,
    budget: float,
    *,
    num_threads: int = 1,
) -> FloatArray:
    """Only offers discounts of 1, except that the last user gets the rest of the budget."""
    return general_greedy(
        rr_sets, curves.endpoints_only(), budget, num_threads=num_threads
    ).discounts


def classical_im(
    rr_sets: ReverseReachableSets,
    curves: ResponseCurves,
    budget: float,
    *,
    num_threads: int = 1,
) -> FloatArray:
    """Selects seeds as in influence maximization without costs or responses, for discounts of 1."""
    seeds = np.zeros(len(curves.w))
    discounts = np.zeros(len(curves.w))
    spent = 0.0
    while budget - spent > BUDGET_TOLERANCE and not np.all(seeds):
        gains = rr_sets.compute_gains(seeds, num_threads=num_threads)
        gains[seeds > 0.0] = -1.0
        user = int(gains.argmax())
        discounts[user] = min(1.0, (budget - spent) / curves.w[user])
        spent += float(discounts[user] * curves.w[user])
        seeds[user] = 1.0
    return discounts


def uniform_discount(curves: ResponseCurves, budget: float) -> FloatArray:
    """The same discount for all users."""
    return np.full(len(curves.w), min(1.0, budget / float(curves.w.sum())))


def unified_discount(
    rr_sets: ReverseReachableSets,
    curves: ResponseCurves,
    budget: float,
    *,
    num_threads: int = 1,
) -> FloatArray:
    """
    The best allocation where all chosen users get the same discount (Yang et al., 2016),
    trying all discounts at which the responses are given. The last user gets the rest.
    """
    best: tuple[float, FloatArray] | None = None

    for column in range(1, curves.num_intervals + 1):
        discount = column / curves.num_intervals
        increase = curves.values[:, column] - curves.values[:, 0]
        costs = discount * curves.w

        seed_probs = curves.values[:, 0].copy()
        discounts = np.zeros(len(curves.w))
        spent = 0.0
        while budget - spent > BUDGET_TOLERANCE:
            rates = (
                rr_sets.compute_gains(seed_probs, num_threads=num_threads)
                * increase
                / costs
            )
            rates[discounts > 0.0] = -1.0
            user = int(rates.argmax())
            if rates[user] <= 0.0:
                break
            discounts[user] = min(discount, (budget - spent) / curves.w[user])
            spent += float(discounts[user] * curves.w[user])
            seed_probs[user] = curves.values[user, column]

        influence = rr_sets.compute_influence(
            curves.seed_probs(discounts), num_threads=num_threads
        )
        if best is None or influence > best[0]:
            best = influence, discounts

    assert best is not None
    return best[1]


def coordinate_descent(
    rr_sets: ReverseReachableSets,
    curves: ResponseCurves,
    discounts: FloatArray,
    *,
    max_rounds: int = 10,
    grid_size: int = 101,
    num_threads: int = 1,
) -> FloatArray:
    """
    Moves budget between pairs of users that have a discount (Yang et al., 2016). Instead of
    all pairs, this uses the best partner of each user in every round.
    """
    discounts = discounts.copy()
    users = np.flatnonzero(discounts)
    if len(users) < 2:
        return discounts

    weights = curves.w[users]
    values = curves.values[users]
    fractions = np.linspace(0.0, 1.0, grid_size)

    def probs(rows: np.ndarray, x: FloatArray) -> FloatArray:
        position = np.clip(x, 0.0, 1.0) * curves.num_intervals
        index = np.minimum(position.astype(int), curves.num_intervals - 1)
        return values[rows, index] + (position - index) * (
            values[rows, index + 1] - values[rows, index]
        )

    for _ in range(max_rounds):
        total_improvement = 0.0
        for i, user in enumerate(users):
            seed_probs = curves.seed_probs(discounts)
            # The influence is A + p_i * B + p_j * C_j + p_i * p_j * D_j.
            seed_probs[user] = 0.0
            without = rr_sets.compute_gains(seed_probs, num_threads=num_threads)
            seed_probs[user] = 1.0
            c = without[users]
            d = rr_sets.compute_gains(seed_probs, num_threads=num_threads)[users] - c

            x_j = discounts[users]
            p_j = probs(np.arange(len(users)), x_j)
            # The gain of the user in "without" uses the current p_j.
            b = without[user] - p_j * d

            total = weights[i] * discounts[user] + weights * x_j
            low = np.maximum(0.0, (total - weights) / weights[i])
            high = np.minimum(1.0, total / weights[i])
            x_i = low[:, None] + (high - low)[:, None] * fractions
            new_j = (total[:, None] - weights[i] * x_i) / weights[:, None]
            p_i = probs(np.full(x_i.shape, i), x_i)
            new_p_j = probs(np.arange(len(users))[:, None], new_j)

            influence = p_i * b[:, None] + new_p_j * c[:, None]
            influence += p_i * new_p_j * d[:, None]
            old_p_i = float(probs(np.array([i]), discounts[[user]])[0])
            improvement = (
                influence - (old_p_i * b + p_j * c + old_p_i * p_j * d)[:, None]
            )
            improvement[i] = 0.0

            j, k = np.unravel_index(int(improvement.argmax()), improvement.shape)
            if improvement[j, k] > 1e-9:
                discounts[user] = min(1.0, x_i[j, k])
                discounts[users[j]] = min(1.0, max(0.0, new_j[j, k]))
                total_improvement += float(improvement[j, k])

        if total_improvement < 1e-3:
            break

    return discounts


def continuous_greedy(
    rr_sets: ReverseReachableSets,
    curves: ResponseCurves,
    budget: float,
    *,
    num_steps: int = 100,
    num_threads: int = 1,
) -> FloatArray:
    """
    Frank-Wolfe variant for monotone DR-submodular functions (Bian et al., 2017). Averages the
    best allocations for the linear approximation of the influence. Needs concave responses.
    """
    users = np.arange(len(curves.w))
    discounts = np.zeros(len(curves.w))

    for _ in range(num_steps):
        position = np.minimum(
            (discounts * curves.num_intervals + 1e-9).astype(int),
            curves.num_intervals - 1,
        )
        slopes = (
            curves.values[users, position + 1] - curves.values[users, position]
        ) * curves.num_intervals
        gains = rr_sets.compute_gains(
            curves.seed_probs(discounts), num_threads=num_threads
        )
        order = np.argsort(-gains * slopes / curves.w, kind="stable")
        spent = np.cumsum(curves.w[order])
        previous = spent - curves.w[order]
        direction = np.zeros(len(curves.w))
        direction[order] = np.clip((budget - previous) / curves.w[order], 0.0, 1.0)
        discounts += direction / num_steps

    return np.minimum(discounts, 1.0)

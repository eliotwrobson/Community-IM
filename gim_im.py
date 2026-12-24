"""
Algorithms for budgeted generalized fractional influence maximization (BGFIM), where a user
v that is offered the discount x_v becomes a seed with probability min(1, a_v * x_v + b_v),
at the cost of w_v * x_v. Users can become seeds without a discount, so the quality of an
allocation is its lift: the influence compared to not offering any discounts.

Influence is estimated using reverse reachable sets. They don't depend on the responses of
the users, so the same sets can be used for any number of parameters and budgets.
"""

import time
import typing as t
from dataclasses import dataclass

import networkx as nx
import numpy as np
import numpy.typing as npt
from cynetdiff.models import ReverseReachableSets
from depqdict import DepqDict

FloatArray = npt.NDArray[np.float64]

# Leftover budgets below this are rounding errors.
BUDGET_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Responses:
    """Parameters of the response of each user, in the order of the nodes."""

    a: FloatArray
    b: FloatArray
    w: FloatArray

    def __post_init__(self) -> None:
        if not self.a.shape == self.b.shape == self.w.shape:
            raise ValueError("The parameters must have the same length.")
        if not np.all(self.a >= 0.0):
            raise ValueError("Every a must be nonnegative.")
        if not np.all((self.b >= 0.0) & (self.b <= 1.0)):
            raise ValueError("Every b must be between 0 and 1.")
        if not np.all(self.w > 0.0):
            raise ValueError("Every w must be positive.")

    @classmethod
    def from_graph(cls, graph: nx.DiGraph) -> t.Self:
        """Uses the attributes "a", "b" and "w" of the nodes, which must be 0, 1, ..."""
        if list(graph) != list(range(graph.number_of_nodes())):
            raise ValueError("Nodes must be labeled 0, 1, ... in order.")

        return cls(
            *(
                np.array([value for _, value in graph.nodes(data=name)], dtype=float)
                for name in ("a", "b", "w")
            )
        )

    def max_discounts(self) -> FloatArray:
        """The largest discount of each user that still has an effect, at most 1."""
        return np.minimum(
            1.0,
            np.divide(
                1.0 - self.b, self.a, out=np.zeros_like(self.a), where=self.a > 0.0
            ),
        )

    def seed_prob(self, node: int, discount: float) -> float:
        return min(1.0, float(self.a[node] * discount + self.b[node]))


class AllocationStep(t.NamedTuple):
    node: int
    discount: float
    # Total cost of the discounts up to and including this one
    budget: float
    # Seconds since the start of the algorithm
    time_taken: float
    # Estimated lift per unit of budget, or nan if the algorithm doesn't compute it
    rate: float


def gim_greedy(
    rr_sets: ReverseReachableSets,
    responses: Responses,
    budget: float,
    *,
    ignore_baseline: bool = False,
    num_threads: int = 1,
) -> list[AllocationStep]:
    """
    Repeatedly offers the largest useful discount to the user with the highest increase of
    the influence per unit of budget. The solutions for smaller budgets are prefixes.

    The influence is linear in the discount of a single user, so the increase does not
    depend on the size of the discount. It accounts for users that become seeds without a
    discount, which is needed for the approximation guarantee.

    ignore_baseline: Select users as if others only become seeds if they get a discount. This
    was the original version of the algorithm. It has no guarantee if any b is positive.
    """

    start_time = time.perf_counter()

    max_discounts = responses.max_discounts()
    scale = responses.a / responses.w
    available = max_discounts > 0.0
    seed_probs = np.zeros_like(responses.b) if ignore_baseline else responses.b.copy()

    steps: list[AllocationStep] = []
    spent = 0.0

    while budget - spent > BUDGET_TOLERANCE and available.any():
        rates = scale * rr_sets.compute_gains(seed_probs, num_threads=num_threads)
        rates[~available] = -1.0
        node = int(rates.argmax())

        weight = float(responses.w[node])
        discount = min(float(max_discounts[node]), (budget - spent) / weight)
        spent += discount * weight

        available[node] = False
        seed_probs[node] = (
            1.0 if ignore_baseline else responses.seed_prob(node, discount)
        )

        steps.append(
            AllocationStep(
                node,
                discount,
                spent,
                time.perf_counter() - start_time,
                float("nan") if ignore_baseline else float(rates[node]),
            )
        )

    return steps


def gim_degree_discount(
    graph: nx.DiGraph, responses: Responses, budget: float
) -> list[AllocationStep]:
    """Degree discount heuristic, with scores divided by the cost of each user."""

    start_time = time.perf_counter()

    max_discounts = responses.max_discounts()
    costs = max_discounts * responses.w

    num_selected_neighbors: dict[int, int] = {}
    scores: DepqDict[int, float] = DepqDict()

    for node, out_degree in graph.out_degree():
        if costs[node] > 0.0:
            scores[node] = out_degree / costs[node]

    steps: list[AllocationStep] = []
    spent = 0.0

    while budget - spent > BUDGET_TOLERANCE and len(scores) > 0:
        node, _ = scores.pop_max_item()

        weight = float(responses.w[node])
        discount = min(float(max_discounts[node]), (budget - spent) / weight)
        spent += discount * weight

        steps.append(
            AllocationStep(
                node, discount, spent, time.perf_counter() - start_time, float("nan")
            )
        )

        for v in graph.predecessors(node):
            if v not in scores:
                continue

            t_v = num_selected_neighbors.get(v, 0) + 1
            num_selected_neighbors[v] = t_v
            d_v = graph.out_degree(v)

            # NOTE this assumes that the activation probability is the same for all out
            # edges of v.
            scores[v] = (
                d_v - 2 * t_v - (d_v - t_v) * t_v * graph[v][node]["activation_prob"]
            ) / costs[v]

    return steps


def compute_seed_probs(
    responses: Responses, steps: t.Iterable[AllocationStep]
) -> FloatArray:
    """The probability that each user is a seed, including users without a discount."""
    seed_probs = responses.b.copy()
    for step in steps:
        seed_probs[step.node] = responses.seed_prob(step.node, step.discount)
    return seed_probs


@dataclass(frozen=True)
class LiftCurve:
    """
    Lift of the prefixes of an allocation. The influence is linear in every single discount,
    so linear interpolation is exact for the budgets in between.
    """

    # Influence without any discounts
    baseline_influence: float
    # Both start with 0
    budgets: FloatArray
    lifts: FloatArray

    def lift_at(self, budget: npt.ArrayLike) -> FloatArray:
        return np.asarray(
            np.interp(np.asarray(budget, dtype=float), self.budgets, self.lifts)
        )


def compute_lift_curve(
    rr_sets: ReverseReachableSets,
    responses: Responses,
    steps: list[AllocationStep],
    *,
    num_threads: int = 1,
) -> LiftCurve:
    """
    rr_sets: Must not be the sets used to select the allocation, since the lift is
    overestimated otherwise.
    """

    seed_probs = responses.b.copy()
    influences = [rr_sets.compute_influence(seed_probs, num_threads=num_threads)]

    for step in steps:
        seed_probs[step.node] = responses.seed_prob(step.node, step.discount)
        influences.append(
            rr_sets.compute_influence(seed_probs, num_threads=num_threads)
        )

    return LiftCurve(
        baseline_influence=influences[0],
        budgets=np.array([0.0] + [step.budget for step in steps]),
        lifts=np.array(influences) - influences[0],
    )


def select_budget(steps: list[AllocationStep], price: float, cost: float) -> float:
    """
    The budget with the highest profit, price * lift - cost * budget, up to the budget of the
    given allocation. This must be a result of gim_greedy, whose rates never increase. So the
    profit is concave in the budget, and it is optimal to stop at the first step that costs
    more than it earns.
    """

    budget = 0.0
    for step in steps:
        if np.isnan(step.rate):
            raise ValueError("The allocation does not contain rates.")
        if price * step.rate <= cost:
            break
        budget = step.budget

    return budget

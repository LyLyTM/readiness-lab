"""Exact finite model of readiness bottlenecks for long-horizon agents.

Self-formalised from the abstract of "Bottleneck Certificates:
Counterfactual Distillation for Readiness-Aware Long-Horizon LLM Agents"
(arXiv:2612.38589).  Only the abstract was read; nothing from the paper
(benchmarks, distillation pipeline, numbers) is reproduced.  Every number
produced here belongs to the small model defined below.

Model
-----
* ``n`` prerequisite nodes.  A state is the subset ``S`` of nodes whose
  completion has been *verified*.  Preparing node ``i`` is only allowed
  once its DAG parents are in ``S`` (route structure), costs ``c_i`` and
  takes one step.
* Committing ends the episode: success with probability ``p(S)``, reward
  ``R`` on success and ``-F`` on failure.  ``p`` is route-dependent:
  each route ``r`` needs bottleneck set ``B_r`` and every missing
  bottleneck ``i`` multiplies that route's success probability by a
  factor ``f_i in (0, 1]`` (``f_i = 1`` is a decoy prerequisite).
  ``p(S) = max_r  p_r * prod_{i in B_r \\ S} f_i``.
* Horizon ``H`` steps; running out of steps without committing pays 0
  (minus preparation costs already spent).
* All arithmetic is exact ``Fraction``.  The optimal policy is computed
  by finite-horizon DP over the ``2^n`` subsets; restricted policies
  (count-only certificate, noisy certificate, myopic, prepare-all,
  commit-now) are evaluated exactly under the same dynamics.
"""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import random

F = Fraction


class Task:
    """One readiness task: DAG + routes + costs + horizon."""

    def __init__(self, parents, routes, route_p, factor, cost,
                 reward=F(1), fail=F(0), horizon=8):
        # parents[i]: frozenset of nodes that must be verified before i
        # routes: list of frozensets B_r ; route_p[r]: base success prob
        # factor[i]: multiplier when bottleneck i is missing (1 = decoy)
        # cost[i]: preparation cost of node i
        self.n = len(parents)
        self.parents = [frozenset(p) for p in parents]
        self.routes = [frozenset(r) for r in routes]
        self.route_p = list(route_p)
        self.factor = list(factor)
        self.cost = list(cost)
        self.reward = reward
        self.fail = fail
        self.horizon = horizon
        assert all(0 < f <= 1 for f in self.factor)
        assert all(0 < p <= 1 for p in self.route_p)

    # -- state helpers (state = frozenset of verified nodes) -------------
    def eligible(self, S):
        return [i for i in range(self.n)
                if i not in S and self.parents[i] <= S]

    def commit_prob(self, S):
        best = F(0)
        for B, p in zip(self.routes, self.route_p):
            q = p
            for i in B - S:
                q *= self.factor[i]
            if q > best:
                best = q
        return best

    def commit_value(self, S):
        p = self.commit_prob(S)
        return p * self.reward - (1 - p) * self.fail

    def bottlenecks(self):
        out = set()
        for B in self.routes:
            out |= {i for i in B if self.factor[i] < 1}
        return frozenset(out)


def optimal(task):
    """Return (V, policy): V[(S, t)] exact value with t steps left,
    policy[(S, t)] in {'commit', 'abandon', i}."""
    V, pol = {}, {}

    def solve(S, t):
        key = (S, t)
        if key in V:
            return V[key]
        if t == 0:
            V[key] = F(0)
            pol[key] = 'abandon'
            return V[key]
        options = [(task.commit_value(S), 'commit'), (F(0), 'abandon')]
        for i in task.eligible(S):
            options.append((-task.cost[i] + solve(S | {i}, t - 1), i))
        # deterministic tie-break: prefer commit, then smallest node
        best = max(options, key=lambda o: (o[0], o[1] == 'commit',
                                           -(o[1] if isinstance(o[1], int) else 99)))
        V[key] = best[0]
        pol[key] = best[1]
        return V[key]

    solve(frozenset(), task.horizon)
    # fill every reachable (S, t) for census use
    for r in range(task.n + 1):
        for comb in combinations(range(task.n), r):
            for t in range(task.horizon + 1):
                solve(frozenset(comb), t)
    return V, pol


def evaluate(task, decide):
    """Exact expected return of a deterministic policy.

    ``decide(S, t)`` returns 'commit', 'abandon' or a node to prepare.
    Preparation is deterministic here (verified completion)."""
    memo = {}

    def ev(S, t):
        key = (S, t)
        if key in memo:
            return memo[key]
        if t == 0:
            memo[key] = F(0)
            return memo[key]
        a = decide(S, t)
        if a == 'commit':
            v = task.commit_value(S)
        elif a == 'abandon':
            v = F(0)
        else:
            assert a in task.eligible(S), (a, S)
            v = -task.cost[a] + ev(S | {a}, t - 1)
        memo[key] = v
        return v

    return ev(frozenset(), task.horizon)


# -- restricted / baseline policies ---------------------------------------

def pol_commit_now(task):
    return lambda S, t: 'commit'


def pol_prepare_all(task):
    """Prepare every eligible node (smallest first) until none remain,
    then commit.  The 'never act early' extreme."""
    def decide(S, t):
        el = task.eligible(S)
        if el and t > 1:
            return el[0]
        return 'commit'
    return decide


def pol_myopic(task):
    """One-step lookahead: prepare only if a single preparation already
    raises commit value by more than its cost.  This is what an
    outcome-only signal can see locally."""
    def decide(S, t):
        base = task.commit_value(S)
        best_i, best_gain = None, F(0)
        for i in task.eligible(S):
            gain = task.commit_value(S | {i}) - base - task.cost[i]
            if gain > best_gain:
                best_i, best_gain = i, gain
        if best_i is not None and t > 1:
            return best_i
        return 'commit' if base >= 0 else 'abandon'
    return decide


def pol_count_certificate(task, threshold):
    """Certificate compressed to a *count*: commit once at least
    ``threshold`` nodes are verified, preparing smallest-index first.
    Cannot tell bottlenecks from decoys."""
    def decide(S, t):
        if len(S) >= threshold or t == 1:
            return 'commit'
        el = task.eligible(S)
        return el[0] if el else 'commit'
    return decide


def pol_bottleneck_certificate(task):
    """Certificate naming exactly the missing bottlenecks of the best
    route: prepare those (respecting DAG order), commit when none of
    the chosen route's bottlenecks is missing.  Route chosen once, at
    the start, by final commit value minus preparation cost."""
    def route_score(B, p):
        need = {i for i in B if task.factor[i] < 1}
        # ancestors needed to unlock them
        need = closure(task, need)
        return task.commit_value(need) - sum(task.cost[i] for i in need), need
    _, need = max((route_score(B, p) for B, p in zip(task.routes, task.route_p)),
                  key=lambda x: x[0])

    def decide(S, t):
        todo = [i for i in task.eligible(S) if i in need]
        if todo and t > 1:
            return todo[0]
        return 'commit'
    return decide


def closure(task, nodes):
    out = set(nodes)
    frontier = list(nodes)
    while frontier:
        i = frontier.pop()
        for par in task.parents[i]:
            if par not in out:
                out.add(par)
                frontier.append(par)
    return frozenset(out)


def pol_noisy_certificate(task, eps):
    """Certificate claims 'ready' with false-positive rate ``eps`` while
    bottlenecks are missing (and never false-negative).  Evaluated as a
    stochastic policy: at each state with missing bottlenecks the agent
    commits early with probability ``eps``.  Returns exact expectation
    via its own recursion."""
    base = pol_bottleneck_certificate(task)
    memo = {}

    def ev(S, t):
        key = (S, t)
        if key in memo:
            return memo[key]
        if t == 0:
            memo[key] = F(0)
            return memo[key]
        a = base(S, t)
        if a == 'commit':
            v = task.commit_value(S)
        else:
            follow = -task.cost[a] + ev(S | {a}, t - 1)
            v = eps * task.commit_value(S) + (1 - eps) * follow
        memo[key] = v
        return v

    return ev(frozenset(), task.horizon)


def counterfactual_values(task, V=None):
    """Certificate value of each node: V(S + i) - V(S) at the start state
    and its range over all states S where i is eligible.  Route
    dependence shows up as a wide range (critical here, worthless
    there)."""
    if V is None:
        V, _ = optimal(task)
    H = task.horizon
    out = {}
    for i in range(task.n):
        vals = []
        for r in range(task.n):
            for comb in combinations(range(task.n), r):
                S = frozenset(comb)
                if i in task.eligible(S):
                    vals.append(V[(S | {i}, H - 1)] - V[(S, H)])
        out[i] = (min(vals), max(vals)) if vals else (None, None)
    return out


def preference_flips(task):
    """Teacher signal density: over all states S (full horizon), how
    often does flipping one certificate bit (adding node i to S) change
    the optimal action?  Compare with outcome-only supervision, which
    yields one bit per episode (success/failure)."""
    V, pol = optimal(task)
    H = task.horizon
    flips = total = 0
    for r in range(task.n):
        for comb in combinations(range(task.n), r):
            S = frozenset(comb)
            for i in task.eligible(S):
                total += 1
                if pol[(S, H)] != pol[(S | {i}, H)]:
                    flips += 1
    return flips, total


# -- matched-control measurement ------------------------------------------

def bottleneck_effect_estimates(strata):
    """Simpson-style measurement of a bottleneck's effect.

    ``strata``: list of (weight, p_commit_if_done, p_commit_if_missing,
    share_done) with exact Fractions -- e.g. easy vs hard routes, where
    agents who completed the prerequisite disproportionately took the
    hard route.  Returns (naive difference, matched/stratified
    difference).  The naive estimator can have the wrong sign."""
    if any(s in (0, 1) for _, _, _, s in strata):
        raise ValueError('share_done must be strictly between 0 and 1')
    w_done = sum(w * s for w, _, _, s in strata)
    w_miss = sum(w * (1 - s) for w, _, _, s in strata)
    done = sum(w * s * pd for w, pd, _, s in strata) / w_done
    miss = sum(w * (1 - s) * pm for w, _, pm, s in strata) / w_miss
    matched = sum(w * (pd - pm) for w, pd, pm, _ in strata)
    return done - miss, matched


# -- random census ---------------------------------------------------------

def random_task(rng, n=6, horizon=8):
    parents = []
    for i in range(n):
        parents.append(frozenset(j for j in range(i) if rng.random() < 3 / 10))
    n_routes = rng.choice([1, 1, 2])
    routes, route_p = [], []
    for _ in range(n_routes):
        B = frozenset(i for i in range(n) if rng.random() < 1 / 2)
        routes.append(B)
        route_p.append(F(rng.choice([3, 4, 5]), 5))
    factor = [F(rng.choice([1, 2, 3, 4, 5, 10]), 10) if rng.random() < 3 / 4
              else F(1) for _ in range(n)]
    cost = [F(rng.choice([1, 2, 3, 5, 8, 13]), 100) for _ in range(n)]
    return Task(parents, routes, route_p, factor, cost,
                reward=F(1), fail=F(rng.choice([0, 0, 1, 2]), 5),
                horizon=horizon)


def census(seed=0, trials=300, n=6, horizon=8):
    rng = random.Random(seed)
    rows = []
    for _ in range(trials):
        task = random_task(rng, n=n, horizon=horizon)
        V, _ = optimal(task)
        opt = V[(frozenset(), horizon)]
        vals = {
            'optimal': opt,
            'commit_now': evaluate(task, pol_commit_now(task)),
            'prepare_all': evaluate(task, pol_prepare_all(task)),
            'myopic': evaluate(task, pol_myopic(task)),
            'bottleneck_cert': evaluate(task, pol_bottleneck_certificate(task)),
            'count_cert_best': max(
                evaluate(task, pol_count_certificate(task, k))
                for k in range(n + 2)),
        }
        rows.append(vals)
    return rows


# -- transfer to unseen readiness structures -------------------------------

def permuted_task(task, perm):
    """Relabel nodes by ``perm`` (new label of old node i is perm[i]).
    Same readiness structure, unseen surface form."""
    n = task.n
    parents = [frozenset() for _ in range(n)]
    for i in range(n):
        parents[perm[i]] = frozenset(perm[j] for j in task.parents[i])
    routes = [frozenset(perm[i] for i in B) for B in task.routes]
    factor = [None] * n
    cost = [None] * n
    for i in range(n):
        factor[perm[i]] = task.factor[i]
        cost[perm[i]] = task.cost[i]
    return Task(parents, routes, task.route_p, factor, cost,
                reward=task.reward, fail=task.fail, horizon=task.horizon)


def memorised_policy(task):
    """Optimal state->action table of ``task``, applied verbatim to a
    (possibly relabelled) task with the same n.  Falls back to commit
    when the memorised action is not eligible."""
    _, pol = optimal(task)
    H = task.horizon

    def decide(S, t):
        a = pol.get((S, min(t, H)), 'commit')
        return a
    return decide


def evaluate_lenient(task, decide):
    """Like evaluate, but an ineligible memorised preparation degrades
    to committing (the agent cannot execute what it memorised)."""
    memo = {}

    def ev(S, t):
        key = (S, t)
        if key in memo:
            return memo[key]
        if t == 0:
            memo[key] = F(0)
            return memo[key]
        a = decide(S, t)
        if a == 'commit' or (isinstance(a, int) and a not in task.eligible(S)):
            v = task.commit_value(S)
        elif a == 'abandon':
            v = F(0)
        else:
            v = -task.cost[a] + ev(S | {a}, t - 1)
        memo[key] = v
        return v

    return ev(frozenset(), task.horizon)


# -- unverified preparation: value of verification --------------------------

def unverified_value(task, q, verify_cost, allow_verify=True):
    """Exact optimal value when preparation is *unverified*.

    No DAG (parents ignored): an attempt on node i succeeds with
    probability ``q`` independently, but the agent does not observe the
    outcome.  Belief state: verified-done set K plus attempt counts for
    the rest (node i is done with probability 1-(1-q)^a_i, independent).
    Actions: attempt i (cost c_i), verify (cost ``verify_cost``, reveals
    the true set), commit, abandon.  With ``allow_verify=False`` the
    agent must commit blind.  ``q = 1`` recovers the verified model
    (without DAG constraints)."""
    n, H = task.n, task.horizon
    memo = {}

    def belief_commit(K, attempts):
        # E[commit value] over independent unknown nodes
        unknown = [i for i in range(n) if i not in K]
        total = F(0)
        for r in range(len(unknown) + 1):
            for comb in combinations(unknown, r):
                prob = F(1)
                for i in unknown:
                    done_p = 1 - (1 - q) ** attempts[i]
                    prob *= done_p if i in comb else (1 - done_p)
                total += prob * task.commit_value(K | set(comb))
        return total

    def solve(K, attempts, t):
        key = (K, attempts, t)
        if key in memo:
            return memo[key]
        if t == 0:
            memo[key] = F(0)
            return memo[key]
        options = [belief_commit(K, attempts), F(0)]
        for i in range(n):
            if i in K:
                continue
            att = list(attempts)
            att[i] += 1
            options.append(-task.cost[i] + solve(K, tuple(att), t - 1))
        if allow_verify and any(attempts[i] for i in range(n) if i not in K):
            unknown = [i for i in range(n) if i not in K]
            exp = F(0)
            for r in range(len(unknown) + 1):
                for comb in combinations(unknown, r):
                    prob = F(1)
                    for i in unknown:
                        done_p = 1 - (1 - q) ** attempts[i]
                        prob *= done_p if i in comb else (1 - done_p)
                    exp += prob * solve(K | set(comb), (0,) * n, t - 1)
            options.append(-verify_cost + exp)
        memo[key] = max(options)
        return memo[key]

    return solve(frozenset(), (0,) * n, H)

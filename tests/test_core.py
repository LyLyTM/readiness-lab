"""Tests for readiness.core -- exact Fraction assertions."""
import random
import unittest
from fractions import Fraction as F

from readiness.core import (
    Task, optimal, evaluate, evaluate_lenient, census, random_task,
    pol_commit_now, pol_prepare_all, pol_myopic,
    pol_count_certificate, pol_bottleneck_certificate,
    pol_noisy_certificate, counterfactual_values, preference_flips,
    bottleneck_effect_estimates, permuted_task, memorised_policy,
    unverified_value, closure,
)


def trap_task():
    return Task([frozenset({i - 1}) if i else frozenset() for i in range(4)],
                [frozenset(range(4))], [F(1, 5)], [F(1, 2)] * 4,
                [F(3, 100)] * 4, horizon=6)


class TestModel(unittest.TestCase):
    def test_commit_prob_route_max(self):
        t = Task([frozenset()] * 3,
                 [frozenset({0}), frozenset({1, 2})],
                 [F(4, 5), F(1)], [F(1, 2), F(1, 5), F(1, 5)],
                 [F(1, 100)] * 3)
        self.assertEqual(t.commit_prob(frozenset()), F(2, 5))
        self.assertEqual(t.commit_prob(frozenset({1, 2})), F(1))
        self.assertEqual(t.commit_prob(frozenset({0})), F(4, 5))

    def test_decoy_factor_one_is_free(self):
        t = Task([frozenset()] * 2, [frozenset({0, 1})], [F(1)],
                 [F(1), F(1, 5)], [F(1, 100)] * 2)
        self.assertEqual(t.bottlenecks(), frozenset({1}))
        self.assertEqual(t.commit_prob(frozenset()), F(1, 5))

    def test_eligibility_respects_dag(self):
        t = trap_task()
        self.assertEqual(t.eligible(frozenset()), [0])
        self.assertEqual(t.eligible(frozenset({0, 1})), [2])
        self.assertEqual(closure(t, {3}), frozenset({0, 1, 2, 3}))

    def test_fail_penalty_in_commit_value(self):
        t = Task([frozenset()], [frozenset({0})], [F(1)], [F(1, 2)],
                 [F(0)], reward=F(1), fail=F(2, 5))
        self.assertEqual(t.commit_value(frozenset()),
                         F(1, 2) - F(1, 2) * F(2, 5))


class TestOptimal(unittest.TestCase):
    def test_myopic_trap_exact(self):
        t = trap_task()
        V, pol = optimal(t)
        self.assertEqual(V[(frozenset(), 6)], F(2, 25))
        self.assertEqual(evaluate(t, pol_myopic(t)), F(1, 80))
        self.assertEqual(evaluate(t, pol_commit_now(t)), F(1, 80))
        self.assertEqual(evaluate(t, pol_prepare_all(t)), F(2, 25))
        self.assertEqual(pol[(frozenset(), 6)], 0)

    def test_optimal_dominates_baselines_census(self):
        for r in census(7, 60):
            for k, v in r.items():
                self.assertGreaterEqual(r['optimal'], v, k)

    def test_horizon_one_never_prepares(self):
        rng = random.Random(1)
        for _ in range(50):
            t = random_task(rng, horizon=1)
            _, pol = optimal(t)
            self.assertIn(pol[(frozenset(), 1)], ('commit', 'abandon'))

    def test_value_monotone_in_horizon(self):
        rng = random.Random(8)
        for _ in range(30):
            t = random_task(rng)
            vals = []
            for H in [1, 2, 3, 5, 8]:
                t.horizon = H
                V, _ = optimal(t)
                vals.append(V[(frozenset(), H)])
            self.assertEqual(vals, sorted(vals))

    def test_expensive_preparation_partial(self):
        # one bottleneck, gain of preparing = 1 - 1/5 = 4/5 exactly;
        # prepare iff cost < 4/5
        for cost, expect_prepare in [(F(3, 4), True), (F(4, 5), False),
                                     (F(9, 10), False)]:
            t = Task([frozenset()], [frozenset({0})], [F(1)], [F(1, 5)],
                     [cost], horizon=3)
            V, pol = optimal(t)
            self.assertEqual(isinstance(pol[(frozenset(), 3)], int),
                             expect_prepare)
            self.assertEqual(V[(frozenset(), 3)],
                             max(F(1, 5), F(1) - cost))


class TestCertificates(unittest.TestCase):
    def test_bottleneck_cert_near_optimal_census(self):
        rows = census(0, 300)
        exact = sum(1 for r in rows
                    if r['bottleneck_cert'] == r['optimal'])
        self.assertGreaterEqual(exact, 295)

    def test_count_cert_decoy_catastrophe(self):
        t = Task([frozenset()] * 5, [frozenset({3, 4})], [F(1)],
                 [F(1)] * 3 + [F(1, 5)] * 2, [F(1, 50)] * 5, horizon=4)
        V, _ = optimal(t)
        self.assertEqual(V[(frozenset(), 4)], F(24, 25))
        self.assertEqual(evaluate(t, pol_bottleneck_certificate(t)),
                         F(24, 25))
        best_count = max(evaluate(t, pol_count_certificate(t, k))
                         for k in range(7))
        self.assertEqual(best_count, F(1, 25))

    def test_noisy_certificate_eps_zero_and_one(self):
        rng = random.Random(2)
        for _ in range(20):
            t = random_task(rng)
            self.assertEqual(
                pol_noisy_certificate(t, F(0)),
                evaluate(t, pol_bottleneck_certificate(t)))
            self.assertEqual(pol_noisy_certificate(t, F(1)),
                             evaluate(t, pol_commit_now(t)))

    def test_noisy_certificate_monotone_in_eps(self):
        rng = random.Random(2)
        tasks = [random_task(rng) for _ in range(30)]
        means = []
        for eps in [F(0), F(1, 10), F(1, 5), F(1, 2)]:
            means.append(sum(pol_noisy_certificate(t, eps) for t in tasks))
        self.assertEqual(means, sorted(means, reverse=True))


class TestMeasurement(unittest.TestCase):
    def test_simpson_sign_reversal_exact(self):
        strata = [(F(1, 2), F(9, 10), F(4, 5), F(1, 10)),
                  (F(1, 2), F(3, 10), F(1, 5), F(9, 10))]
        naive, matched = bottleneck_effect_estimates(strata)
        self.assertEqual(matched, F(1, 10))
        self.assertEqual(naive, F(-19, 50))

    def test_matched_recovers_constant_effect(self):
        rng = random.Random(3)
        for _ in range(100):
            effect = F(rng.randint(1, 3), 10)
            strata = []
            for _ in range(3):
                pm = F(rng.randint(1, 5), 10)
                strata.append((F(1, 3), pm + effect, pm,
                               F(rng.randint(1, 9), 10)))
            _, matched = bottleneck_effect_estimates(strata)
            self.assertEqual(matched, effect)

    def test_share_bounds_rejected(self):
        with self.assertRaises(ValueError):
            bottleneck_effect_estimates([(F(1), F(1, 2), F(1, 4), F(1))])


class TestSignalsAndTransfer(unittest.TestCase):
    def test_preference_flips_bounds(self):
        rng = random.Random(6)
        for _ in range(20):
            t = random_task(rng)
            flips, total = preference_flips(t)
            self.assertTrue(0 <= flips <= total)

    def test_counterfactual_range_ordered(self):
        rng = random.Random(2)
        t = random_task(rng)
        for lo, hi in counterfactual_values(t).values():
            if lo is not None:
                self.assertLessEqual(lo, hi)

    def test_permutation_preserves_optimal_value(self):
        rng = random.Random(4)
        for _ in range(30):
            t = random_task(rng)
            perm = list(range(t.n))
            rng.shuffle(perm)
            V1, _ = optimal(t)
            V2, _ = optimal(permuted_task(t, perm))
            self.assertEqual(V1[(frozenset(), 8)], V2[(frozenset(), 8)])

    def test_memorised_policy_collapses_under_relabelling(self):
        rng = random.Random(4)
        opt = mem = F(0)
        for _ in range(60):
            t = random_task(rng)
            perm = list(range(t.n))
            rng.shuffle(perm)
            t2 = permuted_task(t, perm)
            V, _ = optimal(t2)
            opt += V[(frozenset(), 8)]
            mem += evaluate_lenient(t2, memorised_policy(t))
        self.assertLess(mem, opt / 2)


class TestVerification(unittest.TestCase):
    def task(self):
        return Task([frozenset()] * 3, [frozenset({0, 1, 2})], [F(1)],
                    [F(1, 5)] * 3, [F(1, 50)] * 3, horizon=9)

    def test_q_one_recovers_verified_value(self):
        t = self.task()
        self.assertEqual(unverified_value(t, F(1), F(1, 10), True),
                         F(1) - 3 * F(1, 50))
        self.assertEqual(unverified_value(t, F(1), F(0), False),
                         F(1) - 3 * F(1, 50))

    def test_verification_worth_positive_and_shrinks_in_q(self):
        t = self.task()
        gains = []
        for q in [F(1, 2), F(3, 5), F(4, 5)]:
            gains.append(unverified_value(t, q, F(1, 50), True)
                         - unverified_value(t, q, F(1, 50), False))
        self.assertTrue(all(g > 0 for g in gains))
        self.assertEqual(gains, sorted(gains, reverse=True))

    def test_expensive_verification_not_worth_it(self):
        t = self.task()
        self.assertEqual(unverified_value(t, F(4, 5), F(10), True),
                         unverified_value(t, F(4, 5), F(10), False))


if __name__ == '__main__':
    unittest.main()

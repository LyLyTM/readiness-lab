"""Benchmark tables for readiness-lab.  Run: python3 -m benchmarks.bench

All numbers exact (Fraction); printed as decimals for readability.
Census tasks: n=6 prerequisites, random DAG, 1-2 routes, rational
bottleneck factors/costs (see readiness.core.random_task).
"""
import random
import statistics
from fractions import Fraction as F

from readiness.core import (
    Task, optimal, evaluate, evaluate_lenient, census, random_task,
    pol_commit_now, pol_prepare_all, pol_myopic,
    pol_count_certificate, pol_bottleneck_certificate,
    pol_noisy_certificate, counterfactual_values, preference_flips,
    bottleneck_effect_estimates, permuted_task, memorised_policy,
    unverified_value,
)


def d(v):
    return f"{float(v):.4f}"


def mean(xs):
    return statistics.mean(float(x) for x in xs)


def table1():
    print("== 1. Policy census, 300 random tasks (n=6, H=8) ==")
    rows = census(0, 300)
    for k in rows[0]:
        gap = mean([r['optimal'] - r[k] for r in rows])
        exact = sum(1 for r in rows if r[k] == r['optimal'])
        print(f"  {k:18s} mean {mean([r[k] for r in rows]):.4f}  "
              f"gap {gap:.4f}  optimal in {exact}/300")


def table2():
    print("== 2. Myopic trap: chain of 4 bottlenecks, each factor 1/2, "
          "route p=1/5, cost 3/100 ==")
    t = Task([frozenset({i - 1}) if i else frozenset() for i in range(4)],
             [frozenset(range(4))], [F(1, 5)], [F(1, 2)] * 4,
             [F(3, 100)] * 4, horizon=6)
    V, _ = optimal(t)
    print(f"  commit now {d(evaluate(t, pol_commit_now(t)))}  "
          f"myopic {d(evaluate(t, pol_myopic(t)))}  "
          f"prepare-all {d(evaluate(t, pol_prepare_all(t)))}  "
          f"optimal {d(V[(frozenset(), 6)])}")
    print("  (first preparation alone gains 1/80 < cost 3/100; the bundle "
          "of four is worth 2/25)")


def table3():
    print("== 3. Horizon: optimal first action + policy gaps (200 tasks) ==")
    for H in [1, 2, 3, 4, 6, 8, 12]:
        rng = random.Random(1)
        commit = prep = aban = 0
        rows = []
        for _ in range(200):
            t = random_task(rng, horizon=H)
            V, pol = optimal(t)
            a = pol[(frozenset(), H)]
            commit += a == 'commit'
            prep += isinstance(a, int)
            aban += a == 'abandon'
            rows.append((V[(frozenset(), H)],
                         evaluate(t, pol_myopic(t)),
                         evaluate(t, pol_prepare_all(t))))
        print(f"  H={H:2d} first: commit {commit:3d} prepare {prep:3d} "
              f"abandon {aban:3d} | myopic gap "
              f"{mean([o - m for o, m, _ in rows]):.4f}  prepare-all gap "
              f"{mean([o - p for o, _, p in rows]):.4f}")


def table4():
    print("== 4. Preparation-cost scale: readiness without economics "
          "(150 tasks) ==")
    for scale in [F(1, 4), F(1), F(2), F(4), F(8)]:
        rng = random.Random(3)
        gaps = {'myopic': [], 'prepare_all': [], 'bottleneck_cert': []}
        partial = 0
        for _ in range(150):
            t = random_task(rng)
            t.cost = [c * scale for c in t.cost]
            V, pol = optimal(t)
            o = V[(frozenset(), 8)]
            gaps['myopic'].append(o - evaluate(t, pol_myopic(t)))
            gaps['prepare_all'].append(o - evaluate(t, pol_prepare_all(t)))
            gaps['bottleneck_cert'].append(
                o - evaluate(t, pol_bottleneck_certificate(t)))
            S, tt, prepared = frozenset(), 8, set()
            while isinstance(pol[(S, tt)], int):
                a = pol[(S, tt)]
                prepared.add(a)
                S, tt = S | {a}, tt - 1
            B = t.bottlenecks()
            partial += bool(prepared & B) and not B <= prepared
        print(f"  cost x{float(scale):5.2f} gaps " +
              "  ".join(f"{k} {mean(v):.4f}" for k, v in gaps.items()) +
              f"  | optimal prepares a strict subset in {partial}/150")


def table5():
    print("== 5. Noisy certificate: false-positive 'ready' rate eps "
          "(150 tasks) ==")
    rng = random.Random(2)
    tasks = [random_task(rng) for _ in range(150)]
    for eps in [F(0), F(1, 20), F(1, 10), F(1, 5), F(1, 2), F(1)]:
        print(f"  eps={float(eps):.2f}  mean value "
              f"{mean([pol_noisy_certificate(t, eps) for t in tasks]):.4f}")


def table6():
    print("== 6. Certificate compression: count vs named bottlenecks ==")
    t = Task([frozenset()] * 5, [frozenset({3, 4})], [F(1)],
             [F(1)] * 3 + [F(1, 5)] * 2, [F(1, 50)] * 5, horizon=4)
    V, _ = optimal(t)
    print(f"  decoy task (3 decoys first, 2 bottlenecks, H=4): optimal "
          f"{d(V[(frozenset(), 4)])}  bottleneck-cert "
          f"{d(evaluate(t, pol_bottleneck_certificate(t)))}  "
          f"best count-cert "
          f"{d(max(evaluate(t, pol_count_certificate(t, k)) for k in range(7)))}  "
          f"prepare-all {d(evaluate(t, pol_prepare_all(t)))}")
    rows = census(0, 300)
    print(f"  census: count-cert gap {mean([r['optimal'] - r['count_cert_best'] for r in rows]):.4f} "
          f"(best threshold chosen with hindsight per task)")


def table7():
    print("== 7. Measuring a bottleneck: naive vs matched control ==")
    strata = [(F(1, 2), F(9, 10), F(4, 5), F(1, 10)),
              (F(1, 2), F(3, 10), F(1, 5), F(9, 10))]
    naive, matched = bottleneck_effect_estimates(strata)
    print(f"  constructed strata: naive {d(naive)}  matched {d(matched)} "
          f"(true effect +1/10 in both strata)")
    rng = random.Random(2)
    rev = tot = 0
    for _ in range(4000):
        st = []
        for _ in range(2):
            pm = F(rng.randint(1, 7), 10)
            st.append((F(1, 2), pm + F(rng.randint(1, 3), 10), pm,
                       F(rng.randint(1, 9), 10)))
        naive, matched = bottleneck_effect_estimates(st)
        tot += 1
        rev += naive < 0 < matched
    print(f"  census: naive estimator has the wrong sign in {rev}/{tot} "
          f"two-stratum configurations")


def table8():
    print("== 8. Teacher signal density: certificate-bit preference flips ==")
    rng = random.Random(6)
    rates, per_episode = [], []
    for _ in range(80):
        t = random_task(rng)
        flips, total = preference_flips(t)
        rates.append(F(flips, total) if total else F(0))
        V, pol = optimal(t)
        S, tt, cnt = frozenset(), 8, 0
        while True:
            cnt += sum(1 for i in t.eligible(S)
                       if pol[(S, 8)] != pol[(S | {i}, 8)])
            a = pol[(S, tt)]
            if isinstance(a, int):
                S, tt = S | {a}, tt - 1
            else:
                break
        per_episode.append(cnt)
    print(f"  flipping one certificate bit changes the optimal action in "
          f"{mean(rates):.4f} of (state, node) pairs")
    print(f"  flip signals along an optimal episode: mean "
          f"{statistics.mean(per_episode):.2f}, max {max(per_episode)} "
          f"(outcome-only supervision: 1 bit per episode)")


def table9():
    print("== 9. Transfer to unseen structure: node relabelling (120 tasks) ==")
    rng = random.Random(4)
    opt, mem, cert = [], [], []
    for _ in range(120):
        t = random_task(rng)
        perm = list(range(t.n))
        rng.shuffle(perm)
        t2 = permuted_task(t, perm)
        V, _ = optimal(t2)
        opt.append(V[(frozenset(), 8)])
        mem.append(evaluate_lenient(t2, memorised_policy(t)))
        cert.append(evaluate(t2, pol_bottleneck_certificate(t2)))
    print(f"  optimal {mean(opt):.4f}  memorised state->action "
          f"{mean(mem):.4f}  bottleneck certificate {mean(cert):.4f}")


def table10():
    print("== 10. Value of verification: unverified preparation "
          "(3 bottlenecks factor 1/5, cost 1/50, H=9) ==")
    t = Task([frozenset()] * 3, [frozenset({0, 1, 2})], [F(1)],
             [F(1, 5)] * 3, [F(1, 50)] * 3, horizon=9)
    for q in [F(1, 2), F(3, 5), F(4, 5), F(1)]:
        blind = unverified_value(t, q, F(0), allow_verify=False)
        cells = []
        for vc in [F(0), F(1, 50), F(1, 10)]:
            cells.append(f"verify@{float(vc):.2f} "
                         f"{d(unverified_value(t, q, vc, True))}")
        print(f"  q={float(q):.2f}  blind {d(blind)}  " + "  ".join(cells))


if __name__ == '__main__':
    for fn in [table1, table2, table3, table4, table5,
               table6, table7, table8, table9, table10]:
        fn()

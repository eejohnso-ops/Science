#!/usr/bin/env python3
"""Author-side probe suite for the planted-anomaly goal (not part of the
loop): measures average precision of naive/hand detectors on the hidden
split so the pass bar can be set in the reachable band (same discipline as
scripts/probe_reference*.py for pulsar-rank).

Run: python3 scripts/probe_anomaly.py [detector-name ...]
"""
import math
import statistics
import sys

sys.path.insert(0, "goals/planted-anomaly/checks")
import verify  # noqa: E402


def med(xs):
    s = sorted(xs)
    return s[len(s) // 2]


def ap(order):
    return verify.average_precision(order, Y)


def score_maxz(c):
    t, m, e = c
    mu = med(m)
    return max(abs(m[j] - mu) / max(e[j], 1e-4) for j in range(len(m)))


def score_mad(c):
    t, m, e = c
    mu = med(m)
    return med([abs(x - mu) for x in m])


def score_range(c):
    return max(c[1]) - min(c[1])


def score_std(c):
    return statistics.pstdev(c[1])


def score_skew(c):
    m = c[1]
    mu = sum(m) / len(m)
    sd = statistics.pstdev(m) or 1e-9
    return sum((x - mu) ** 3 for x in m) / len(m) / sd ** 3


def score_stetson(c):
    t, m, e = c
    mu = sum(m) / len(m)
    zs = [(x - mu) / err for x, err in zip(m, e)]
    n = len(zs)
    p = [zs[i] * zs[i + 1] for i in range(n - 1)]
    return (n / (n - 1)) ** 0.5 * med([math.copysign(abs(x) ** 0.5, x) for x in p])


def score_abbe(c):
    m = c[1]
    num = sum((m[i + 1] - m[i]) ** 2 for i in range(len(m) - 1))
    mu = sum(m) / len(m)
    den = 2 * sum((x - mu) ** 2 for x in m)
    return num / den if den > 0 else 1.0


def score_step(c):
    """max |mag step| across all split points, combined-mag-err normalized."""
    t, m, e = c
    n = len(m)
    cs = [0.0] * (n + 1)
    vs = [0.0] * (n + 1)
    for i in range(n):
        cs[i + 1] = cs[i] + m[i]
        vs[i + 1] = vs[i] + e[i] ** 2
    best = 0.0
    for k in range(3, n - 2):
        a = cs[k] / k
        b = (cs[n] - cs[k]) / (n - k)
        sd = math.sqrt(vs[k] / k + (vs[n] - vs[k]) / (n - k))
        best = max(best, abs(a - b) / max(sd, 1e-4))
    return best


def score_spike(c):
    """max 1..3-epoch mag spike vs local baseline, err-normalized."""
    t, m, e = c
    n = len(m)
    best = 0.0
    for w in (1, 2, 3):
        for i in range(max(1, w), n - max(1, w)):
            left = m[i - w:i]
            right = m[i + 1:i + 1 + w]
            base = (sum(left) / len(left) + sum(right) / len(right)) / 2
            win = sum(m[i - w + 1:i + 1]) / w
            sd = med(e) * math.sqrt(w)
            best = max(best, abs(win - base) / max(sd, 1e-4))
    return best


def score_fold(c):
    """binned phase-fold box-dip significance over trial periods."""
    t, m, e = c
    span = t[-1] - t[0]
    r = [10 ** (-0.4 * x) for x in m]
    mu = med(r)
    best = 0.0
    p = 1.5
    while p <= 20.0:
        nb = max(5, int(span / p * 3))
        nb = min(nb, 15)
        sums = [0.0] * nb
        cnt = [0] * nb
        for j in range(len(t)):
            b = int((t[j] % p) / p * nb) % nb
            sums[b] += r[j]
            cnt[b] += 1
        for b in range(nb):
            if cnt[b] >= 2:
                d = (mu - sums[b] / cnt[b]) / mu
                sd = med(e) / math.sqrt(cnt[b])
                best = max(best, d / max(sd, 1e-4))
        p *= 1.15
    return best


DETECTORS = {
    "maxz": score_maxz,
    "mad": score_mad,
    "range": score_range,
    "std": score_std,
    "skew": score_skew,
    "stetson": score_stetson,
    "abbe": score_abbe,
    "step": score_step,
    "spike": score_spike,
    "fold": score_fold,
}

if __name__ == "__main__":
    train, TEST, Y = verify.load_split()
    globals()["TEST"] = TEST
    globals()["Y"] = Y
    names = sys.argv[1:] or sorted(DETECTORS)
    for name in names:
        fn = DETECTORS[name]
        vals = [fn(c) for c in TEST]
        for d, label in ((-1, ""), (1, "-rev")):
            order = sorted(range(len(TEST)), key=lambda i: d * vals[i])
            print(f"{name + label:10s} AP {ap(order):.4f}")

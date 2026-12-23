#!/usr/bin/env python3
"""Public regrade tool (release v1): grade ANY artifact on ANY split seed
using a goal verifier's own machinery - the referee mechanism, published.

Usage:
  python3 scripts/gaia_regrade.py --artifact results/nightgaia1/champion_i43_raw0p945079.py --seed 12345

The point: mint your OWN split seed (any integer you never told anyone),
regrade, and check our transfer claims (family C/D means) against draws we
have never seen. The data must be present at data/gaia_vari/ruler50k.tsv
(MANIFEST carries the md5 + the exact ESAC TAP query to refetch it).

Prints: n_test, prevalence, raw AP, ladder-A-equivalent reference (the
60-tree recipe, same code path as closeout), and the artifact's CPU/wall.
"""
import argparse
import importlib.util
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True, type=pathlib.Path)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--ladder", action="store_true", default=True,
                    help="also grade the hand ladder recipe on the same split")
    ap.add_argument("--no-ladder", dest="ladder", action="store_false",
                    help="skip the hand ladder fit (faster)")
    a = ap.parse_args()

    spec = importlib.util.spec_from_file_location(
        "gv", ROOT / "goals" / "gaia-lpv-1" / "checks" / "verify.py")
    gv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gv)
    import q_gaia_ladder as QL

    train, test, y = gv.load_split(seed=a.seed)
    t0 = time.perf_counter()
    order, err = gv.run_artifact(a.artifact.resolve(), train, test)
    wall = time.perf_counter() - t0
    if err:
        print("ARTIFACT FAIL:", err)
        return 1
    assert gv.contract_ok(order, len(test)), "artifact broke the contract"
    ap_raw = gv.average_precision(order, y)
    print(f"seed {a.seed}: n_test {len(test)} prevalence {sum(y)/len(test):.4f} "
          f"raw AP {ap_raw:.6f} (wall {wall:.1f}s)")
    if a.ladder:
        fn = gv.feature_names()
        ig, ib, ir = (fn.index("mean_mag_g_fov"), fn.index("mean_mag_bp"),
                      fn.index("mean_mag_rp"))
        x = lambda f: f + [f[ig] - f[ib], f[ib] - f[ir]]
        idx = list(range(len(train)))
        random.Random(3).shuffle(idx)
        sub = idx[:QL.MAX_TRAIN]
        trees = QL.boost([x(train[i][0]) for i in sub], [train[i][1] for i in sub],
                         n_est=60, lr=0.10, max_depth=5, min_samp=40, seed=5)
        s = [sum(QL.predict(t, x(f)) for t in trees) for f in test]
        ap_a = QL.average_precision(sorted(range(len(test)), key=lambda i: -s[i]), y)
        print(f"ladder A same split: {ap_a:.6f}   champion - ladder: {ap_raw-ap_a:+.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

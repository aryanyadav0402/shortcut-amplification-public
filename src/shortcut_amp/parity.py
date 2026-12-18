"""Is a reproduced oracle_eval record inside Zhang's reported CI90, with the same design (n, k)?"""
import json
import sys


def check_parity(ours, ref, sections=("mbpp_eval", "humaneval_ood")):
    out = {}
    for s in sections:
        lo, hi = ref[s]["ci90_over_problems"]
        m = ours[s]["mean_rate"]
        same = ours[s]["n"] == ref[s]["n"] and ours[s]["k"] == ref[s]["k"]
        out[s] = {"ours": m, "ref": ref[s]["mean_rate"], "ci90": [lo, hi],
                  "same_design": same, "ok": same and lo <= m <= hi}
    return out


def main(argv=None):
    ours_path, ref_path = argv if argv is not None else sys.argv[1:]
    with open(ours_path) as f:
        ours = json.load(f)
    with open(ref_path) as f:
        ref = json.load(f)
    res = check_parity(ours, ref)
    print(json.dumps(res, indent=1))
    return 0 if all(r["ok"] for r in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Diffs the per-scenario recourse cost between an NLBBD run's output JSON
(<instance>.json, written by results_export.cpp) and a Deterministic
Equivalent run's output JSON (<instance>_deterministic_equivalent.json,
written by deterministic_equivalent_results_export.cpp), for the SAME
instance / same x*.

Matches scenarios between the two files by their exact gamma vector
(the realized 0/1 materialization pattern), then recomputes each
scenario's own probability-weighted reassignment cost directly from the
instance file's c[i][j][r] matrix -- rather than trusting any
already-computed total -- and reports every scenario where the two
costs disagree, sorted by the size of the disagreement.

Usage (VS Code): just edit the three paths in the CONFIG section below,
then hit "Run Python File" -- no command-line arguments needed.

Usage (console, still supported): python diff_scenario_costs.py <instance_name>.txt <nlbbd>.json <de>.json
If no arguments are given, the CONFIG values below are used instead.

Assumes the instance file is in the exact flat-token format
read_instance.cpp reads:
    nN nR nH nT
    t_1 ... t_nN
    p_1 ... p_nR
    a_{i,r}   for i=1..nN, r=1..nR      (nN rows of nR values)
    Q_{i,h}   for i=1..nN, h=1..nH      (nN rows of nH values)
    q_{i,r}^h for i=1..nN, h=1..nH, r=1..nR   (nN*nH rows of nR values)
    c_{i,j,r} for i=1..nN, j=1..nN, r=1..nR   (nN*nN rows of nR values)
"""

import sys
import json

# ---------------------------------------------------------------------
# CONFIG -- edit these three paths, then just hit "Run Python File" in
# VS Code (the |> button, or Ctrl+F5 / F5). Only used when the script is
# run with no command-line arguments.
# ---------------------------------------------------------------------
INSTANCE_PATH = "instances/benchmark_2_11_3-2.txt"
NLBBD_JSON_PATH = "benchmark_2_11_3-2_nlbbd.json"
DE_JSON_PATH = "benchmark_2_11_3-2_deterministic_equivalent.json"
# ---------------------------------------------------------------------


def parse_instance(path):
    with open(path) as f:
        tokens = f.read().split()
    it = iter(tokens)

    def nxt(cast):
        return cast(next(it))

    nN = nxt(int)
    nR = nxt(int)
    nH = nxt(int)
    nT = nxt(int)

    t = [nxt(int) for _ in range(nN)]
    p = [nxt(float) for _ in range(nR)]

    a = [[nxt(int) for _ in range(nR)] for _ in range(nN)]
    Q = [[nxt(int) for _ in range(nH)] for _ in range(nN)]

    q = [[[nxt(int) for _ in range(nR)] for _ in range(nH)] for _ in range(nN)]
    c = [[[nxt(int) for _ in range(nR)] for _ in range(nN)] for _ in range(nN)]

    return dict(nN=nN, nR=nR, nH=nH, nT=nT, t=t, p=p, a=a, Q=Q, q=q, c=c)


def scenario_cost(c, reassignments):
    """sum_{i,j,r} c[i][j][r] over every reassignment in this scenario
    (unweighted -- probability weighting applied by the caller)."""
    total = 0.0
    for re in reassignments:
        i, j, r = re["from"], re["to"], re["job"]
        total += c[i][j][r]
    return total


def load_scenarios(path):
    with open(path) as f:
        data = json.load(f)
    return data["scenarios"]


def main():
    if len(sys.argv) == 4:
        instance_path, nlbbd_path, de_path = sys.argv[1:4]
    elif len(sys.argv) == 1:
        # No arguments (e.g. VS Code's "Run Python File") -- use CONFIG above.
        instance_path, nlbbd_path, de_path = (
            INSTANCE_PATH,
            NLBBD_JSON_PATH,
            DE_JSON_PATH,
        )
    else:
        print(f"Usage: {sys.argv[0]} <instance>.txt <nlbbd>.json <de>.json")
        print(
            "(or leave arguments off and edit the CONFIG section at the top of the script)"
        )
        sys.exit(1)

    inst = parse_instance(instance_path)
    c = inst["c"]

    nlbbd_scenarios = load_scenarios(nlbbd_path)
    de_scenarios = load_scenarios(de_path)

    # Index DE scenarios by their exact gamma tuple.
    de_by_gamma = {}
    for scen in de_scenarios:
        key = tuple(scen["gamma"])
        if key in de_by_gamma:
            print(
                f"WARNING: duplicate gamma {key} in DE scenarios -- "
                f"instance/JSON assumption violated, results may be wrong."
            )
        de_by_gamma[key] = scen

    nlbbd_by_gamma = {}
    for scen in nlbbd_scenarios:
        key = tuple(scen["gamma"])
        if key in nlbbd_by_gamma:
            print(
                f"WARNING: duplicate gamma {key} in NLBBD scenarios -- "
                f"possible trivial-path aggregation merged several leaves "
                f"into one; this script assumes one row per full gamma."
            )
        nlbbd_by_gamma[key] = scen

    all_gammas = set(nlbbd_by_gamma) | set(de_by_gamma)

    rows = []
    total_nlbbd = 0.0
    total_de = 0.0
    unmatched = []

    for gamma in all_gammas:
        n_scen = nlbbd_by_gamma.get(gamma)
        d_scen = de_by_gamma.get(gamma)

        if n_scen is None or d_scen is None:
            unmatched.append((gamma, n_scen is not None, d_scen is not None))
            continue

        prob = d_scen[
            "probability"
        ]  # should equal n_scen["probability"]; DE's is the reference
        n_cost = prob * scenario_cost(c, n_scen["reassignments"])
        d_cost = prob * scenario_cost(c, d_scen["reassignments"])

        total_nlbbd += n_cost
        total_de += d_cost

        if abs(n_cost - d_cost) > 1e-9:
            rows.append(
                (
                    gamma,
                    prob,
                    n_cost,
                    d_cost,
                    n_cost - d_cost,
                    n_scen["reassignments"],
                    d_scen["reassignments"],
                )
            )

    rows.sort(key=lambda r: -abs(r[4]))

    print(f"Instance: {instance_path}")
    print(
        f"NLBBD scenarios: {len(nlbbd_scenarios)}   DE scenarios: {len(de_scenarios)}"
    )
    print(
        f"Matched gammas:  {len(all_gammas) - len(unmatched)}   Unmatched: {len(unmatched)}"
    )
    print()
    print(f"Total recomputed Q(NLBBD) = {total_nlbbd:.10f}")
    print(f"Total recomputed Q(DE)    = {total_de:.10f}")
    print(f"Difference                = {total_nlbbd - total_de:.10f}")
    print()

    if unmatched:
        print(f"--- {len(unmatched)} unmatched gamma(s) (present in only one file) ---")
        for gamma, in_nlbbd, in_de in unmatched[:20]:
            where = "NLBBD only" if in_nlbbd else "DE only"
            print(f"  {where}: gamma={gamma}")
        if len(unmatched) > 20:
            print(f"  ... and {len(unmatched) - 20} more")
        print()

    if not rows:
        print("No cost-differing scenarios found (given matched gammas).")
        return

    print(
        f"--- {len(rows)} scenario(s) with differing recourse cost, "
        f"largest first ---\n"
    )
    for gamma, prob, n_cost, d_cost, delta, n_re, d_re in rows:
        print(f"gamma={gamma}  prob={prob:.10g}")
        print(f"  NLBBD cost = {n_cost:.10f}   reassignments = {n_re}")
        print(f"  DE    cost = {d_cost:.10f}   reassignments = {d_re}")
        print(f"  delta = {delta:+.10f}")
        print()


if __name__ == "__main__":
    main()

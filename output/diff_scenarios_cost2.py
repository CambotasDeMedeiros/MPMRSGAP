#!/usr/bin/env python3
"""
Extends diff_scenario_costs.py: for every scenario, reconstructs each
agent's ACTUAL resource usage under NLBBD's own w and under DE's own w
(using the real x* read from the JSON files, and the real q/Q from the
instance file), and flags any (scenario, agent, resource) where a
model's reported-feasible w actually EXCEEDS that agent's capacity --
i.e. a genuine capacity-constraint bug, found directly rather than
inferred from cost deltas.

Also reprints the cost diff from diff_scenario_costs.py for convenience.

Usage (VS Code): edit the CONFIG section below, then "Run Python File".
Usage (console): python check_capacity_and_costs.py <instance>.txt <nlbbd>.json <de>.json
"""

import sys
import json

EPS = 1e-6

# ---------------------------------------------------------------------
# CONFIG -- edit these three paths, then just hit "Run Python File" in
# VS Code. Only used when the script is run with no command-line args.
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


def load_json(path):
    with open(path) as f:
        return json.load(f)


def get_assignment(data):
    """Handles the two different key names used by the two exporters
    (results_export.cpp writes 'MPMRSGAP assignment'; deterministic_
    equivalent_results_export.cpp writes 'assignment')."""
    for key in ("MPMRSGAP assignment", "assignment"):
        if key in data:
            return data[key]
    raise KeyError(
        "Could not find an assignment block (tried 'MPMRSGAP assignment' and 'assignment')"
    )


def owner_of_from_assignment(nR, assignment):
    owner = [None] * nR
    for entry in assignment:
        owner[entry["job"]] = entry["agent"]
    return owner


def scenario_cost(c, reassignments):
    total = 0.0
    for re in reassignments:
        i, j, r = re["from"], re["to"], re["job"]
        total += c[i][j][r]
    return total


def check_capacity(inst, owner, scenarios, label):
    """For every scenario and agent, reconstructs realized usage under
    this scenario's own w and checks it against Q. Returns a list of
    violation dicts."""
    nN, nH = inst["nN"], inst["nH"]
    Q = inst["Q"]
    q = inst["q"]

    violations = []
    for scen_idx, scen in enumerate(scenarios):
        gamma = scen["gamma"]
        reassigns = scen["reassignments"]

        shipped_out = (
            set()
        )  # (agent_from, job) -- jobs this scenario's w ships OUT of their owner
        inbound = {i: [] for i in range(nN)}  # agent -> jobs shipped INTO it
        for re in reassigns:
            shipped_out.add((re["from"], re["job"]))
            inbound[re["to"]].append(re["job"])

        for i in range(nN):
            usage = [0.0] * nH
            # kept: materialized, owned by i, NOT shipped out of i
            for r in range(inst["nR"]):
                if owner[r] == i and gamma[r] == 1 and (i, r) not in shipped_out:
                    for h in range(nH):
                        usage[h] += q[i][h][r]
            # inbound: shipped INTO i by this scenario's own w
            for r in inbound[i]:
                for h in range(nH):
                    usage[h] += q[i][h][r]

            for h in range(nH):
                if usage[h] > Q[i][h] + EPS:
                    violations.append(
                        dict(
                            label=label,
                            scenario_index=scen_idx,
                            gamma=gamma,
                            agent=i,
                            resource=h,
                            usage=usage[h],
                            capacity=Q[i][h],
                            reassignments=reassigns,
                        )
                    )
    return violations


def main():
    if len(sys.argv) == 4:
        instance_path, nlbbd_path, de_path = sys.argv[1:4]
    elif len(sys.argv) == 1:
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
    nlbbd_data = load_json(nlbbd_path)
    de_data = load_json(de_path)

    nlbbd_assignment = get_assignment(nlbbd_data)
    de_assignment = get_assignment(de_data)
    nlbbd_owner = owner_of_from_assignment(inst["nR"], nlbbd_assignment)
    de_owner = owner_of_from_assignment(inst["nR"], de_assignment)

    if nlbbd_owner != de_owner:
        print(
            "WARNING: NLBBD's and DE's assignments (x*) differ! The rest of this "
            "check assumes they're identical -- results below may not be meaningful."
        )
        print(f"  NLBBD owner_of = {nlbbd_owner}")
        print(f"  DE    owner_of = {de_owner}")
        print()
    owner = nlbbd_owner
    print(f"job -> owning agent: {owner}")
    print()

    nlbbd_scenarios = nlbbd_data["scenarios"]
    de_scenarios = de_data["scenarios"]

    # --- Capacity check: does EITHER model's own reported w violate
    # that scenario's own agent capacity? ---
    nlbbd_violations = check_capacity(inst, owner, nlbbd_scenarios, "NLBBD")
    de_violations = check_capacity(inst, owner, de_scenarios, "DE")

    print(f"=== Capacity check ===")
    print(
        f"NLBBD: {len(nlbbd_violations)} violation(s) found across {len(nlbbd_scenarios)} scenarios"
    )
    print(
        f"DE:    {len(de_violations)} violation(s) found across {len(de_scenarios)} scenarios"
    )
    print()

    for v in nlbbd_violations[:30]:
        print(
            f"[{v['label']} VIOLATION] scenario#{v['scenario_index']} gamma={v['gamma']}"
        )
        print(
            f"  agent {v['agent']}, resource {v['resource']}: "
            f"usage={v['usage']} > capacity={v['capacity']}"
        )
        print(f"  reassignments = {v['reassignments']}")
        print()
    if len(nlbbd_violations) > 30:
        print(f"... and {len(nlbbd_violations) - 30} more NLBBD violations")
    for v in de_violations[:10]:
        print(
            f"[{v['label']} VIOLATION -- unexpected, DE should always be feasible] "
            f"scenario#{v['scenario_index']} gamma={v['gamma']}"
        )
        print(
            f"  agent {v['agent']}, resource {v['resource']}: "
            f"usage={v['usage']} > capacity={v['capacity']}"
        )
        print()

    # --- Cost diff (same as diff_scenario_costs.py) ---
    c = inst["c"]
    de_by_gamma = {tuple(s["gamma"]): s for s in de_scenarios}
    nlbbd_by_gamma = {tuple(s["gamma"]): s for s in nlbbd_scenarios}
    all_gammas = set(nlbbd_by_gamma) | set(de_by_gamma)

    total_nlbbd = 0.0
    total_de = 0.0
    diffs = []
    for gamma in all_gammas:
        n_scen = nlbbd_by_gamma.get(gamma)
        d_scen = de_by_gamma.get(gamma)
        if n_scen is None or d_scen is None:
            continue
        prob = d_scen["probability"]
        n_cost = prob * scenario_cost(c, n_scen["reassignments"])
        d_cost = prob * scenario_cost(c, d_scen["reassignments"])
        total_nlbbd += n_cost
        total_de += d_cost
        if abs(n_cost - d_cost) > 1e-9:
            diffs.append((gamma, n_cost, d_cost))

    print(f"=== Cost summary ===")
    print(f"Total recomputed Q(NLBBD) = {total_nlbbd:.10f}")
    print(f"Total recomputed Q(DE)    = {total_de:.10f}")
    print(f"Difference                = {total_nlbbd - total_de:.10f}")
    print(f"Scenarios with differing cost: {len(diffs)}")
    print()

    diffs.sort(key=lambda d: -abs(d[1] - d[2]))
    print("--- Full detail of every differing scenario ---")
    for gamma, n_cost, d_cost in diffs:
        n_re = nlbbd_by_gamma[gamma]["reassignments"]
        d_re = de_by_gamma[gamma]["reassignments"]
        print(f"gamma={gamma}")
        print(f"  NLBBD cost={n_cost:.10f}  reassignments={n_re}")
        print(f"  DE    cost={d_cost:.10f}  reassignments={d_re}")
        print(f"  delta={n_cost - d_cost:+.10f}")
        print()

    # --- Non-anticipativity self-consistency check ------------------
    # Group scenarios by the "information partition" relevant to agent
    # 0's own reassignment decisions: the realized materialization of
    # every job AGENT 0 OWNS (agent 0 "knows" its own jobs' outcomes
    # immediately; it must NOT know anything about jobs it doesn't own
    # -- see deterministic_equivalent.h's known_i() derivation). Within
    # one partition, a model's own chosen w for each of agent 0's own
    # jobs must be IDENTICAL across every scenario in that partition --
    # if it isn't, that's a hard non-anticipativity violation in that
    # model's own reported output.
    agent0_jobs = sorted(r for r in range(inst["nR"]) if owner[r] == 0)

    def partition_key(gamma):
        return tuple(gamma[r] for r in agent0_jobs)

    def check_self_consistency(scenarios, label):
        by_partition = {}
        for scen in scenarios:
            key = partition_key(scen["gamma"])
            # Normalize this scenario's own reassignment decisions to a
            # hashable, comparable form (job, from, to) -- ignore any
            # extra fields like "type".
            decision = tuple(
                sorted((r["job"], r["from"], r["to"]) for r in scen["reassignments"])
            )
            by_partition.setdefault(key, set()).add(decision)

        inconsistent = {k: v for k, v in by_partition.items() if len(v) > 1}
        print(
            f"[{label}] {len(by_partition)} distinct agent-0 partitions found; "
            f"{len(inconsistent)} are INTERNALLY INCONSISTENT (same partition, different w)."
        )
        for key, decisions in list(inconsistent.items())[:10]:
            print(
                f"  partition (agent0 jobs {agent0_jobs} = {key}) has {len(decisions)} distinct decisions:"
            )
            for d in decisions:
                print(f"    {list(d)}")
        return inconsistent

    print("=== Non-anticipativity self-consistency check (per model) ===")
    check_self_consistency(nlbbd_scenarios, "NLBBD")
    check_self_consistency(de_scenarios, "DE")


if __name__ == "__main__":
    main()

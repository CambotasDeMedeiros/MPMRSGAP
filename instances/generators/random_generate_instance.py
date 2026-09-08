#!/usr/bin/env python3
"""
generate_instance.py
=====================

Generator for GAP-U instances: a Generalized Assignment Problem with

  - job availability Uncertainty  (probability p_r that job r materializes)
  - multiple Resource types       (h = 1..nH, capacity/consumption per type)
  - multiple periods              (agent i becomes available from period t_i)
  - reassignment costs            (cost c_{ijr} of moving job r from agent i
                                    to agent j, e.g. once uncertainty resolves
                                    and a re-assignment is needed)

The output file is a flat, whitespace/newline-separated stream of numbers,
in the spirit of Beasley's OR-Library GAP files: layout (line breaks) is
only for human readability, it carries no meaning. A reader must simply
pull tokens off the stream in the order below.

------------------------------------------------------------------------
FILE FORMAT (token order)
------------------------------------------------------------------------

nN nR nH nT
    nN : number of agents   (i, j = 1..nN)
    nR : number of jobs     (r = 1..nR)
    nH : number of resource types (h = 1..nH)
    nT : number of periods (horizon is periods 1..nT)

t_1 ... t_nN
    starting period of each agent, t_i in {1, ..., nT}

p_1 ... p_nR
    probability that job r materializes, p_r in (0, 1]

a_{1,1} ... a_{1,nR}
...
a_{nN,1} ... a_{nN,nR}
    revenue matrix a_{ir}: revenue obtained if job r is assigned to agent i
    (nN rows, nR values per row)

Q_{1,1} ... Q_{1,nH}
...
Q_{nN,1} ... Q_{nN,nH}
    capacity matrix Q_i^h: units of resource h available at agent i
    (nN rows, nH values per row)

# consumption q_{ir}^h, laid out as nN*nH rows of nR values:
for i = 1..nN:
    for h = 1..nH:
        q_{i,1}^h ... q_{i,nR}^h
    consumption of resource h by job r if assigned to agent i

# reassignment cost c_{ijr}, laid out as nN*nN rows of nR values:
for i = 1..nN:
    for j = 1..nN:
        c_{i,j,1} ... c_{i,j,nR}
    cost of reassigning job r (currently at agent i) to agent j;
    by convention c_{i,i,r} = 0 (no cost to keep the job where it is)

------------------------------------------------------------------------

Usage:
    python3 generate_instance.py --nN 3 --nR 10 --nH 2 --nT 3 \
            --seed 1 --out mpmrsgap.txt
"""

import argparse
import random


def parse_args():
    ap = argparse.ArgumentParser(description="Generate a GAP-U instance file.")
    ap.add_argument("--nN", type=int, default=5, help="number of agents")
    ap.add_argument("--nR", type=int, default=20, help="number of jobs")
    ap.add_argument("--nH", type=int, default=2, help="number of resource types")
    ap.add_argument("--nT", type=int, default=4, help="number of periods")

    ap.add_argument("--a-low", type=int, default=1, help="min revenue a_ir")
    ap.add_argument("--a-high", type=int, default=100, help="max revenue a_ir")

    ap.add_argument(
        "--cost-low", type=int, default=1, help="min reassignment cost c_ijr (i != j)"
    )
    ap.add_argument(
        "--cost-high", type=int, default=50, help="max reassignment cost c_ijr (i != j)"
    )

    ap.add_argument("--cap-low", type=int, default=50, help="min capacity Q_i^h")
    ap.add_argument("--cap-high", type=int, default=100, help="max capacity Q_i^h")

    ap.add_argument("--cons-low", type=int, default=1, help="min consumption q_ir^h")
    ap.add_argument("--cons-high", type=int, default=20, help="max consumption q_ir^h")

    ap.add_argument("--p-low", type=float, default=0.5, help="min probability p_r")
    ap.add_argument("--p-high", type=float, default=1.0, help="max probability p_r")

    ap.add_argument("--seed", type=int, default=0, help="random seed")
    ap.add_argument(
        "--out", type=str, default="gapu_instance.txt", help="output file path"
    )
    return ap.parse_args()


def write_rows(f, rows):
    """Write a list of lists of numbers, one row per line, space separated."""
    for row in rows:
        f.write(" ".join(str(v) for v in row) + "\n")


def main():
    args = parse_args()
    random.seed(args.seed)

    nN, nR, nH, nT = 3, 5, 2, 3

    # starting period of each agent
    t = [random.randint(1, nT) for _ in range(nN)]

    # probability job r materializes
    p = [round(random.uniform(args.p_low, args.p_high), 2) for _ in range(nR)]

    # revenue a_{ir}
    a = [
        [random.randint(args.a_low, args.a_high) for _ in range(nR)] for _ in range(nN)
    ]

    # capacity Q_i^h
    Q = [
        [random.randint(args.cap_low, args.cap_high) for _ in range(nH)]
        for _ in range(nN)
    ]

    # consumption q_{ir}^h : q[i][h][r]
    q = [
        [
            [random.randint(args.cons_low, args.cons_high) for _ in range(nR)]
            for _ in range(nH)
        ]
        for _ in range(nN)
    ]

    # reassignment cost c_{ijr} : c[i][j][r], zero on the diagonal i == j
    c = [
        [
            [
                0 if i == j else random.randint(args.cost_low, args.cost_high)
                for _ in range(nR)
            ]
            for j in range(nN)
        ]
        for i in range(nN)
    ]

    with open(args.out, "w") as f:
        f.write(f"{nN} {nR} {nH} {nT}\n")
        f.write("\n")

        f.write(" ".join(str(v) for v in t) + "\n")
        f.write("\n")

        f.write(" ".join(str(v) for v in p) + "\n")
        f.write("\n")

        write_rows(f, a)
        f.write("\n")

        write_rows(f, Q)
        f.write("\n")

        for i in range(nN):
            write_rows(f, q[i])
        f.write("\n")

        for i in range(nN):
            write_rows(f, c[i])

    print(f"  nN={nN}  nR={nR}  nH={nH}  nT={nT}")


if __name__ == "__main__":
    main()

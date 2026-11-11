from pathlib import Path
from datetime import datetime as dt
from random import random
import numpy as np
import gurobipy as gp
from gurobipy import GRB


def _assign_periods(nN: int, nT: int) -> list[int]:
    """
    Build t_i (agent i's starting period), i = 1..nN, satisfying the
    project's core assumption:

        "The agents must be sorted, in the instance file, in a
        non-decreasing order of starting period."  (see main.cpp)

    Agents are spread over periods 1..nT as evenly as possible, with any
    remainder going to the earliest periods, e.g. nN=7, nT=3 ->
    counts [3, 2, 2] -> t = [1,1,1, 2,2, 3,3].

    Requires nN >= nT so that EVERY period 1..nT gets at least one
    agent. This matters in particular for period nT: MasterProblem::build()
    only adds a hard capacity constraint when the last period has agents
    (a warning is printed, and the model is under-constrained, if it has
    none), and read_instance/scenario_tree/etc. all assume nT is the
    true number of periods actually populated with agents.
    """
    if nT <= 0:
        raise ValueError(f"nT must be >= 1 (got {nT}).")
    if nN < nT:
        raise ValueError(
            f"nN ({nN}) must be >= nT ({nT}) so every period from 1..nT "
            "has at least one agent -- an instance with an empty period "
            "(and especially an empty LAST period) is under-constrained; "
            "see MasterProblem::build()'s own warning for that case."
        )

    base, remainder = divmod(nN, nT)
    # First `remainder` periods get one extra agent each.
    counts = [base + 1 if p < remainder else base for p in range(nT)]

    t: list[int] = []
    for period in range(1, nT + 1):
        t.extend([period] * counts[period - 1])
    return t


def create_instances(
    nN: int,
    nT: int,
    nR: int,
    nH: int,
    probs: str,
    total: int,
    inst_type: str = "B",
    seed: int = None,
):
    """
    Generate multiple MPMRSGAP instance files.

    Output format is a flat whitespace-separated token stream:

        nN nR nH nT
        t_1 ... t_nN
        p_1 ... p_nR
        a_{i,r}                 for i=1..nN, r=1..nR
        Q_{i,h}                 for i=1..nN, h=1..nH
        q_{i,r}^h               for i=1..nN, h=1..nH, r=1..nR
        c_{i,j,r}               for i=1..nN, j=1..nN, r=1..nR

    Parameters
    ----------
    nN : int
        Number of agents. Must be >= nT (see _assign_periods): agents
        are spread across periods 1..nT as evenly as possible, in
        non-decreasing order of starting period, so every period has at
        least one agent.
    nR : int
        Number of jobs (requests).
    nH : int
        Number of resource types.
    nT : int
        Number of time periods.
    total : int
        Number of instance files to generate.
    inst_type : str
        Instance type ("A", "B", or "C").
    seed : int or None
        Optional random seed for reproducibility.
    """

    if seed is not None:
        np.random.seed(seed)

    if nN == 0 and nR == 0 and nH == 0 and nT == 0:
        instances_dir = Path.cwd() / "instances_test"
        nN, nR, nH, nT = 3, 5, 2, 3
    else:
        date = dt.today().strftime("%Y%m%d")  # %H%M%S
        instances_dir = Path.cwd() / f"instances_{date}"

        instances_dir.mkdir(parents=True, exist_ok=True)

    results = []

    instance_id = 1
    while instance_id <= total:

        # ------------------------------------------------------------------
        # Filename
        # ------------------------------------------------------------------

        filename = (
            instances_dir
            / f"inst_{inst_type}_{nN:02d}_{nT:02d}_{nR:02d}_{nH:02d}_{probs}-{instance_id}.txt"
        )

        # ------------------------------------------------------------------
        # Generate parameters
        # ------------------------------------------------------------------

        # a_ir in [10, 50]
        a = np.random.randint(10, 51, size=(nN, nR))

        # c_ijr in [60, 100]
        c = np.random.randint(60, 101, size=(nN, nN, nR))

        # Keep only the strict upper triangle:
        #
        #   c[i][j][r] != 0  if i < j
        #   c[i][j][r] == 0  if i >= j
        #
        i_idx, j_idx = np.indices((nN, nN))
        mask = i_idx >= j_idx
        c[mask] = 0

        # ------------------------------------------------------------------
        # Generate q
        # ------------------------------------------------------------------
        #
        # Internal representation:
        #
        #   q[i][r][h]
        #
        # The C++ reader, however, expects:
        #
        #   q[i][h][r]
        #
        # We therefore transpose q when writing the file.
        #

        q_cols = []

        # First layer:
        # q_ir^1 in [5, 25]
        q_ir1 = np.random.randint(5, 26, size=(nN, nR))
        q_cols.append(q_ir1)

        # Other layers:
        #
        # q_ir^h =
        #       3/4 q_ir^1
        #       + lambda_ir^h / 2 q_ir^1
        #
        for h in range(1, nH):
            lambda_irh = np.random.uniform(0.0, 1.0, size=(nN, nR))

            q_irh = (3 / 4) * q_ir1 + (lambda_irh / 2) * q_ir1

            q_irh = np.floor(q_irh).astype(int)
            q_cols.append(q_irh)

        # Shape:
        #
        #   before transpose: (nH, nN, nR)
        #   after transpose:  (nN, nR, nH)
        #
        q = np.stack(q_cols, axis=0)
        q = np.transpose(q, (1, 2, 0))

        # ------------------------------------------------------------------
        # Calculate Q
        # ------------------------------------------------------------------

        Q = []

        if inst_type in ["A", "B"]:

            if inst_type == "A":
                ratio = 0.60
            else:
                ratio = 0.70

            for h in range(nH):

                Q_h = []

                for i in range(nN):

                    # Sum q_ir^h for resources for which agent i
                    # has the minimum a_ir value.
                    sum_q = 0

                    for r in range(nR):

                        max_agent = np.argmax(a[:, r])

                        if max_agent == i:
                            sum_q += q[i, r, h]

                    R = sum_q

                    # Q_ih =
                    #     ratio * (nR / nN) * 15
                    #     + 0.4 * R
                    Q_ih = ratio * (nR / nN) * 15 + 0.4 * R

                    Q_h.append(int(np.floor(Q_ih)))

                Q.append(Q_h)

            # Current shape: (nH, nN)
            # Required shape: (nN, nH)
            Q = np.array(Q).T.tolist()

        elif inst_type == "C":

            for h in range(nH):

                Q_h = []

                for i in range(nN):

                    # Q_ih =
                    #     0.8 * sum_r(q_ir^h) / nN
                    sum_q = sum(q[i, r, h] for r in range(nR))

                    Q_ih = 0.8 * sum_q / nN

                    Q_h.append(int(np.floor(Q_ih)))

                Q.append(Q_h)

            # Current shape: (nH, nN)
            # Required shape: (nN, nH)
            Q = np.array(Q).T.tolist()

        else:
            raise ValueError(
                f"Unknown inst_type '{inst_type}'. " "Expected 'A', 'B', or 'C'."
            )

        # ------------------------------------------------------------------
        # Generate p_r
        # ------------------------------------------------------------------

        # p_r in [0.0, 1.0]
        p = []
        if probs == "Low":
            p = np.round(np.random.uniform(0.01, 0.3, size=nR), 2).tolist()
        elif probs == "Moderate":
            p = np.round(np.random.uniform(0.3, 0.7, size=nR), 2).tolist()
        elif probs == "High":
            p = np.round(np.random.uniform(0.7, 1.0, size=nR), 2).tolist()
        elif probs == "Mixed":
            p = np.round(np.random.uniform(0.01, 1.0, size=nR), 2).tolist()

        # ------------------------------------------------------------------
        # Generate t_i
        # ------------------------------------------------------------------
        #
        # The C++ reader reads exactly nN values for t:
        #
        #     for (int i = 0; i < nN; ++i)
        #         inst.t[i] = read_token<int>(in, "t_i");
        #
        # Therefore the output must contain nN t-values, ALREADY in
        # non-decreasing order (the project's core assumption -- see
        # main.cpp: "The agents must be sorted, in the instance file, in
        # a non-decreasing order of starting period."). nN agents are
        # spread over periods 1..nT as evenly as possible (see
        # _assign_periods) -- this now supports nN > nT, i.e. more than
        # one agent sharing a period, which the solver pipeline itself
        # already handles (bidirectional same-period trading -- see
        # Subproblem/RelaxedSubproblem/DeterministicEquivalent).
        #
        t = _assign_periods(nN, nT)

        q.tolist()

        # if np.any(Q == 0):
        #     return None

        try:
            ok = solve_mrgap(a, q, Q)

        except gp.GurobiError:
            ok = True

        if ok:
            write_instance(nN, nR, nH, nT, t, Q, q, p, a, c, seed, filename)
            instance_id += 1


def write_instance(nN, nR, nH, nT, t, Q, q, p, a, c, seed, filename):
    # ------------------------------------------------------------------
    # Write flat token stream
    # ------------------------------------------------------------------

    with filename.open("w", encoding="utf-8") as f:

        # Header
        f.write(f"{nN} {nR} {nH} {nT}\n")

        # t_i
        f.write(" ".join(str(x) for x in t) + "\n")

        # p_r
        f.write(" ".join(f"{x:.2f}" for x in p) + "\n")

        # a_ir
        #
        # nN rows, nR values per row.
        for i in range(nN):
            f.write(" ".join(str(a[i, r]) for r in range(nR)) + "\n")
        #
        # Q_ih
        #
        # nN rows, nH values per row.
        for i in range(nN):
            f.write(" ".join(str(Q[i][h]) for h in range(nH)) + "\n")

        # q_ir^h
        #
        # IMPORTANT:
        # The C++ reader expects:
        #
        #   for i
        #       for h
        #           for r
        #
        # Hence each row contains nR values and there are nN*nH rows.
        for i in range(nN):
            for h in range(nH):
                f.write(" ".join(str(q[i, r, h]) for r in range(nR)) + "\n")

        # c_ijr

        # nN*nN rows, nR values per row.
        for i in range(nN):
            for j in range(nN):
                f.write(" ".join(str(c[i, j, r]) for r in range(nR)) + "\n")

        f.write(f"\n\n# seed: {seed}\n")


def solve_mrgap(
    cost,
    consumption,
    capacity,
    time_limit=None,
    verbose=False,
):
    """
    Solve the MRGAP.

    Parameters
    ----------
    cost : array-like
        Shape (nN, nR).

    consumption : array-like
        Shape (nN, nR, nH).

    capacity : array-like
        Shape (nN, nH).

    Returns
    -------
    feasible : bool
        True if Gurobi found a feasible solution.

    model : gp.Model
        Gurobi model.

    solution : np.ndarray or None
        Binary assignment matrix of shape (nN, nR).
    """

    # ---------------------------------------------------------
    # Convert inputs
    # ---------------------------------------------------------

    cost = np.asarray(cost)
    consumption = np.asarray(consumption)
    capacity = np.asarray(capacity)

    # ---------------------------------------------------------
    # Dimensions
    # ---------------------------------------------------------

    if cost.ndim != 2:
        raise ValueError(f"cost must be 2-dimensional, got {cost.ndim}D")

    nN, nR = cost.shape

    if consumption.ndim != 3:
        raise ValueError(
            f"consumption must be 3-dimensional, " f"got {consumption.ndim}D"
        )

    if consumption.shape[0] != nN:
        raise ValueError(
            f"cost and consumption disagree on nN: " f"{nN} vs {consumption.shape[0]}"
        )

    if consumption.shape[1] != nR:
        raise ValueError(
            f"cost and consumption disagree on nR: " f"{nR} vs {consumption.shape[1]}"
        )

    nH = consumption.shape[2]

    if capacity.shape != (nN, nH):
        raise ValueError(
            f"capacity must have shape {(nN, nH)}, " f"got {capacity.shape}"
        )

    # ---------------------------------------------------------
    # Create model
    # ---------------------------------------------------------

    model = gp.Model("MRGAP")

    model.Params.OutputFlag = int(verbose)

    if time_limit is not None:
        model.Params.TimeLimit = time_limit

    # ---------------------------------------------------------
    # Decision variables
    #
    # x[i,r] = 1 if i is assigned to r
    # ---------------------------------------------------------

    x = model.addMVar(
        shape=(nN, nR),
        vtype=GRB.BINARY,
        name="x",
    )

    # ---------------------------------------------------------
    # Objective
    # ---------------------------------------------------------

    model.setObjective(
        (cost * x).sum(),
        GRB.MAXIMIZE,
    )

    # ---------------------------------------------------------
    # Exactly one r selected for each i
    # ---------------------------------------------------------

    model.addConstr(
        x.sum(axis=0) == 1,
        name="assignment",
    )

    # ---------------------------------------------------------
    # Capacity constraints
    #
    # sum_r consumption[i,r,h] * x[i,r]
    #     <= capacity[i,h]
    #
    # for every i,h
    # ---------------------------------------------------------

    for i in range(nN):
        for h in range(nH):

            model.addConstr(
                gp.quicksum(consumption[i, r, h] * x[i, r] for r in range(nR))
                <= capacity[i, h],
                name=f"capacity_{i}_{h}",
            )

    # ---------------------------------------------------------
    # Optimize
    # ---------------------------------------------------------
    model.Params.SolutionLimit = 1
    model.optimize()

    # ---------------------------------------------------------
    # Feasibility
    # ---------------------------------------------------------

    feasible = model.SolCount > 0

    # ---------------------------------------------------------
    # Solution
    # ---------------------------------------------------------

    if feasible:
        solution = np.rint(x.X).astype(int)
    else:
        solution = None

    return feasible


def instance_class_generator(
    nN: int, nT: int, nR: int, nH: int, Probs: str, inst_type: str
):
    seed = np.random.randint(1, 2**20)
    create_instances(
        nN=nN, nT=nT, nR=nR, nH=nH, probs=Probs, total=5, inst_type=inst_type, seed=seed
    )


if __name__ == "__main__":

    # N = [2, 5, 12, 30]
    # T = [2, 5, 12]
    # R = [2, 6, 12, 20, 30, 40]
    # H = [2, 5, 10]
    # P = ["Low", "Moderate", "High", "Mixed"]
    # n = 5

    # for nN in N:
    #     for nT in T:
    #         for nR in R:
    #             for nH in H:
    #                 for nP in P:
    #                     if nT > nN or nN > nR:
    #                         continue
    #                     print(f"INSTANCE TYPE: {nN} {nT} {nR} {nH} {nP}\n")
    #                     create_instances(
    #                         nN=nN,
    #                         nT=nT,
    #                         nR=nR,
    #                         nH=nH,
    #                         probs=nP,
    #                         total=n,
    #                         inst_type="C",
    #                     )

    master_seed = np.random.randint(1, 2**20)
    np.random.seed(master_seed)

    # instance_class_generator(2, 2, 8, 3, "Mixed", "C")
    # instance_class_generator(2, 2, 11, 3, "Mixed", "C")
    # instance_class_generator(3, 3, 8, 3, "Mixed", "C")
    instance_class_generator(3, 3, 10, 3, "Mixed", "C")
    # instance_class_generator(3, 3, 15, 3, "Mixed", "A")
    # instance_class_generator(3, 3, 20, 3, "Mixed", "A")
    # instance_class_generator(3, 3, 30, 3, "Mixed", "A")

    # instance_class_generator(2, 2, 15, 3, "Mixed", "B")
    # instance_class_generator(2, 2, 20, 3, "Mixed", "B")
    # instance_class_generator(2, 2, 30, 3, "Mixed", "B")
    # instance_class_generator(3, 3, 10, 3, "Mixed", "B")
    # instance_class_generator(3, 3, 15, 3, "Mixed", "B")
    # instance_class_generator(3, 3, 20, 3, "Mixed", "B")
    # instance_class_generator(3, 3, 30, 3, "Mixed", "B")

    # Optimization of the parameters
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=4, nT=4, nR=10, nH=20, probs="Mixed", total=5, inst_type="C", seed=seed
    # )
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=3, nT=3, nR=15, nH=20, probs="Mixed", total=5, inst_type="C", seed=seed
    # )

    # # Phase 1
    # # Small
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=4, nT=2, nR=10, nH=3, probs="Mixed", total=5, inst_type="C", seed=seed
    # )
    # # Medium
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=5, nT=2, nR=15, nH=3, probs="Mixed", total=5, inst_type="C", seed=seed
    # )
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=5, nT=3, nR=15, nH=5, probs="Mixed", total=5, inst_type="C", seed=seed
    # )
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=5, nT=3, nR=20, nH=3, probs="Mixed", total=5, inst_type="C", seed=seed
    # )
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=4, nT=4, nR=12, nH=5, probs="Mixed", total=5, inst_type="C", seed=seed
    # )
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=5, nT=5, nR=15, nH=8, probs="Mixed", total=5, inst_type="C", seed=seed
    # )
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=6, nT=6, nR=18, nH=10, probs="Mixed", total=5, inst_type="C", seed=seed
    # )
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=6, nT=4, nR=20, nH=3, probs="Mixed", total=5, inst_type="C", seed=seed
    # )
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=5, nT=3, nR=20, nH=5, probs="High", total=5, inst_type="C", seed=seed
    # )

    # # Phase 2
    # # Small
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=3, nT=2, nR=8, nH=3, probs="Mixed", total=5, inst_type="C", seed=seed
    # )
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=4, nT=2, nR=10, nH=3, probs="Mixed", total=5, inst_type="C", seed=seed
    # )
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=6, nT=3, nR=15, nH=3, probs="Mixed", total=5, inst_type="C", seed=seed
    # )
    # # Medium
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=5, nT=3, nR=20, nH=3, probs="Mixed", total=5, inst_type="C", seed=seed
    # )
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=6, nT=4, nR=25, nH=3, probs="Mixed", total=5, inst_type="C", seed=seed
    # )
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=8, nT=4, nR=30, nH=3, probs="Mixed", total=5, inst_type="C", seed=seed
    # )
    # # Large
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=8, nT=4, nR=50, nH=3, probs="Mixed", total=5, inst_type="C", seed=seed
    # )
    # seed = np.random.randint(1, 2**20)
    # create_instances(
    #     nN=10, nT=5, nR=80, nH=3, probs="Mixed", total=5, inst_type="C", seed=seed
    # )

    # Phase 3
    # Small
    # for t in [2, 3, 4]:
    #     for n in [3, 5, 10]:
    #         for h in [2, 4, 8]:
    #             for p in ["Low", "Moderate", "High", "Mixed"]:
    #                 for r in [10, 15, 20]:
    #                     if t > n or n > r:
    #                         continue
    #                     seed = np.random.randint(1, 2**20)
    #                     create_instances(
    #                         nN=n,
    #                         nT=t,
    #                         nR=r,
    #                         nH=h,
    #                         probs=p,
    #                         total=5,
    #                         inst_type="C",
    #                         seed=seed,
    #                     )

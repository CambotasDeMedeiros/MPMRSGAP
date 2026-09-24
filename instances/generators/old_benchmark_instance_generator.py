from pathlib import Path
import numpy as np


def create_instances(
    nN: int,
    nR: int,
    nH: int,
    nT: int,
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
        Number of N elements / agents.
    nR : int
        Number of resource types.
    nH : int
        Number of scenarios / uncertainty levels.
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
        if nR <= 9:
            instances_dir = Path.cwd() / f"instances_{nN}_0{nR}_{nH}_{nT}"
        else:
            instances_dir = Path.cwd() / f"instances_{nN}_{nR}_{nH}_{nT}"

        instances_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for instance_id in range(1, total + 1):

        # ------------------------------------------------------------------
        # Filename
        # ------------------------------------------------------------------
        if nR <= 9:
            filename = (
                instances_dir / f"benchmark_{nN}_0{nR}_{nH}_{nT}-{instance_id}.txt"
            )
        else:
            filename = (
                instances_dir / f"benchmark_{nN}_{nR}_{nH}_{nT}-{instance_id}.txt"
            )

        print(filename)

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

            q_irh = np.ceil(q_irh).astype(int)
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

                        min_agent = np.argmin(a[:, r])

                        if min_agent == i:
                            sum_q += q[i, r, h]

                    R = sum_q

                    # Q_ih =
                    #     ratio * (nR / nN) * 15
                    #     + 0.4 * R
                    Q_ih = ratio * (nR / nN) * 15 + 0.4 * R

                    Q_h.append(int(np.ceil(Q_ih)))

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

                    Q_h.append(int(np.ceil(Q_ih)))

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
        p = np.round(np.random.uniform(0.0, 1.0, size=nR), 2).tolist()

        # ------------------------------------------------------------------
        # Generate t_i
        # ------------------------------------------------------------------
        #
        # The C++ reader reads exactly nN values for t:
        #
        #     for (int i = 0; i < nN; ++i)
        #         inst.t[i] = read_token<int>(in, "t_i");
        #
        # Therefore the output must contain nN t-values.
        #
        # Here they are simply 1, 2, ..., nN.
        #
        # If nT represents the maximum time period, these values can instead
        # be generated according to the desired availability rule.
        #
        t = list(range(1, nN + 1))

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
            #
            # nN*nN rows, nR values per row.
            for i in range(nN):
                for j in range(nN):
                    f.write(" ".join(str(c[i, j, r]) for r in range(nR)) + "\n")

        # ------------------------------------------------------------------
        # Store generated instance
        # ------------------------------------------------------------------

        results.append(
            {
                "nN": nN,
                "nR": nR,
                "nH": nH,
                "nT": nT,
                "t": t,
                "Q": Q,
                "q": q.tolist(),
                "p": p,
                "a": a,
                "c": c,
                "filepath": str(filename.resolve()),
            }
        )

    return results


if __name__ == "__main__":

    create_instances(
        nN=2,
        nR=5,
        nH=3,
        nT=2,
        total=10,
        inst_type="A",
    )

    create_instances(
        nN=2,
        nR=8,
        nH=3,
        nT=2,
        total=10,
        inst_type="A",
    )

    create_instances(
        nN=2,
        nR=11,
        nH=3,
        nT=2,
        total=10,
        inst_type="A",
    )

    create_instances(
        nN=2,
        nR=15,
        nH=3,
        nT=2,
        total=10,
        inst_type="A",
    )

    create_instances(
        nN=3,
        nR=8,
        nH=3,
        nT=3,
        total=10,
        inst_type="A",
    )

    create_instances(
        nN=3,
        nR=10,
        nH=3,
        nT=3,
        total=10,
        inst_type="A",
    )

    create_instances(
        nN=3,
        nR=12,
        nH=3,
        nT=3,
        total=10,
        inst_type="A",
    )

    create_instances(
        nN=3,
        nR=15,
        nH=3,
        nT=3,
        total=10,
        inst_type="A",
    )

    create_instances(
        nN=4,
        nR=8,
        nH=3,
        nT=4,
        total=10,
        inst_type="A",
    )

    create_instances(
        nN=4,
        nR=10,
        nH=3,
        nT=4,
        total=10,
        inst_type="A",
    )

    create_instances(
        nN=4,
        nR=12,
        nH=3,
        nT=4,
        total=10,
        inst_type="A",
    )

    create_instances(
        nN=4,
        nR=15,
        nH=3,
        nT=4,
        total=10,
        inst_type="A",
    )

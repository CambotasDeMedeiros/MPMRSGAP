from pathlib import Path
import ast
import re
import argparse


def parse_old_instance(filepath):
    """
    Read one instance in the old format:

        nN = ...;
        nR = ...;
        nH = ...;

        a = [...];
        c = [...];
        Q = [...];

        q = [...];
        p = [...];

    Returns:
        nN, nR, nH, a, c, Q, q, p
    """

    text = filepath.read_text(encoding="utf-8")

    def extract(name):
        """
        Extract:

            name = <Python literal>;

        from the old-format file.
        """
        pattern = rf"{name}\s*=\s*(.*?);"
        match = re.search(pattern, text, re.DOTALL)

        if match is None:
            raise ValueError(f"Could not find '{name}' in {filepath}")

        value = match.group(1).strip()

        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"Could not parse '{name}' in {filepath}") from exc

    nN = int(extract("nN"))
    nR = int(extract("nR"))
    nH = int(extract("nH"))

    a = extract("a")
    c = extract("c")
    Q = extract("Q")
    q = extract("q")
    p = extract("p")

    return nN, nR, nH, a, c, Q, q, p


def validate_instance(
    filepath,
    nN,
    nR,
    nH,
    a,
    c,
    Q,
    q,
    p,
):
    """
    Check that the dimensions of the old instance are consistent
    before writing the converted file.
    """

    if len(a) != nN:
        raise ValueError(f"{filepath}: expected a to have {nN} rows, " f"got {len(a)}")

    if any(len(row) != nR for row in a):
        raise ValueError(f"{filepath}: a does not have shape " f"({nN}, {nR})")

    if len(c) != nN:
        raise ValueError(f"{filepath}: expected c to have {nN} rows")

    if any(len(row) != nN for row in c):
        raise ValueError(f"{filepath}: c does not have shape " f"({nN}, {nN}, {nR})")

    if any(len(row) != nR for matrix in c for row in matrix):
        raise ValueError(f"{filepath}: c does not have shape " f"({nN}, {nN}, {nR})")

    if len(Q) != nN:
        raise ValueError(f"{filepath}: expected Q to have {nN} rows")

    if any(len(row) != nH for row in Q):
        raise ValueError(f"{filepath}: Q does not have shape " f"({nN}, {nH})")

    if len(q) != nN:
        raise ValueError(f"{filepath}: expected q to have {nN} rows")

    if any(len(row) != nR for row in q):
        raise ValueError(f"{filepath}: q does not have shape " f"({nN}, {nR}, {nH})")

    if any(len(row_h) != nH for row in q for row_h in row):
        raise ValueError(f"{filepath}: q does not have shape " f"({nN}, {nR}, {nH})")

    if len(p) != nR:
        raise ValueError(
            f"{filepath}: expected p to have {nR} values, " f"got {len(p)}"
        )


def write_new_instance(
    filepath,
    output_filepath,
    nN,
    nR,
    nH,
    nT,
    a,
    c,
    Q,
    q,
    p,
):
    """
    Write an instance in the new flat-token format expected by
    the C++ read_instance() function.
    """

    # The new C++ reader expects nN values for t_i.
    #
    # As specified, use:
    #
    #     t_i = i
    #
    # i.e. 1, 2, ..., nN.
    t = list(range(1, nN + 1))

    with output_filepath.open("w", encoding="utf-8") as f:

        # --------------------------------------------------------------
        # Header
        # --------------------------------------------------------------
        f.write(f"{nN} {nR} {nH} {nT}\n\n")

        # --------------------------------------------------------------
        # t_i
        # --------------------------------------------------------------
        f.write(" ".join(str(value) for value in t) + "\n\n")

        # --------------------------------------------------------------
        # p_r
        # --------------------------------------------------------------
        f.write(" ".join(f"{float(value):.2f}" for value in p) + "\n\n")

        # --------------------------------------------------------------
        # a_ir
        #
        # C++:
        #
        # for i
        #     for r
        # --------------------------------------------------------------
        for i in range(nN):
            f.write(" ".join(str(a[i][r]) for r in range(nR)) + "\n")
        f.write("\n")

        # --------------------------------------------------------------
        # Q_ih
        #
        # C++:
        #
        # for i
        #     for h
        # --------------------------------------------------------------
        for i in range(nN):
            f.write(" ".join(str(Q[i][h]) for h in range(nH)) + "\n")
        f.write("\n")

        # --------------------------------------------------------------
        # q_ir^h
        #
        # IMPORTANT:
        #
        # Old Python representation:
        #
        #     q[i][r][h]
        #
        # New C++ reader expects:
        #
        #     i -> h -> r
        #
        # Therefore we change the output ordering here.
        # --------------------------------------------------------------
        for i in range(nN):
            for h in range(nH):
                f.write(" ".join(str(q[i][r][h]) for r in range(nR)) + "\n")
        f.write("\n")

        # --------------------------------------------------------------
        # c_ijr
        #
        # C++:
        #
        # for i
        #     for j
        #         for r
        # --------------------------------------------------------------
        for i in range(nN):
            for j in range(nN):
                f.write(" ".join(str(c[i][j][r]) for r in range(nR)) + "\n")


def convert_folder(
    input_folder,
    output_folder,
    extensions=(".dat", ".txt"),
):
    """
    Convert all old-format instance files in input_folder.

    Converted files are placed in output_folder.

    The original filenames are preserved, except that their extension
    is changed to .txt.
    """

    input_folder = Path(input_folder)
    output_folder = Path(output_folder)

    if not input_folder.exists():
        raise FileNotFoundError(f"Input folder does not exist: {input_folder}")

    if not input_folder.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_folder}")

    output_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    files = sorted(
        filepath
        for filepath in input_folder.iterdir()
        if filepath.is_file() and filepath.suffix.lower() in extensions
    )

    if not files:
        print(f"No instance files found in {input_folder}")
        return

    converted = 0
    failed = 0

    for filepath in files:

        try:
            (
                nN,
                nR,
                nH,
                a,
                c,
                Q,
                q,
                p,
            ) = parse_old_instance(filepath)

            validate_instance(
                filepath,
                nN,
                nR,
                nH,
                a,
                c,
                Q,
                q,
                p,
            )

            # Preserve filename, but use .txt.
            output_filepath = output_folder / f"{filepath.stem}.txt"

            nT = nN  # As specified, use t_i = i, i.e. 1, 2, ..., nN.

            write_new_instance(
                filepath,
                output_filepath,
                nN,
                nR,
                nH,
                nT,
                a,
                c,
                Q,
                q,
                p,
            )

            print(f"Converted: {filepath.name}" f" -> {output_filepath.name}")

            converted += 1

        except Exception as exc:
            print(f"ERROR: {filepath.name}: {exc}")
            failed += 1

    print()
    print("Conversion complete.")
    print(f"Converted: {converted}")
    print(f"Failed:    {failed}")
    print(f"Output:    {output_folder.resolve()}")


if __name__ == "__main__":

    # ==============================================================
    # CONFIGURATION
    # ==============================================================

    # Folder containing the OLD-format instances.
    input_folder = Path("old_format")

    # Folder where the NEW-format instances will be created.
    #
    # If you leave this as None, "_new" is automatically appended
    # to the input folder name.
    #
    # Example:
    #
    #   old_instances
    #       ↓
    #   old_instances_new
    #
    output_folder = Path("new_format")

    # ==============================================================
    # DO NOT MODIFY BELOW THIS LINE
    # ==============================================================

    if output_folder is None:
        output_folder = input_folder.parent / f"{input_folder.name}_new"
    else:
        output_folder = Path(output_folder)

    convert_folder(
        input_folder=input_folder,
        output_folder=output_folder,
    )

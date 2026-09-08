"""
export_results_to_excel.py
-----------------------------------------------------------------------
Reads every result JSON produced by write_results_json() (see
results_export.cpp) from a folder and consolidates them into ONE Excel
workbook with the following sheets:

  1. "Summary"       -- one row per instance: MRGAP + NLBBD objective,
                        timing, iterations, LB/UB/gap.
  2. "NLBBD"         -- Name / Obj. / Time/s / It. / Gap/%, from the
                        NLBBD (MPMRSGAP) result.
  3. "Revenue"       -- MPMRSGAP vs MRGAP objective/time side by side,
                        plus the percentage difference in objective.
  4. "Load Rate h"   -- one sheet PER RESOURCE TYPE h (1-indexed in the
                        sheet name), comparing MPMRSGAP vs MRGAP:
                          ALR/% : Assignment Load Rate  -- capacity used
                                  by the assignment (x) alone, assuming
                                  every assigned job materializes.
                          PLR/% : Planned Load Rate -- ALR, but expected
                                  over every scenario's own probability
                                  and materialization (gamma); a job
                                  that doesn't materialize contributes
                                  nothing to that scenario's usage.
                          ELR/% : Effective Load Rate -- like PLR, but
                                  a materialized job's usage is charged
                                  to wherever it ends up AFTER that
                                  scenario's reassignments, not
                                  necessarily its original owner.
                        Requires the matching instance file (see
                        INSTANCES_DIR below) to read Q[i][h] / q[i][h][r].

Usage:
    python export_results_to_excel.py [input_dir] [output_file] [instances_dir]

    input_dir      : folder containing the *.json result files
                     (default: "output"; falls back to "." if missing).
    output_file    : path of the .xlsx file to create
                     (default: "mpmrsgap_results.xlsx", in input_dir).
    instances_dir  : folder containing the "<instance_name>.txt" instance
                     files used by the Load Rate sheets (default:
                     "../instances", i.e. a folder named "instances" in
                     the parent of the CURRENT WORKING DIRECTORY the
                     script is run from -- NOT relative to input_dir).

Only the standard library + pandas/openpyxl are used (pip install
pandas openpyxl if needed).
-----------------------------------------------------------------------
ASSUMPTIONS (see also the inline notes near each sheet's writer):

  - nlbbd["gap"] is a FRACTION (0.0123), multiplied by 100 for display.
    Flip GAP_IS_FRACTION below if your JSON already stores a percentage.

  - "Diff. Obj. /%" (Revenue sheet) = (nlbbd_obj - mrgap_obj) / mrgap_obj * 100.

  - "Diff. ALR/p.p." and "Diff. ELR/p.p." (Load Rate sheets) are plain
    percentage-point differences: MPMRSGAP value minus MRGAP value (NOT
    a relative percentage change, unlike the Revenue sheet's Diff. Obj.).

  - MRGAP has no scenario tree or reassignment mechanism of its own, so
    ELR(MRGAP) is defined here as EQUAL TO PLR(MRGAP): whatever
    materializes stays with its original MRGAP-assigned agent, since
    there is no recourse step to correct it. This is a modeling choice
    made in this script, not something derived from the JSON.

  - A job's resource consumption q[i][h][r] is agent-specific (depends
    on WHO does it), so a reassigned job's contribution to ELR is
    counted under its NEW agent's q[.][h][r], not its original owner's.
-----------------------------------------------------------------------
"""

import json
import sys
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

# -----------------------------------------------------------------------
# Formatting knobs
# -----------------------------------------------------------------------

GAP_IS_FRACTION = True

TIME_THRESHOLD = 0.1
TIME_BELOW_THRESHOLD_STR = r"\rlap{$<$}0.1"

TIME_DECIMALS = 2
OBJ_DECIMALS = 2
PCT_DECIMALS = 2

# Default location of the instance .txt files, relative to the current
# working directory the script is invoked from (see module docstring).
DEFAULT_INSTANCES_DIR = Path("../instances")


def format_time(value):
    if value is None:
        return ""
    if value < TIME_THRESHOLD:
        return TIME_BELOW_THRESHOLD_STR
    return f"{value:.{TIME_DECIMALS}f}"


def format_number(value, decimals=OBJ_DECIMALS):
    if value is None:
        return ""
    return f"{value:.{decimals}f}"


def format_percent(value, decimals=PCT_DECIMALS):
    if value is None:
        return ""
    return f"{value:.{decimals}f}"


def _autosize_columns(ws, headers, start_row):
    for col_idx, header in enumerate(headers, start=1):
        col_letter = get_column_letter(col_idx)
        max_len = len(str(header))
        for row in ws.iter_rows(min_row=start_row, min_col=col_idx, max_col=col_idx):
            for cell in row:
                if cell.value is not None:
                    max_len = max(max_len, len(str(cell.value)))
        ws.column_dimensions[col_letter].width = min(max_len + 2, 40)


# -----------------------------------------------------------------------
# Loading result JSONs
# -----------------------------------------------------------------------


def load_results(input_dir: Path):
    records = []
    for path in sorted(input_dir.glob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        instance_name = data.get("instance", path.stem)
        records.append((instance_name, data))
    return records


def build_summary_table(records):
    rows = []
    for instance_name, data in records:
        nlbbd = data.get("nlbbd", {})
        mrgap = data.get("mrgap", {})
        rows.append(
            {
                "instance": instance_name,
                "mrgap_feasible": mrgap.get("feasible"),
                "mrgap_objective": mrgap.get("objective"),
                "mrgap_time_sec": mrgap.get("time_sec"),
                "nlbbd_feasible": nlbbd.get("feasible"),
                "nlbbd_objective": nlbbd.get("objective"),
                "nlbbd_time_sec": nlbbd.get("time_sec"),
                "iterations": nlbbd.get("iterations"),
                "lb": nlbbd.get("lb"),
                "ub": nlbbd.get("ub"),
                "gap": nlbbd.get("gap"),
            }
        )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------
# Table 1: NLBBD sheet
# -----------------------------------------------------------------------


def write_nlbbd_sheet(writer, records):
    ws = writer.book.create_sheet("NLBBD")

    headers = ["Name", "Obj.", "Time/s", "It.", "Gap/%"]
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True)

    for instance_name, data in records:
        nlbbd = data.get("nlbbd", {})

        obj = nlbbd.get("objective")
        time_s = nlbbd.get("time_sec")
        iterations = nlbbd.get("iterations")
        gap = nlbbd.get("gap")
        gap_pct = gap * 100 if (gap is not None and GAP_IS_FRACTION) else gap

        ws.append(
            [
                instance_name,
                format_number(obj),
                format_time(time_s),
                iterations if iterations is not None else "",
                format_percent(gap_pct),
            ]
        )

    _autosize_columns(ws, headers, start_row=2)


# -----------------------------------------------------------------------
# Table 2: Revenue sheet (two-row merged header)
# -----------------------------------------------------------------------


def write_revenue_sheet(writer, records):
    ws = writer.book.create_sheet("Revenue")

    ws["A1"] = "Name"
    ws["B1"] = "MPMRSGAP"
    ws["D1"] = "MRGAP"
    ws["F1"] = "Diff. Obj. /%"

    ws.merge_cells("A1:A2")
    ws.merge_cells("B1:C1")
    ws.merge_cells("D1:E1")
    ws.merge_cells("F1:F2")

    ws["B2"] = "Obj."
    ws["C2"] = "Time/s"
    ws["D2"] = "Obj."
    ws["E2"] = "Time/s"

    for row in (1, 2):
        for col in ("A", "B", "C", "D", "E", "F"):
            cell = ws[f"{col}{row}"]
            cell.font = Font(bold=True)
            cell.alignment = Alignment(horizontal="center", vertical="center")

    for instance_name, data in records:
        nlbbd = data.get("nlbbd", {})
        mrgap = data.get("mrgap", {})

        nlbbd_obj = nlbbd.get("objective")
        nlbbd_time = nlbbd.get("time_sec")
        mrgap_obj = mrgap.get("objective")
        mrgap_time = mrgap.get("time_sec")

        diff_pct = None
        if nlbbd_obj is not None and mrgap_obj:
            diff_pct = (nlbbd_obj - mrgap_obj) / mrgap_obj * 100

        ws.append(
            [
                instance_name,
                format_number(nlbbd_obj),
                format_time(nlbbd_time),
                format_number(mrgap_obj),
                format_time(mrgap_time),
                format_percent(diff_pct),
            ]
        )

    _autosize_columns(
        ws, ["Name", "Obj.", "Time/s", "Obj.", "Time/s", "Diff. Obj. /%"], start_row=3
    )


# -----------------------------------------------------------------------
# Table 3 + h: Load Rate sheets
# -----------------------------------------------------------------------


def read_instance_file(path: Path) -> dict:
    """Parses a GAP-U instance .txt (flat whitespace-separated token
    stream -- see read_instance.cpp) into a plain dict. Only the fields
    needed for load-rate calculations (nN, nH, Q, q) are kept usefully
    structured; the rest are parsed too, just to advance the token
    stream correctly."""
    tokens = path.read_text().split()
    it = iter(tokens)

    def next_int():
        return int(next(it))

    def next_float():
        return float(next(it))

    nN = next_int()
    nR = next_int()
    nH = next_int()
    nT = next_int()

    t = [next_int() for _ in range(nN)]
    p = [next_float() for _ in range(nR)]

    a = [[next_int() for _ in range(nR)] for _ in range(nN)]
    Q = [[next_int() for _ in range(nH)] for _ in range(nN)]
    q = [[[next_int() for _ in range(nR)] for _ in range(nH)] for _ in range(nN)]
    c = [[[next_int() for _ in range(nR)] for _ in range(nN)] for _ in range(nN)]

    return {
        "nN": nN,
        "nR": nR,
        "nH": nH,
        "nT": nT,
        "t": t,
        "p": p,
        "a": a,
        "Q": Q,
        "q": q,
        "c": c,
    }


def load_all_instances(records, instances_dir: Path) -> dict:
    """instance_name -> parsed instance dict. Silently skips (with a
    warning) any instance whose .txt file is missing or fails to parse
    -- that instance's rows are then omitted from every Load Rate
    sheet, rather than aborting the whole export."""
    instances = {}
    for instance_name, _ in records:
        if instance_name in instances:
            continue
        inst_path = instances_dir / f"{instance_name}.txt"
        if not inst_path.exists():
            print(
                f"Warning: instance file not found for '{instance_name}': {inst_path}"
            )
            continue
        try:
            instances[instance_name] = read_instance_file(inst_path)
        except (StopIteration, ValueError) as exc:
            print(
                f"Warning: failed to parse instance file for '{instance_name}' ({inst_path}): {exc}"
            )
    return instances


def build_owner_map(assignment_list):
    """{"job": r, "agent": i} entries -> {r: i}. Empty/missing list ->
    empty map (e.g. an infeasible model, or the C++-side gating issue
    noted above the sheet writers)."""
    if not assignment_list:
        return {}
    return {entry["job"]: entry["agent"] for entry in assignment_list}


def compute_load_rates_for_instance(
    instance: dict, mpmrsgap_owner: dict, mrgap_owner: dict, scenarios: list
):
    """Returns {h: {"mpmrsgap": (alr, plr, elr), "mrgap": (alr, plr, elr)}}
    for h = 0..nH-1. Any entry can be (None, None, None) if the
    corresponding assignment is empty (e.g. that model was infeasible)
    or total capacity for that resource is zero."""
    nN, nH = instance["nN"], instance["nH"]
    Q, q = instance["Q"], instance["q"]

    total_capacity = [sum(Q[i][h] for i in range(nN)) for h in range(nH)]

    results = {}
    for h in range(nH):
        cap = total_capacity[h]
        results[h] = {}

        for label, owner in (("mpmrsgap", mpmrsgap_owner), ("mrgap", mrgap_owner)):
            if not owner or cap == 0:
                results[h][label] = (None, None, None)
                continue

            # --- ALR: every assigned job counted, materialization ignored ---
            alr_usage = sum(q[owner[r]][h][r] for r in owner)
            alr = alr_usage / cap * 100.0

            # --- PLR: expectation over scenarios, no reassignment ---
            plr_usage = 0.0
            for scen in scenarios:
                prob = scen.get("probability", 0.0)
                gamma = scen.get("gamma", [])
                plr_usage += prob * sum(
                    q[owner[r]][h][r] for r in owner if r < len(gamma) and gamma[r]
                )
            plr = plr_usage / cap * 100.0

            if label == "mpmrsgap":
                # --- ELR: expectation over scenarios, WITH reassignment ---
                elr_usage = 0.0
                for scen in scenarios:
                    prob = scen.get("probability", 0.0)
                    gamma = scen.get("gamma", [])
                    final_agent = dict(owner)
                    for re in scen.get("reassignments", []):
                        final_agent[re["job"]] = re["to"]
                    elr_usage += prob * sum(
                        q[final_agent[r]][h][r]
                        for r in final_agent
                        if r < len(gamma) and gamma[r]
                    )
                elr = elr_usage / cap * 100.0
            else:
                # MRGAP has no reassignment mechanism -- see module
                # docstring's ASSUMPTIONS section.
                elr = plr

            results[h][label] = (alr, plr, elr)

    return results


def write_load_rate_sheets(writer, records, instances: dict):
    max_nH = max((inst["nH"] for inst in instances.values()), default=0)
    if max_nH == 0:
        print("Warning: no instance files could be read -- skipping Load Rate sheets.")
        return

    headers_row2 = ["ALR/%", "PLR/%", "ELR/%", "ALR/%", "PLR/%", "ELR/%"]

    for h in range(max_nH):
        ws = writer.book.create_sheet(f"Load Rate {h + 1}")

        ws["A1"] = "Name"
        ws["B1"] = "MPMRSGAP"
        ws["E1"] = "MRGAP"
        ws["H1"] = "Diff. ALR/p.p."
        ws["I1"] = "Diff. ELR/p.p."

        ws.merge_cells("A1:A2")
        ws.merge_cells("B1:D1")
        ws.merge_cells("E1:G1")
        ws.merge_cells("H1:H2")
        ws.merge_cells("I1:I2")

        for col_idx, label in enumerate(headers_row2, start=2):
            ws.cell(row=2, column=col_idx, value=label)

        for row in (1, 2):
            for col_idx in range(1, 10):
                cell = ws.cell(row=row, column=col_idx)
                cell.font = Font(bold=True)
                cell.alignment = Alignment(horizontal="center", vertical="center")

        for instance_name, data in records:
            instance = instances.get(instance_name)
            if instance is None or h >= instance["nH"]:
                # No instance file, or this instance simply has fewer
                # resource types than h -- omit its row on this sheet.
                continue

            mpmrsgap_owner = build_owner_map(data.get("MPMRSGAP assignment"))
            mrgap_owner = build_owner_map(data.get("MRGAP assignment"))
            scenarios = data.get("scenarios", [])

            rates = compute_load_rates_for_instance(
                instance, mpmrsgap_owner, mrgap_owner, scenarios
            )
            alr_mp, plr_mp, elr_mp = rates[h]["mpmrsgap"]
            alr_mr, plr_mr, elr_mr = rates[h]["mrgap"]

            diff_alr = (
                (alr_mp - alr_mr)
                if (alr_mp is not None and alr_mr is not None)
                else None
            )
            diff_elr = (
                (elr_mp - elr_mr)
                if (elr_mp is not None and elr_mr is not None)
                else None
            )

            ws.append(
                [
                    instance_name,
                    format_percent(alr_mp),
                    format_percent(plr_mp),
                    format_percent(elr_mp),
                    format_percent(alr_mr),
                    format_percent(plr_mr),
                    format_percent(elr_mr),
                    format_percent(diff_alr),
                    format_percent(diff_elr),
                ]
            )

        _autosize_columns(
            ws,
            [
                "Name",
                "ALR/%",
                "PLR/%",
                "ELR/%",
                "ALR/%",
                "PLR/%",
                "ELR/%",
                "Diff. ALR/p.p.",
                "Diff. ELR/p.p.",
            ],
            start_row=3,
        )


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------


def main():
    input_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("output")
    if not input_dir.exists():
        input_dir = Path(".")

    output_file = (
        Path(sys.argv[2]) if len(sys.argv) > 2 else input_dir / "mpmrsgap_results.xlsx"
    )
    instances_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_INSTANCES_DIR

    records = load_results(input_dir)
    if not records:
        print(f"No .json files found in '{input_dir}'.")
        return

    summary_df = build_summary_table(records)
    instances = load_all_instances(records, instances_dir)

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Summary", index=False)

        worksheet = writer.sheets["Summary"]
        for col_idx, col_name in enumerate(summary_df.columns, start=1):
            col_letter = worksheet.cell(row=1, column=col_idx).column_letter
            if len(summary_df):
                max_len = max(
                    len(str(col_name)),
                    summary_df[col_name].apply(lambda v: len(str(v))).max(),
                )
            else:
                max_len = len(str(col_name))
            worksheet.column_dimensions[col_letter].width = min(max_len + 2, 40)

        write_nlbbd_sheet(writer, records)
        write_revenue_sheet(writer, records)
        write_load_rate_sheets(writer, records, instances)

    print(f"Read {len(records)} instance(s) from '{input_dir}'.")
    print(f"  Summary rows:    {len(summary_df)}")
    print(f"  Instances parsed for Load Rate sheets: {len(instances)} / {len(records)}")
    print(f"Wrote '{output_file}'.")


if __name__ == "__main__":
    main()

from pathlib import Path
import json
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, Border, Side

# ============================================================
# CONFIGURATION
# ============================================================

WORKING_DIR = Path.cwd()
OUTPUT_FILE = WORKING_DIR / "summary_results.xlsx"


# ============================================================
# HELPERS
# ============================================================


def load_json(path):
    """Load a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_instance_name(data, filename):
    """Get the instance name from JSON or infer from filename."""
    if "instance" in data:
        return data["instance"]

    name = Path(filename).stem
    for suffix in [
        "-lbbd",
        "_lbbd",
        "-nlbbd",
        "_nlbbd",
        "_heuristic",
        "-heuristic",
        "_deterministic_equivalent",
        "-deterministic_equivalent",
    ]:
        name = name.replace(suffix, "")

    return name


def get_section(data, *section_names):
    """Return the first matching non-empty section from a JSON object."""
    if not isinstance(data, dict):
        return {}

    for section_name in section_names:
        section = data.get(section_name)
        if isinstance(section, dict):
            return section

    return {}


def get_value(section, key, default=None):
    """Safely retrieve a value from a JSON section."""
    if not isinstance(section, dict):
        return default
    return section.get(key, default)


def classify_json(data, filename):
    """Classify a result JSON as DE, exact NLBBD, or heuristic."""
    filename_lower = Path(filename).name.lower()
    keys = {str(k).lower() for k in data} if isinstance(data, dict) else set()

    if (
        "deterministic_equivalent" in filename_lower
        or "deterministic_equivalent" in keys
        or "de" in keys
    ):
        return "de"

    if "heuristic" in filename_lower or "heuristic" in keys:
        return "heuristic"

    if (
        "nlbbd" in filename_lower
        or "nested_logic_based_benders" in filename_lower
        or "nlbbd" in keys
        or "nested_logic_based_benders" in keys
    ):
        return "nlbbd"

    return None


# ============================================================
# READ AND CLASSIFY JSON FILES
# ============================================================

json_files = sorted(WORKING_DIR.glob("*.json"))

if not json_files:
    raise FileNotFoundError(f"No .json files were found in: {WORKING_DIR}")

print(f"Working directory: {WORKING_DIR}")
print(f"Found {len(json_files)} JSON files.")

instances = {}

for json_file in json_files:
    print(f"Reading: {json_file.name}")
    try:
        data = load_json(json_file)
    except Exception as e:
        print(f"  WARNING: Could not read {json_file.name}: {e}")
        continue

    instance = get_instance_name(data, json_file.name)
    fname_lower = json_file.name.lower()

    if instance not in instances:
        instances[instance] = {"de": None, "nlbbd": None, "heuristic": None}

    classification = classify_json(data, json_file.name)

    if classification is None:
        print(f"  WARNING: Could not classify {json_file.name}; skipping.")
        continue

    instances[instance][classification] = data
    print(f"  Classified as: {classification.upper()}")


# ============================================================
# CREATE EXCEL WORKBOOK
# ============================================================

wb = Workbook()
ws = wb.active
ws.title = "summary"


# ============================================================
# HEADER LAYOUT
# ============================================================

ws["A1"] = "Instance"
ws["B1"] = "MPMRSGAP"
ws["L1"] = "MRGAP"

ws["B2"] = "DE"
ws["E2"] = "NLBBD"
ws["I2"] = "SA+GA"
ws["L2"] = "CPLEX"
ws["O2"] = "GA"

headers = [
    "Instance",
    # MPMRSGAP - DE (B-D)
    "Value",
    "Time",
    "Gap",
    # MPMRSGAP - NLBBD (E-H)
    "Value",
    "Time",
    "Gap (NLBBD)",
    "Gap (DE)",
    # MPMRSGAP - SA+GA (I-K)
    "Value",
    "Time",
    "Gap",
    # MRGAP - CPLEX (L-N)
    "Value",
    "Time",
    "Gap",
    # MRGAP - GA (O-Q)
    "Value",
    "Time",
    "Gap",
]

for col, header in enumerate(headers, start=1):
    ws.cell(row=3, column=col, value=header)

# Merge header cells
ws.merge_cells("A1:A3")
ws.merge_cells("B1:K1")
ws.merge_cells("L1:Q1")

ws.merge_cells("B2:D2")
ws.merge_cells("E2:H2")
ws.merge_cells("I2:K2")
ws.merge_cells("L2:N2")
ws.merge_cells("O2:Q2")

# Header Formatting
thin = Side(style="thin")
header_border = Border(left=thin, right=thin, top=thin, bottom=thin)

for row in ws.iter_rows(min_row=1, max_row=3, min_col=1, max_col=17):
    for cell in row:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = header_border


# ============================================================
# DATA ROWS
# ============================================================

start_row = 4

for row_number, instance_name in enumerate(sorted(instances.keys()), start=start_row):

    de_data = instances[instance_name]["de"]
    exact_data = instances[instance_name]["nlbbd"]
    heuristic_data = instances[instance_name]["heuristic"]

    # Instance Name
    ws.cell(row=row_number, column=1, value=instance_name)

    # --------------------------------------------------------
    # 1. Deterministic Equivalent (DE) - Cols B-D
    # --------------------------------------------------------
    if de_data is not None:
        de_sec = get_section(de_data, "deterministic_equivalent", "de")
        ws.cell(row=row_number, column=2, value=get_value(de_sec, "objective"))
        ws.cell(row=row_number, column=3, value=get_value(de_sec, "time_sec"))
        ws.cell(row=row_number, column=4, value=get_value(de_sec, "gap", 0))

    # --------------------------------------------------------
    # 2. Exact Solver - NLBBD - Cols E-H
    # --------------------------------------------------------
    if exact_data is not None:
        nlbbd_sec = get_section(
            exact_data,
            "nlbbd",
            "nested_logic_based_benders",
            "nested_logic_benders",
        )
        ws.cell(row=row_number, column=5, value=get_value(nlbbd_sec, "objective"))
        ws.cell(row=row_number, column=6, value=get_value(nlbbd_sec, "time_sec"))
        ws.cell(row=row_number, column=7, value=get_value(nlbbd_sec, "gap", 0))

        # Rel DE Gap: (DE - NLBBD) / DE
        if de_data is not None:
            de_sec = get_section(de_data, "deterministic_equivalent", "de")
            de_val = get_value(de_sec, "objective")
            nlbbd_val = get_value(nlbbd_sec, "objective")

            if de_val is not None and nlbbd_val is not None and de_val != 0:
                ws.cell(
                    row=row_number,
                    column=8,
                    value=f"=(B{row_number}-E{row_number})/B{row_number}",
                )

    # --------------------------------------------------------
    # 3. Heuristic - SA+GA - Cols I-K
    # --------------------------------------------------------
    if heuristic_data is not None:
        h_sec = get_section(heuristic_data, "heuristic")
        ws.cell(row=row_number, column=9, value=get_value(h_sec, "objective"))
        ws.cell(row=row_number, column=10, value=get_value(h_sec, "time_sec"))

        # Compute relative gap against max(NLBBD, DE)
        # Formula: (MAX(DE, NLBBD) - SA+GA) / MAX(DE, NLBBD)
        ws.cell(
            row=row_number,
            column=11,
            value=f"=(MAX(B{row_number},E{row_number})-I{row_number})/MAX(B{row_number},E{row_number})",
        )

    # --------------------------------------------------------
    # 4. MRGAP / CPLEX - Cols L-N
    # --------------------------------------------------------
    if exact_data is not None:
        mrgap_exact = get_section(exact_data, "mrgap")
        ws.cell(row=row_number, column=12, value=get_value(mrgap_exact, "objective"))
        ws.cell(row=row_number, column=13, value=get_value(mrgap_exact, "time_sec"))
        ws.cell(row=row_number, column=14, value=get_value(mrgap_exact, "gap", 0))

    # --------------------------------------------------------
    # 5. MRGAP / GA - Cols O-Q
    # --------------------------------------------------------
    if heuristic_data is not None:
        mrgap_heur = get_section(heuristic_data, "mrgap")
        ws.cell(row=row_number, column=15, value=get_value(mrgap_heur, "objective"))
        ws.cell(row=row_number, column=16, value=get_value(mrgap_heur, "time_sec"))

        # Compute relative gap against CPLEX exact if available
        if exact_data is not None:
            mrgap_exact = get_section(exact_data, "mrgap")
            exact_val = get_value(mrgap_exact, "objective")
            heur_val = get_value(mrgap_heur, "objective")

            if exact_val is not None and heur_val is not None and exact_val != 0:
                ws.cell(
                    row=row_number,
                    column=17,
                    value=f"=(O{row_number}-L{row_number})/L{row_number}",
                )


# ============================================================
# NUMBER & DATA FORMATTING
# ============================================================

for row in range(4, ws.max_row + 1):
    # Objectives
    for col in [2, 5, 9, 12, 15]:
        ws.cell(row=row, column=col).number_format = "0.000000"
    # Times
    for col in [3, 6, 10, 13, 16]:
        ws.cell(row=row, column=col).number_format = "0.000000"
    # Gaps
    for col in [4, 7, 8, 11, 14, 17]:
        ws.cell(row=row, column=col).number_format = "0.00%"

for row in ws.iter_rows(min_row=4, max_row=ws.max_row, min_col=1, max_col=17):
    for cell in row:
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = header_border

# Set Column Widths
column_widths = {
    "A": 28,
    "B": 15,
    "C": 15,
    "D": 12,
    "E": 15,
    "F": 15,
    "G": 12,
    "H": 12,
    "I": 15,
    "J": 15,
    "K": 12,
    "L": 15,
    "M": 15,
    "N": 12,
    "O": 15,
    "P": 15,
    "Q": 12,
}
for column, width in column_widths.items():
    ws.column_dimensions[column].width = width

ws.row_dimensions[1].height = 22
ws.row_dimensions[2].height = 22
ws.row_dimensions[3].height = 22

ws.freeze_panes = "B4"

wb.save(OUTPUT_FILE)

print()
print("=" * 60)
print("Excel summary created successfully.")
print(f"Output: {OUTPUT_FILE}")
print(f"Instances: {len(instances)}")
print("=" * 60)

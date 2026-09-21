from pathlib import Path
import json
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# ============================================================
# CONFIGURATION
# ============================================================

# Read JSON files from the directory where this script is run
WORKING_DIR = Path.cwd()

# Output Excel file
OUTPUT_FILE = WORKING_DIR / "summary_results.xlsx"


# ============================================================
# HELPERS
# ============================================================


def load_json(path):
    """Load a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_instance_name(data, filename):
    """
    Get the instance name from the JSON.
    Prefer the 'instance' field; otherwise infer it from filename.
    """
    if "instance" in data:
        return data["instance"]

    # Fallback: remove common suffixes from filename
    name = Path(filename).stem

    name = name.replace("_heuristic", "")
    name = name.replace("-heuristic", "")

    return name


def is_heuristic(data, filename):
    """
    Determine whether a JSON file contains heuristic results.
    """
    filename_lower = filename.lower()

    if "heuristic" in filename_lower:
        return True

    if "heuristic" in data:
        return True

    return False


def get_section(data, section_name):
    """Safely return a section from the JSON."""
    section = data.get(section_name, {})

    if section is None:
        return {}

    return section


def get_value(section, key, default=None):
    """Safely retrieve a value from a JSON section."""
    return section.get(key, default)


# ============================================================
# READ ALL JSON FILES
# ============================================================

json_files = sorted(WORKING_DIR.glob("*.json"))

if not json_files:
    raise FileNotFoundError(f"No .json files were found in: {WORKING_DIR}")

print(f"Working directory: {WORKING_DIR}")
print(f"Found {len(json_files)} JSON files.")


# ============================================================
# LOAD AND CLASSIFY RESULTS
# ============================================================

instances = {}

for json_file in json_files:

    print(f"Reading: {json_file.name}")

    try:
        data = load_json(json_file)
    except Exception as e:
        print(f"  WARNING: Could not read {json_file.name}: {e}")
        continue

    instance = get_instance_name(data, json_file.name)
    heuristic = is_heuristic(data, json_file.name)

    if instance not in instances:
        instances[instance] = {"exact": None, "heuristic": None}

    if heuristic:
        if instances[instance]["heuristic"] is not None:
            print(
                f"  WARNING: Multiple heuristic files found "
                f"for instance {instance}. "
                f"Using {json_file.name}."
            )

        instances[instance]["heuristic"] = data

    else:
        if instances[instance]["exact"] is not None:
            print(
                f"  WARNING: Multiple exact files found "
                f"for instance {instance}. "
                f"Using {json_file.name}."
            )

        instances[instance]["exact"] = data


# ============================================================
# CREATE EXCEL WORKBOOK
# ============================================================

wb = Workbook()
ws = wb.active
ws.title = "summary"


# ============================================================
# HEADER
#
# Template structure:
#
# A             Instance
#
# B-G           MPMRSGAP
# B-D           NLBBD
# E-G           SA+GA
#
# H-M           MRGAP
# H-J           CPLEX
# K-M           GA
# ============================================================

# First header row
ws["A1"] = "Instance"
ws["B1"] = "MPMRSGAP"
ws["H1"] = "MRGAP"

# Second header row
ws["B2"] = "NLBBD"
ws["E2"] = "SA+GA"
ws["H2"] = "CPLEX"
ws["K2"] = "GA"

# Third header row
headers = [
    "Instance",
    "Value",
    "Time",
    "Gap",
    "Value",
    "Time",
    "Gap",
    "Value",
    "Time",
    "Gap",
    "Value",
    "Time",
    "Gap",
]

for col, header in enumerate(headers, start=1):
    ws.cell(row=3, column=col, value=header)


# ============================================================
# MERGE HEADER CELLS
# ============================================================

ws.merge_cells("A1:A3")
ws.merge_cells("B1:G1")
ws.merge_cells("H1:M1")

ws.merge_cells("B2:D2")
ws.merge_cells("E2:G2")
ws.merge_cells("H2:J2")
ws.merge_cells("K2:M2")


# ============================================================
# HEADER FORMATTING
# ============================================================

thin = Side(style="thin")

header_border = Border(left=thin, right=thin, top=thin, bottom=thin)

for row in ws.iter_rows(min_row=1, max_row=3, min_col=1, max_col=13):

    for cell in row:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = header_border


# ============================================================
# DATA ROWS
# ============================================================

start_row = 4

for row_number, instance_name in enumerate(sorted(instances.keys()), start=start_row):

    exact = instances[instance_name]["exact"]
    heuristic = instances[instance_name]["heuristic"]

    # --------------------------------------------------------
    # Instance
    # --------------------------------------------------------

    ws.cell(row=row_number, column=1, value=instance_name)

    # --------------------------------------------------------
    # Exact solver - NLBBD
    # Columns B-D
    # --------------------------------------------------------

    if exact is not None:

        nlbbd = get_section(exact, "nlbbd")

        # Value
        ws.cell(row=row_number, column=2, value=get_value(nlbbd, "objective"))

        # Time
        ws.cell(row=row_number, column=3, value=get_value(nlbbd, "time_sec"))

        # Solver gap
        ws.cell(row=row_number, column=4, value=get_value(nlbbd, "gap"))

    # --------------------------------------------------------
    # Heuristic - SA+GA
    # Columns E-G
    # --------------------------------------------------------

    if heuristic is not None:

        heuristic_data = get_section(heuristic, "heuristic")

        # Value
        ws.cell(row=row_number, column=5, value=get_value(heuristic_data, "objective"))

        # Time
        ws.cell(row=row_number, column=6, value=get_value(heuristic_data, "time_sec"))

        # Gap between exact and heuristic
        #
        # (Exact - Heuristic) / Exact
        #
        # If exact is unavailable, leave blank.
        if exact is not None:

            exact_nlbbd = get_section(exact, "nlbbd")

            exact_value = get_value(exact_nlbbd, "objective")

            heuristic_value = get_value(heuristic_data, "objective")

            if (
                exact_value is not None
                and heuristic_value is not None
                and exact_value != 0
            ):
                ws.cell(
                    row=row_number,
                    column=7,
                    value=(f"=(B{row_number}-E{row_number})" f"/B{row_number}"),
                )

    # --------------------------------------------------------
    # Exact solver - MRGAP / CPLEX
    # Columns H-J
    # --------------------------------------------------------

    if exact is not None:

        mrgap = get_section(exact, "mrgap")

        # Value
        ws.cell(row=row_number, column=8, value=get_value(mrgap, "objective"))

        # Time
        ws.cell(row=row_number, column=9, value=get_value(mrgap, "time_sec"))

        # MRGAP exact solver is the reference,
        # so its comparison gap is zero.
        ws.cell(row=row_number, column=10, value=0)

    # --------------------------------------------------------
    # Heuristic - MRGAP / GA
    # Columns K-M
    # --------------------------------------------------------

    if heuristic is not None:

        mrgap = get_section(heuristic, "mrgap")

        # Value
        ws.cell(row=row_number, column=11, value=get_value(mrgap, "objective"))

        # Time
        ws.cell(row=row_number, column=12, value=get_value(mrgap, "time_sec"))

        # Gap between GA and CPLEX
        if exact is not None:

            exact_mrgap = get_section(exact, "mrgap")

            exact_value = get_value(exact_mrgap, "objective")

            heuristic_value = get_value(mrgap, "objective")

            if (
                exact_value is not None
                and heuristic_value is not None
                and exact_value != 0
            ):
                ws.cell(
                    row=row_number,
                    column=13,
                    value=(f"=(K{row_number}-H{row_number})" f"/H{row_number}"),
                )


# ============================================================
# NUMBER FORMATTING
# ============================================================

for row in range(4, ws.max_row + 1):

    # Objective values
    for col in [2, 5, 8, 11]:
        ws.cell(row=row, column=col).number_format = "0.000000"

    # Times
    for col in [3, 6, 9, 12]:
        ws.cell(row=row, column=col).number_format = "0.000000"

    # Gaps
    for col in [4, 7, 10, 13]:
        ws.cell(row=row, column=col).number_format = "0.00%"


# ============================================================
# DATA FORMATTING
# ============================================================

for row in ws.iter_rows(min_row=4, max_row=ws.max_row, min_col=1, max_col=13):

    for cell in row:

        cell.alignment = Alignment(horizontal="center", vertical="center")

        cell.border = header_border


# ============================================================
# COLUMN WIDTHS
# ============================================================

column_widths = {
    "A": 28,
    "B": 15,
    "C": 15,
    "D": 12,
    "E": 15,
    "F": 15,
    "G": 12,
    "H": 15,
    "I": 15,
    "J": 12,
    "K": 15,
    "L": 15,
    "M": 12,
}

for column, width in column_widths.items():
    ws.column_dimensions[column].width = width


# ============================================================
# ROW HEIGHTS
# ============================================================

ws.row_dimensions[1].height = 22
ws.row_dimensions[2].height = 22
ws.row_dimensions[3].height = 22


# ============================================================
# FREEZE PANES
# ============================================================

ws.freeze_panes = "B4"


# ============================================================
# SAVE
# ============================================================

wb.save(OUTPUT_FILE)

print()
print("=" * 60)
print("Excel summary created successfully.")
print(f"Output: {OUTPUT_FILE}")
print(f"Instances: {len(instances)}")
print("=" * 60)

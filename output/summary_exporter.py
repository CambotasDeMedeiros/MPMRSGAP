from pathlib import Path
import json
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter as L

# ============================================================
# CONFIGURATION
# ============================================================

WORKING_DIR = Path.cwd()
OUTPUT_FILE = WORKING_DIR / "summary_results.xlsx"

# SP (best known value of the stochastic problem) = MAX over the columns below.
# SAA is a sample-based ESTIMATE (not a feasible true value), so it is off by default.
INCLUDE_SAA_IN_SP = False


# ============================================================
# HELPERS
# ============================================================


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_instance_name(data, filename):
    if "instance" in data:
        return data["instance"]

    name = Path(filename).stem
    for suffix in [
        "_classic_lbbd", "-classic_lbbd", "-lbbd", "_lbbd", "-nlbbd", "_nlbbd",
        "_heuristic", "-heuristic", "_deterministic_equivalent",
        "-deterministic_equivalent", "_wait_and_see", "_expected_value", "_saa",
    ]:
        name = name.replace(suffix, "")
    return name


def get_section(data, *section_names):
    if not isinstance(data, dict):
        return {}
    for section_name in section_names:
        section = data.get(section_name)
        if isinstance(section, dict):
            return section
    return {}


def get_value(section, key, default=None):
    if not isinstance(section, dict):
        return default
    return section.get(key, default)


def classify_json(data, filename):
    """Classify a result JSON: de, lbbd (classic), nlbbd, heuristic, saa, ws, ev."""
    fname = Path(filename).name.lower()
    keys = {str(k).lower() for k in data} if isinstance(data, dict) else set()

    if "classic_lbbd" in fname or "classic_lbbd" in keys:
        return "lbbd"
    if "deterministic_equivalent" in fname or "deterministic_equivalent" in keys or "de" in keys:
        return "de"
    if "wait_and_see" in fname or "wait_and_see" in keys:
        return "ws"
    if "expected_value" in fname or "expected_value" in keys:
        return "ev"
    if fname.endswith("_saa.json") or "saa" in keys:
        return "saa"
    if "heuristic" in fname or "heuristic" in keys:
        return "heuristic"
    if (
        "nlbbd" in fname
        or "nested_logic_based_benders" in fname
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

KINDS = ["de", "lbbd", "nlbbd", "heuristic", "saa", "ws", "ev"]
instances = {}

for json_file in json_files:
    print(f"Reading: {json_file.name}")
    try:
        data = load_json(json_file)
    except Exception as e:
        print(f"  WARNING: Could not read {json_file.name}: {e}")
        continue

    instance = get_instance_name(data, json_file.name)
    if instance not in instances:
        instances[instance] = {k: None for k in KINDS}

    classification = classify_json(data, json_file.name)
    if classification is None:
        print(f"  WARNING: Could not classify {json_file.name}; skipping.")
        continue

    instances[instance][classification] = data
    print(f"  Classified as: {classification.upper()}")


# ============================================================
# COLUMN MAP
# ============================================================

C = {}
_order = [
    "de_v", "de_t", "de_g",                       # DE
    "lb_v", "lb_t", "lb_g", "lb_rde",             # Classic LBBD
    "nl_v", "nl_t", "nl_g", "nl_rde",             # NLBBD
    "sh_v", "sh_t", "sh_g",                       # SA+GA
    "saa_v", "saa_t", "saa_g", "saa_gh",          # SAA
    "sp", "ev", "eev", "vss", "ws", "evpi",       # Benchmarks
    "mc_v", "mc_t", "mc_g",                       # MRGAP CPLEX
    "mg_v", "mg_t", "mg_g",                       # MRGAP GA
]
for idx, key in enumerate(_order, start=2):
    C[key] = idx
LAST_COL = C["mg_g"]


def ref(key, row):
    return f"{L(C[key])}{row}"


# ============================================================
# CREATE EXCEL WORKBOOK
# ============================================================

wb = Workbook()
ws = wb.active
ws.title = "summary"

# ---- Header layout ----
ws.cell(row=1, column=1, value="Instance")
ws.cell(row=1, column=C["de_v"], value="MPMRSGAP")
ws.cell(row=1, column=C["mc_v"], value="MRGAP")

groups = [
    ("DE", "de_v", "de_g"),
    ("Classic LBBD", "lb_v", "lb_rde"),
    ("NLBBD", "nl_v", "nl_rde"),
    ("SA+GA", "sh_v", "sh_g"),
    ("SAA", "saa_v", "saa_gh"),
    ("Benchmarks", "sp", "evpi"),
    ("CPLEX", "mc_v", "mc_g"),
    ("GA", "mg_v", "mg_g"),
]
for title, first, last in groups:
    ws.cell(row=2, column=C[first], value=title)
    ws.merge_cells(start_row=2, start_column=C[first], end_row=2, end_column=C[last])

sub_headers = {
    "de_v": "Value", "de_t": "Time", "de_g": "Gap",
    "lb_v": "Value", "lb_t": "Time", "lb_g": "Gap (LBBD)", "lb_rde": "Gap (DE)",
    "nl_v": "Value", "nl_t": "Time", "nl_g": "Gap (NLBBD)", "nl_rde": "Gap (DE)",
    "sh_v": "Value", "sh_t": "Time", "sh_g": "Gap (max exact)",
    "sp": "SP", "ev": "EV", "eev": "EEV", "vss": "VSS", "ws": "WS", "evpi": "EVPI",
    "saa_v": "Value", "saa_t": "Time", "saa_g": "Gap (max exact)", "saa_gh": "Gap (SA+GA)",
    "mc_v": "Value", "mc_t": "Time", "mc_g": "Gap",
    "mg_v": "Value", "mg_t": "Time", "mg_g": "Gap",
}
for key, text in sub_headers.items():
    ws.cell(row=3, column=C[key], value=text)

ws.merge_cells("A1:A3")
ws.merge_cells(start_row=1, start_column=C["de_v"], end_row=1, end_column=C["evpi"])
ws.merge_cells(start_row=1, start_column=C["mc_v"], end_row=1, end_column=C["mg_g"])

thin = Side(style="thin")
border = Border(left=thin, right=thin, top=thin, bottom=thin)

for row in ws.iter_rows(min_row=1, max_row=3, min_col=1, max_col=LAST_COL):
    for cell in row:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border


# ============================================================
# DATA ROWS
# ============================================================

start_row = 4

for r, instance_name in enumerate(sorted(instances.keys()), start=start_row):
    d = instances[instance_name]
    ws.cell(row=r, column=1, value=instance_name)

    def put(key, value):
        if value is not None:
            ws.cell(row=r, column=C[key], value=value)

    def put_formula(key, formula):
        ws.cell(row=r, column=C[key], value=formula)

    # ---- DE ----
    if d["de"] is not None:
        s = get_section(d["de"], "deterministic_equivalent", "de")
        put("de_v", get_value(s, "objective"))
        put("de_t", get_value(s, "time_sec"))
        put("de_g", get_value(s, "gap", 0))

    de_v, lb_v, nl_v, sh_v, saa_v = (ref(k, r) for k in ("de_v", "lb_v", "nl_v", "sh_v", "saa_v"))
    ref_max = f"MAX({de_v},{lb_v},{nl_v})"   # empty cells are ignored by MAX

    # ---- Classic LBBD ----
    if d["lbbd"] is not None:
        s = get_section(d["lbbd"], "classic_lbbd")
        put("lb_v", get_value(s, "objective"))
        put("lb_t", get_value(s, "time_sec"))
        put("lb_g", get_value(s, "gap", 0))
        if d["de"] is not None:
            put_formula("lb_rde", f'=IFERROR(({de_v}-{lb_v})/{de_v},"")')

    # ---- NLBBD ----
    if d["nlbbd"] is not None:
        s = get_section(d["nlbbd"], "nlbbd", "nested_logic_based_benders", "nested_logic_benders")
        put("nl_v", get_value(s, "objective"))
        put("nl_t", get_value(s, "time_sec"))
        put("nl_g", get_value(s, "gap", 0))
        if d["de"] is not None:
            put_formula("nl_rde", f'=IFERROR(({de_v}-{nl_v})/{de_v},"")')

    # ---- SA+GA ----
    if d["heuristic"] is not None:
        s = get_section(d["heuristic"], "heuristic")
        put("sh_v", get_value(s, "objective"))
        put("sh_t", get_value(s, "time_sec"))
        put_formula("sh_g", f'=IFERROR(({ref_max}-{sh_v})/{ref_max},"")')

    # ---- SAA ----
    if d["saa"] is not None:
        s = get_section(d["saa"], "saa")
        put("saa_v", get_value(s, "objective_estimate", get_value(s, "objective")))
        put("saa_t", get_value(s, "time_sec"))
        put_formula("saa_g", f'=IFERROR(({ref_max}-{saa_v})/{ref_max},"")')
        if d["heuristic"] is not None:
            put_formula("saa_gh", f'=IFERROR(({sh_v}-{saa_v})/{sh_v},"")')

    # ---- Benchmarks: SP, EV, EEV, VSS, WS, EVPI (values only) ----
    sp_args = [de_v, lb_v, nl_v, sh_v] + ([saa_v] if INCLUDE_SAA_IN_SP else [])
    put_formula("sp", f'=IF(COUNT({",".join(sp_args)})=0,"",MAX({",".join(sp_args)}))')

    if d["ev"] is not None:
        ev_sec = get_section(d["ev"], "expected_value")
        eev_sec = get_section(d["ev"], "eev")
        put("ev", get_value(ev_sec, "objective"))
        put("eev", get_value(eev_sec, "value"))   # null (infeasible / not evaluated) -> blank

    if d["ws"] is not None:
        ws_sec = get_section(d["ws"], "wait_and_see")
        # expected_value == WS when all scenarios are optimal; otherwise use the valid upper bound
        if get_value(ws_sec, "all_optimal", False):
            put("ws", get_value(ws_sec, "expected_value"))
        else:
            put("ws", get_value(ws_sec, "upper_bound", get_value(ws_sec, "expected_value")))

    sp_c, eev_c, ws_c = ref("sp", r), ref("eev", r), ref("ws", r)
    put_formula("vss", f'=IF(OR({sp_c}="",{eev_c}=""),"",{sp_c}-{eev_c})')
    put_formula("evpi", f'=IF(OR({sp_c}="",{ws_c}=""),"",{ws_c}-{sp_c})')

    # ---- MRGAP / CPLEX ----
    if d["nlbbd"] is not None:
        s = get_section(d["nlbbd"], "mrgap")
        put("mc_v", get_value(s, "objective"))
        put("mc_t", get_value(s, "time_sec"))
        put("mc_g", get_value(s, "gap", 0))

    # ---- MRGAP / GA ----
    if d["heuristic"] is not None:
        s = get_section(d["heuristic"], "mrgap")
        put("mg_v", get_value(s, "objective"))
        put("mg_t", get_value(s, "time_sec"))
        if d["nlbbd"] is not None:
            mc, mg = ref("mc_v", r), ref("mg_v", r)
            put_formula("mg_g", f'=IFERROR(({mg}-{mc})/{mc},"")')


# ============================================================
# NUMBER & DATA FORMATTING
# ============================================================

value_keys = ["de_v", "lb_v", "nl_v", "sh_v", "sp", "ev", "eev", "vss", "ws", "evpi",
              "saa_v", "mc_v", "mg_v"]
time_keys = ["de_t", "lb_t", "nl_t", "sh_t", "saa_t", "mc_t", "mg_t"]
gap_keys = ["de_g", "lb_g", "lb_rde", "nl_g", "nl_rde", "sh_g", "saa_g", "saa_gh", "mc_g", "mg_g"]

for row in range(4, ws.max_row + 1):
    for k in value_keys + time_keys:
        ws.cell(row=row, column=C[k]).number_format = "0.000000"
    for k in gap_keys:
        ws.cell(row=row, column=C[k]).number_format = "0.00%"

for row in ws.iter_rows(min_row=4, max_row=ws.max_row, min_col=1, max_col=LAST_COL):
    for cell in row:
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = border

ws.column_dimensions["A"].width = 28
for col in range(2, LAST_COL + 1):
    ws.column_dimensions[L(col)].width = 15

for rr in (1, 2, 3):
    ws.row_dimensions[rr].height = 22

ws.freeze_panes = "B4"

wb.save(OUTPUT_FILE)

print()
print("=" * 60)
print("Excel summary created successfully.")
print(f"Output: {OUTPUT_FILE}")
print(f"Instances: {len(instances)}")
print("=" * 60)
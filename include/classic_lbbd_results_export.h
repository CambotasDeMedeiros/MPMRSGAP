// classic_lbbd_results_export.h
// -----------------------------------------------------------------------
// Serializes a run_classic_lbbd() RunResult to
// <output_dir>/<instance_name>_classic_<solver_name>.json -- a different filename
// from write_results_json's own <instance_name>.json (results_export.h),
// heuristic_results_export's <instance_name>_heuristic.json, and
// deterministic_equivalent_results_export's
// <instance_name>_deterministic_equivalent.json, so all four pipelines
// can be run against the same instance name without overwriting one
// another.
//
// Mirrors write_results_json's shape (instance/agent_period, a summary
// block here labeled "classic_lbbd", the MRGAP warm-start block, and the
// winning assignment) but DELIBERATELY OMITS the per-scenario
// "scenarios" block write_results_json includes: LevelZeroSubproblem
// (classic_lbbd_subproblem.h) does not currently expose each
// scenario-tree node's own solved w back to the caller -- only each
// branch's aggregate objective, which is all the Benders cuts need.
// Reconstructing full per-scenario reassignments would need that class
// extended to record/return its own per-node w, a possible follow-up,
// not silently faked here (same reasoning sa_ga_results_export's 
// <instance_name>_heuristic.json ... (delete the 'same reasoning' remark).
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"
#include "../include/results_export.h"
#include <string>

void write_classic_lbbd_results_json(const Instance& instance, const std::string& instance_name,
    const RunResult& result, const std::string& output_dir = "output");

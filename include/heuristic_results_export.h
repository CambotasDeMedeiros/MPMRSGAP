// heuristic_results_export.h
// -----------------------------------------------------------------------
// Serializes a HeuristicRunnerResult (heuristic_runner.h) to
// <output_dir>/<instance_name>_heuristic.json -- deliberately a
// DIFFERENT filename than write_results_json's own
// <output_dir>/<instance_name>.json (results_export.h), so running both
// the exact Nested-LBBD pipeline and this heuristic on the same
// instance name never overwrites one output with the other.
//
// Mirrors write_results_json's shape as closely as the heuristic's own
// output allows:
//   - a summary block (feasible, revenue, recourse_cost, objective_value,
//     outer_rounds_run, cache_size, time_sec)
//   - the MRGAP warm-start block (assignment + a revenue-only objective
//     computed directly from mrgap_x, since HeuristicRunnerResult
//     doesn't separately store it -- see .cpp's revenue_of() -- + time_sec)
//   - the best TRUE-evaluated assignment found (mirrors "MPMRSGAP
//     assignment" in write_results_json)
//
// DELIBERATELY OMITTED, unlike write_results_json: a per-scenario
// "scenarios" block (ScenarioSolution list with w/gamma per root-to-leaf
// path). ga_recourse::RecourseEstimator solves per NODE, not per leaf
// scenario, and does not currently expose each node's own w decision
// back to the caller (see ga_heuristic.h -- RecourseEstimator only
// returns the aggregate rho-weighted total cost). Reconstructing full
// per-scenario reassignments would need RecourseEstimator itself
// extended to record per-node outbound decisions -- a possible
// follow-up, not silently faked here.
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"
#include "../include/heuristic_runner.h"
#include <string>

void write_heuristic_results_json(const Instance& instance, const std::string& instance_name,
    const HeuristicRunnerResult& result, const std::string& output_dir = "output");
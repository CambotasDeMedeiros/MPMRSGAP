// results_export.h
// -----------------------------------------------------------------------
// Serializes a run_nested_lbbd() RunResult to output/<instance_name>_nlbbd_<solver_name>.json
// (e.g. instance_nlbbd_nlbbd-p-ws.json). Other pipelines use their own exporters and 
// filenames (see classic_lbbd_results_export.h, deterministic_equivalent_results_export.h,
// sa_ga_results_export.h, saa_results_export.h, ws_results_export.h, ev_results_export.h)., following
// the same per-pipeline-gets-its-own-filename convention as 
// results_export.h, deterministic_equivalent_results_export.h, sa_ga_results_export.h,
// and classic_lbbd_results_export.h -- so all of these can be run against
// the same instance name without overwriting one another:
//
//   <output_dir>/<instance_name>_nlbbd_<solver_name>.json.
// -----------------------------------------------------------------------

#pragma once
#include "../include/read_instance.h"
#include "../include/tree_solver.h"
#include <string>
#include <vector>

// Plain-data summary of one run_nested_lbbd() call, populated internally
// and (optionally) also handed back to the caller via run_nested_lbbd's
// out_result parameter.
struct RunResult {
    // NLBBD (the real, stochastic problem) outcome
    std::string solver_name = "";
    bool nlbbd_feasible = false;
    double nlbbd_objective = 0.0;   // true objective f(x*) - Q(x*), only meaningful if feasible
    double nlbbd_time_sec = 0.0;    // wall-clock time of the master/subproblem loop only (excludes MRGAP)
    int iterations = 0;
    double lb = 0.0;
    double ub = 0.0;
    double gap = 0.0;               // (ub - lb) / ub, 0 if ub == 0

    // Deterministic MRGAP warm-start outcome
    bool mrgap_feasible = false;
    double mrgap_objective = 0.0;
    double mrgap_time_sec = 0.0;

    // Deterministic-equivalent-only status flags
    bool proven_optimal = false;
    bool time_limit_hit = false;

    // Decision variables for the best NLBBD solution found
    std::vector<std::vector<double>> mpmrsgap_x;         // x[i][r], same convention as MasterSolution::x
    std::vector<ScenarioSolution> scenarios;     // per-leaf-scenario w (and gamma), from TreeSolver::per_scenario_solutions()

	// Decision variables for the best MRGAP solution found
	std::vector<std::vector<double>> mrgap_x;         // x[i][r], same convention as MasterSolution::x
};

// Serializes `result` (assignment x + per-scenario reassignments w and
// realized gamma, alongside the summary numbers) to
// <output_dir>/<instance_name>_nlbbd_<solver_name>.json. Creates output_dir if it doesn't
// exist. Called once per instance, right after run_nested_lbbd finishes
// for that instance -- so results accumulate incrementally, one file per
// instance, as a driver loop works through many instances (see
// main.cpp). A downstream Python script reads every JSON in output_dir
// and builds the Excel report from them.
void write_results_json(const Instance& instance, const std::string& instance_name,
    const RunResult& result, const std::string& output_dir = "output");
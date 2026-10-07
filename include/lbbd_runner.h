// ============================================================================
// lbbd_runner.h
// ============================================================================
// Entry point functions for all solver variants of the Multi-Period
// Multi-Resource Stochastic Generalized Assignment Problem (MPMRSGAP).
//
// This module orchestrates the full solving pipeline:
// 1. Read instance from file (instances/<name>.txt)
// 2. (Optional) Solve deterministic MRGAP for warm start
// 3. Run outer Benders loop with the selected algorithm variant
// 4. Export results to JSON and print solution summary
//
// Supported algorithms:
// - run_nested_lbbd(): Exact, nested Benders decomposition
// - run_classic_lbbd(): Exact, 2-stage Benders decomposition
// - run_deterministic_equivalent(): Exact, monolithic stochastic MIP
// - '(See sa_ga_runner.h and saa_runner.h for the heuristic methods.)'
// ============================================================================
#pragma once

#include <string>
#include "../include/results_export.h"

// ============================================================================
// run_classic_lbbd: Classic 2-Stage Logic-Based Benders Decomposition
// ============================================================================
// Solves the MPMRSGAP using Classic (2-stage) LBBD for comparison.
// Decomposes only between master and aggregated recourse (vs. nested's
// per-level decomposition). Structurally identical to run_nested_lbbd except:
// - Recourse evaluation: solves each level-0 branch's remaining tree as ONE
//   monolithic MIP (ClassicLBBDSolver), instead of nested-Benders sweep
//   across levels (TreeSolver)
// - Trade-off: simpler algorithm, but often slower on large instances due
//   to per-branch MIP size growing exponentially with remaining jobs
//
// Parameters: identical to run_nested_lbbd
// Returns: 0 or 1 (same as run_nested_lbbd)
// Output: output/<instance_name>_classic_<solver_name>.json (no per-scenario details)
int run_classic_lbbd(const std::string& instance_name,
    const double time_limit_seconds,
    const bool active_pruning_condition,
    const bool active_warm_start,
	const bool active_lagrangian_cuts,
    const bool export_models,
    RunResult* out_result = nullptr);

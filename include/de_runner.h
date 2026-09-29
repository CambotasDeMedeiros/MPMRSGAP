// ============================================================================
// solver_runner.h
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
// - (See heuristic_runner.h for metaheuristic methods)
// ============================================================================
#pragma once

#include <string>
#include "../include/results_export.h"

// ============================================================================
// run_deterministic_equivalent: Monolithic Stochastic MIP Solver
// ============================================================================
// Solves the full stochastic problem as a single CPLEX MIP with all 2^nR
// scenarios and non-anticipativity constraints. Provides validation and
// benchmarking (guarantees optimality on small instances).
//
// LIMITATIONS:
// - Practical only for nR <= 20 (exponential in scenario count)
// - Use as validation for small instances or benchmarking vs. other methods
// - Memory and time grow as 2^nR, making it impractical for nR > 20
//
// Parameters:
//   instance_name (string): Instance filename prefix
//   time_limit_seconds (double): Wall-clock budget (<= 0.0 = no limit)
//
// Returns: 0 or 1 (same as run_nested_lbbd)
// Output: output/<instance_name>_de.json
int run_deterministic_equivalent(const std::string& instance_name,
    const double time_limit_seconds = 0.0,
    RunResult* out_result = nullptr);
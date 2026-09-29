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

int run_mrgap(const std::string& instance_name);
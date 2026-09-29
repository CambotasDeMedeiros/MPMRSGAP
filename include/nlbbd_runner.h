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
// run_nested_lbbd: Nested Logic-Based Benders Decomposition (Main Algorithm)
// ============================================================================
// Solves the MPMRSGAP using Nested LBBD: decomposes recursively via Benders
// cuts at each scenario-tree level. This is the main exact algorithm.
//
// Algorithm pipeline:
// 1. Load instance from instances/<instance_name>.txt
// 2. Solve deterministic MRGAP (if active_warm_start=true)
// 3. Loop: MasterProblem solve -> prune (if active_pruning_condition=true)
//    -> ScenarioTree build -> TreeSolver forward/backward sweep
//    -> extract recourse cost -> add Benders cut -> repeat
// 4. Print solution and export to output/<instance_name>.json
//
// Parameters:
//   instance_name (string): Instance filename prefix (e.g., "benchmark_2_05_3-1")
//   time_limit_seconds (double): Wall-clock seconds for entire solve
//       <= 0.0 means no limit (solve to convergence); checked at loop
//       boundaries, not within individual CPLEX solves
//   active_pruning_condition (bool): Enable RelaxedSubproblem pruning gate
//       before full tree solve (significant speed-up, no correctness impact)
//   active_warm_start (bool): Use MRGAP solution as master MIP start
//       (provides initial LB and often 10-50% faster convergence)
//   export_models (bool): Export CPLEX models to .lp files in output/
//       (use for debugging, inspecting model structure)
//   out_result (RunResult*): Optional pointer to receive result summary
//       (objective, bounds, iterations, timings, assignment, scenarios)
//
// Returns:
//   0 = normal completion (or time limit hit)
//   1 = instance infeasible (MRGAP found no feasible assignment)
//
// Output:
//   - Console: progress and final solution summary
//   - output/<instance_name>.json: detailed results
//   - output/master_*.lp, output/relaxed_*.lp, output/subproblem_*.lp
//     (if export_models=true)
int run_nested_lbbd(const std::string& instance_name,
    const double time_limit_seconds = 0.0,
    const bool active_pruning_condition = true,
    const bool active_warm_start = true,
    const bool export_models = false,
    RunResult* out_result = nullptr);

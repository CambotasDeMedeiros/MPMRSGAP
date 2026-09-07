// solver_wrapper.h
// -----------------------------------------------------------------------
// Wraps the entire Nested Logic-Based Benders Decomposition pipeline
// (read instance -> MRGAP warm start -> master/relaxed-pruning/tree-solve
// loop -> final print) into a single callable entry point, so main()
// only needs to pick an instance name and a couple of run-time options.
// -----------------------------------------------------------------------
#pragma once

#include <string>

// Runs the full Nested LBBD algorithm for the instance named
// `instance_name` (read via read_instance(), same "instances\\<name>.txt"
// convention as read_instance.cpp) and prints the final solution (or a
// message that no feasible x* was ever found) to stdout.
//
// export_models: when true, dumps every master/relaxed-subproblem/
// subproblem model built during the run to the "output" directory (see
// main.cpp's original export_models flag for the exact file naming),
// for debugging/inspection. Off by default.
//
// Returns 0 on a normal run, 1 if the instance's deterministic MRGAP
// warm-start problem itself is infeasible (in which case the real
// stochastic problem is reported infeasible too and nothing further is
// attempted) -- the same convention main() previously used as its own
// exit code.
int run_nested_lbbd(const std::string& instance_name, bool export_models = false);
// ============================================================================
// main.cpp
// ============================================================================
// Entry point for the Nested Logic-Based Benders Decomposition (NLBBD) solver
// and comparison methods for the Multi-Period Multi-Resource Stochastic
// Generalized Assignment Problem (MPMRSGAP).
//
// This file:
// 1. Defines the list of problem instances to solve
// 2. Configures solver options (pruning, warm-start, time limits, threading)
// 3. Instantiates and calls all solution methods for each instance:
//    - Nested Logic-Based Benders Decomposition (exact, nested cuts)
//    - Classic Logic-Based Benders Decomposition (exact, 2-stage)
//    - Deterministic Equivalent (exact, monolithic, for small instances only)
//    - Heuristic solver (metaheuristic: GA + Simulated Annealing)
//    - Wait-and-see bound (recourse optimized after realization)
//    - Expected Value Problem bound (deterministic, all jobs certain)
// 4. Manages threading and environment variable parsing
//
// CORE ASSUMPTIONS (must be satisfied by all instance files):
// - Agents MUST be sorted in non-decreasing order of starting period (t_i)
//
// OUTPUT:
// - Console: progress and final solution summary
// - JSON: output/<instance_name>.json with detailed results per solver
// - LP files (optional): export_models=true writes CPLEX .lp files
// ============================================================================
#include "../include/solver_runner.h"
#include "../include/heuristic_runner.h"
#include "../include/other_runners.h"
#include <vector>
#include <string>
#include <iostream>
#include <algorithm>
#include <cstdlib>
#include <thread>
#include "../include/constants.h"

// ============================================================================
// env_int: Read an integer environment variable
// ============================================================================
// Reads an integer environment variable and returns its value, or 0 if unset
// or invalid. Uses _dupenv_s on Windows/MSVC to avoid C4996 warning from getenv.
//
// Args:
//   name: Environment variable name (e.g., "SLURM_CPUS_PER_TASK")
//
// Returns:
//   Parsed integer value, or 0 if not found / invalid
// ============================================================================
static int env_int(const char* name) {
#ifdef _WIN32
	char* buffer = nullptr;
	size_t length = 0;
	int value = 0;
	if (_dupenv_s(&buffer, &length, name) == 0 && buffer != nullptr) {
		value = std::atoi(buffer);
		std::free(buffer);
	}
	return value;
#else
	const char* text = std::getenv(name);
	return text ? std::atoi(text) : 0;
#endif
}

int main() {
	// TO DO:
	// Update README. 
	// Update comments
	// Add the reassignment decisions in the export of the heuristic and LBBD
	// 
	// In NLBBD only branch when there is overassignement.
	// 
	// Start with good UB (solve the problem with the first scenario) - Does not leadto better results (i think)
	// 
	// Check if the heuristic doubles the size and slowly returns to normal.
	// 
	// check: Basic Inequalities: (min) WS <= SP <= EEV => (max) EEV <= SP <= WS
	// 
	// Improve the cuts:


	// ========================================================================
	// CONFIGURATION SECTION: Edit these settings to customize solver behavior
	// ========================================================================

	// List of benchmark instances to solve. Each name must correspond to a file
	// in instances/<name>.txt. The solver will run all selected methods on each
	// instance in sequence.
	std::vector<std::string> instance_names = {
		"benchmark_2_11_3-1",
		"benchmark_2_11_3-2",
		"benchmark_2_11_3-3",
		"benchmark_2_11_3-4",
		"benchmark_2_11_3-5",
	};

	// ---- Solver Option Flags ----

	// export_models: When true, exports CPLEX LP model files (.lp) for each
	// master problem, relaxed subproblem, and tree node solve to the output/
	// directory. Use for debugging model structure, constraint formulation,
	// and cut generation. Files are named:
	//   - master_*.lp, relaxed_*.lp, subproblem_*.lp, etc.
	// Default: false (set to true for detailed model inspection)
	const bool export_models = false;

	// active_pruning_condition: When true, enables the RelaxedSubproblem
	// pruning gate in NLBBD and Classic LBBD. The relaxed problem provides a
	// cheap upper bound on recourse cost; if relaxed_bound + master_objective
	// cannot beat the current incumbent, the master solution is pruned before
	// building the full scenario tree. Disabling pruning forces evaluation of
	// every master solution.
	// Default: true (pruning significantly reduces tree solves)
	const bool active_pruning_condition = true;

	// active_warm_start: When true, seeds the master problem with the solution
	// from solve_mrgap() (deterministic MRGAP: all jobs certain, all capacities
	// hard). This warm start provides an immediate feasible solution and initial
	// lower bound for the Benders loop. Disabling warm start forces the master
	// to start from scratch.
	// Default: true (warm start often provides 10-50% faster convergence)
	const bool active_warm_start = true;

	// ---- Time Limits (wall-clock, in seconds) ----

	// time_limit_seconds_exact: Wall-clock budget for exact solvers (NLBBD,
	// Classic LBBD, Deterministic Equivalent). The solver checks this limit at
	// natural loop boundaries (start of each outer round, start of pruning
	// iteration, before tree sweep). When time is exceeded, the run stops and
	// reports the best feasible solution found so far (no optimality guarantee).
	// Set to <= 0.0 for unlimited run time (solve to convergence).
	// Default: 3 hours (10800 seconds)
	const double time_limit_seconds_exact = 60 * 60 * 3;

	// time_limit_seconds_heuristic: Wall-clock budget for the heuristic solver
	// (GA + Simulated Annealing). Similar semantics as above.
	// Default: 10 minutes (600 seconds)
	const double time_limit_seconds_heuristic = 60 * 10;

	// ---- Parallelism ----

	// requested_threads: Number of worker threads for parallel operations:
	//   - 0: Auto-detect (uses SLURM_CPUS_PER_TASK if set, else all hardware threads)
	//   - 1: Fully sequential (use for timing benchmarks)
	//   - N > 1: Explicitly use N threads
	// Affects:
	//   - TreeSolver: parallel tree level solver
	//   - ClassicLBBDSolver: parallel branch solvers
	//   - GA: parallel fitness evaluations
	//   - MasterProblem/DeterministicEquivalent: CPLEX threading
	// Subproblem solvers always use 1 thread (set in constants.h).
	const int requested_threads = 0;

	// ======= Thread Setup =======
	{
		int t = requested_threads;
		if (t <= 0) {
			t = static_cast<int>(std::thread::hardware_concurrency());
			const int v = env_int("SLURM_CPUS_PER_TASK");
			if (v > 0) t = v;
		}
		t = std::max(1, t);
		worker_threads = t;          // Parallel tree/GA/Classic LBBD workers
		master_threads = t;          // Master problem and DE CPLEX threads
		n_threads = 1;               // Subproblem threads (keep serial for now)
		std::cout << "Using " << t << " thread(s).\n";
	}

	// Build a short solver name for console output (e.g., "NLBBD-P-WS")
	std::string short_name = "NLBBD";
	if (active_pruning_condition) {
		short_name += "-P";     // Pruning enabled
	} else {
		short_name += "-NP";    // Pruning disabled
	}
	if (active_warm_start) {
		short_name += "-WS";    // Warm start enabled
	} else {
		short_name += "-CS";    // Cold start
	}

	// ========================================================================
	// MAIN LOOP: Solve each instance with all solution methods
	// ========================================================================

	for (const auto& name : instance_names) {
		std::cout << "\n========== running instance: " << name << " ==========\n";

		// ===== Wait-and-See Bound =====
		// Lower bound: assume optimal recourse decisions after all job
		// realizations are known (perfect information). This represents the
		// best-case scenario for a given first-stage assignment.
		/*try {
			std::cout << "\n\n=== Wait-and-See (lower bound) ===\n";
			run_wait_and_see(name, 0.0, export_models);
		}
		catch (const std::exception& e) {
			std::cerr << "Wait-and-See failed for " << name << ": " << e.what() << "\n";
		}*/

		// ===== Expected Value Problem Bound =====
		// Upper bound: solve assuming all jobs materialize with certainty
		// (no stochasticity), then evaluate true recourse cost on that solution.
		// This represents ignoring uncertainty in the first stage.
		/*try {
			std::cout << "\n\n=== Expected Value Problem (upper bound) ===\n";
			run_expected_value_problem(name, 0.0, export_models);
		}
		catch (const std::exception& e) {
			std::cerr << "Expected Value Problem failed for " << name << ": " << e.what() << "\n";
		}*/

		// ===== Nested Logic-Based Benders Decomposition (Exact) =====
		// Main algorithm: decomposes recursively via Benders cuts at each
		// scenario-tree level. Produces bounds [LB, UB] with optimality gap.
		try {
			std::cout << "\n\n=== Nested Logic-Based Benders Decomposition - " 
				<< short_name << " (exact) ===\n";

			run_nested_lbbd(
				name,
				time_limit_seconds_exact,
				active_pruning_condition,
				active_warm_start,
				export_models
			);
		}
		catch (const std::exception& e) {
			std::cerr << "NLBBD failed for " << name << ": " << e.what() << "\n";
		}

		// ===== Classic Logic-Based Benders Decomposition (Exact) =====
		// Alternative: 2-stage decomposition. Solves each level-0 branch's
		// entire remaining tree as one monolithic MIP. Simpler but potentially
		// slower than nested approach on large instances.
		/*try {
			std::cout << "\n\n=== Classic Logic-Based Benders Decomposition (exact) ===\n";
			run_classic_lbbd(
				name,
				time_limit_seconds_exact,
				active_pruning_condition,
				active_warm_start,
				export_models
			);
		}
		catch (const std::exception& e) {
			std::cerr << "Classic LBBD failed for " << name << ": " << e.what() << "\n";
		}*/

		// ===== Deterministic Equivalent (Exact) =====
		// Validation method: solves full stochastic MIP with all 2^nR scenarios
		// and non-anticipativity constraints. Practical only for nR <= 20.
		// Used to verify correctness of other methods on small instances.
		/*try {
			std::cout << "\n\n=== Deterministic Equivalent (exact, monolithic) ===\n";
			run_deterministic_equivalent(name, time_limit_seconds_exact);
		}
		catch (const std::exception& e) {
			std::cerr << "Deterministic Equivalent failed for " << name << ": " << e.what() << "\n";
		}*/

		// ===== Heuristic Solver (GA + Simulated Annealing) =====
		// Metaheuristic pipeline: no CPLEX required (optional for recourse bounds).
		// Fast but no optimality guarantee. Useful for large instances where
		// exact methods are too slow.
		/*try {
			std::cout << "\n\n=== Heuristic Solver (GA + SA, no optimality guarantee) ===\n";
			run_heuristic(
				name,
				HeuristicRunnerParams(),
				time_limit_seconds_heuristic
			);
		}
		catch (const std::exception& e) {
			std::cerr << "Heuristic failed for " << name << ": " << e.what() << "\n";
		}*/
	}

	return 0;
}
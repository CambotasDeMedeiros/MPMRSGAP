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
#include "../include/mrgap_runner.h"
#include "../include/de_runner.h"
#include "../include/lbbd_runner.h"
#include "../include/nlbbd_runner.h"
#include "../include/sa_ga_runner.h"
#include "../include/saa_runner.h"
#include "../include/ws_runner.h"
#include "../include/ev_runner.h"
#include "../include/constants.h"
#include "../include/decomposition_stats.h"
#include <vector>
#include <string>
#include <iostream>
#include <algorithm>
#include <cstdlib>
#include <thread>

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

std::string make_short_name(const std::string name, const bool active_pruning_condition, const bool active_warm_start) {
	std::string short_name = name;
	if (active_pruning_condition) {
		short_name += "-P";
	}
	else {
		short_name += "-NP";
	}
	if (active_warm_start) {
		short_name += "-WS";
	}
	else {
		short_name += "-CS";
	}

	std::transform(short_name.begin(), short_name.end(), short_name.begin(),
		[](unsigned char c) { return std::tolower(c); });
	return short_name;
}

int main() {
	// TO DO:
	// Update README. 
	// Update comments
	// 
	// 
	// Optimize the parameters of the heuristic. 
	// Maybe solve the relaxed version of the problem with an heuristic and also the SAA.


	// ========================================================================
	// CONFIGURATION SECTION: Edit these settings to customize solver behavior
	// ========================================================================

	// List of benchmark instances to solve. Each name must correspond to a file
	// in instances/<name>.txt. The solver will run all selected methods on each
	// instance in sequence.
	std::vector<std::string> instance_types = {
		"benchmark_2_05_3-",
		//"benchmark_2_08_3-",
		//"benchmark_2_11_3-",
	};
	int phase = -1; // Change this variable to switch between phases (0, 1, 2, 3, or 4)

	//int phase, nN, nT, nR, nH; //parameters given by the user
	//std::string name = "inst_" << nN << "_" << nT << "_" << nR << "_" << nH << "-";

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

	// report_decomposition_stats: When true, NLBBD and Classic LBBD collect effort
	// statistics (master solves/cuts, relaxed-subproblem pruning, scenario-tree nodes,
	// subproblem solves, wall/CPU time per phase and per level) and write them to
	//   output/stats_<instance>_nlbbd_<config>.json   (nested LBBD)
	//   output/stats_<instance>_lbbd_<config>.json    (classic LBBD)
	// where <config> is e.g. "P-WS". Works on Windows and Linux. When false, nothing
	// is measured and no stats file is written (zero overhead).
	// Default: true (set to false for pure timing benchmarks).
	const bool report_decomposition_stats = true;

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
		collect_decomposition_stats = report_decomposition_stats;   // see decomposition_stats.h
		std::cout << "Using " << t << " thread(s).\n";
	}

	// Build a short solver name for console output (e.g., "NLBBD-P-WS")
	// (-P / -NP: pruning on/off, -WS / -CS: warm start / cold start; same rule the
	// runners store in the JSON output as "short_name".)

	std::string short_name_nllbd = make_short_name("NLBBD", active_pruning_condition, active_warm_start);
	std::string short_name_lbbd = make_short_name("LBBD", active_pruning_condition, active_warm_start);

	for (const auto& name : instance_types) {
		for (int instance_index = 1; instance_index <= 5; ++instance_index) {
			std::string full_name = name + std::to_string(instance_index);

			full_name = "benchmark_2_2_27_3-1";
			//std::cout << "\n\n\n\n========== running instance: " << full_name << " ==========\n";
			//std::string short_name = make_short_name("LBBD", true, true);
			//std::cout << "\n\n=== " << short_name_lbbd << " ===\n";
			//try {
			//	run_classic_lbbd(
			//		full_name,
			//		time_limit_seconds_exact,
			//		true,
			//		true,
			//		export_models
			//	);
			//}
			//catch (const std::exception& e) {
			//	std::cerr << "Classic LBBD failed for " << full_name << ": " << e.what() << "\n";
			//}
			//short_name = make_short_name("NLBBD", true, true);
			//std::cout << "\n\n=== " << short_name << " ===\n";
			//try {
			//	run_nested_lbbd(
			//		full_name,
			//		time_limit_seconds_exact,
			//		true,
			//		true,
			//		export_models
			//	);
			//}
			//catch (const std::exception& e) {
			//	std::cerr << "NLBBD failed for " << full_name << ": " << e.what() << "\n";
			//}
			try {
				run_heuristic(
					full_name,
					HeuristicRunnerParams(),
					time_limit_seconds_heuristic
				);
			}
			catch (const std::exception& e) {
				std::cerr << "Heuristic failed for " << full_name << ": " << e.what() << "\n";
			}
			std::cout << "\n\n=== SAA ===\n";
			try {
				run_SAA(
					full_name,
					time_limit_seconds_heuristic
				);
			}
			catch (const std::exception& e) {
				std::cerr << "SAA failed for " << full_name << ": " << e.what() << "\n";
			}
			break;
		}
		break;
	}




	//switch (phase) {
	//case 0:
	//	for (const auto& name : instance_types) {
	//		for (int instance_index = 1; instance_index <= 5; ++instance_index) {
	//			std::string full_name = name + std::to_string(instance_index);
	//			std::cout << "\n\n\n\n========== running instance: " << full_name << " ==========\n";
	//			std::cout << "\n\n=== MRGAP ===\n";
	//			try {
	//				run_mrgap(full_name);
	//			}
	//			catch (const std::exception& e) {
	//				std::cerr << "MRGAP failed for " << full_name << ": " << e.what() << "\n";
	//			}
	//		}
	//	}
	//	break;
	//case 1:
	//	//Phase 1 : LBBD - P - WS, LBBD - P - CS, LBBD - NP - WS, LBBD - NP - CS, NLBBD - P - WS, NLBBD - P - CS, NLBBD - NP - WS, NLBBD - NP - CS(identify the best configuration for each method)
	//	for (const auto& name : instance_types) {
	//		for (int instance_index = 1; instance_index <= 5; ++instance_index) {
	//			std::string full_name = name + std::to_string(instance_index);
	//			std::cout << "\n\n\n\n========== running instance: " << full_name << " ==========\n";
	//			for (bool pruning : { true, false }) {
	//				for (bool warm_start : { true, false }) {
	//					std::string short_name = make_short_name("LBBD", pruning, warm_start);
	//					std::cout << "\n\n=== " << short_name << " ===\n";
	//					try {
	//						run_classic_lbbd(
	//							full_name,
	//							time_limit_seconds_exact,
	//							pruning,
	//							warm_start,
	//							export_models
	//						);
	//					}
	//					catch (const std::exception& e) {
	//						std::cerr << "Classic LBBD failed for " << full_name << ": " << e.what() << "\n";
	//					}
	//					short_name = make_short_name("NLBBD", pruning, warm_start);
	//					std::cout << "\n\n=== " << short_name << " ===\n";
	//					try {
	//						run_nested_lbbd(
	//							full_name,
	//							time_limit_seconds_exact,
	//							pruning,
	//							warm_start,
	//							export_models
	//						);
	//					}
	//					catch (const std::exception& e) {
	//						std::cerr << "NLBBD failed for " << full_name << ": " << e.what() << "\n";
	//					}
	//				}
	//			}
	//		}
	//	}
	//	break;

	//case 2:

	//	// Phase 2: DE, LBBD-P-WS, NLBBD-P-WS, Heuristic, SAA (identify the best method for each instance), WS, EV (wait and see and expected value problem bounds for comparison)
	//	for (const auto& name : instance_types) {
	//		for (int instance_index = 1; instance_index <= 5; ++instance_index) {
	//			std::string full_name = name + std::to_string(instance_index);
	//			std::cout << "\n\n\n\n========== running instance: " << full_name << " ==========\n";
	//			std::cout << "\n\n=== DE ===\n";
	//			try {
	//				run_deterministic_equivalent(full_name, time_limit_seconds_exact);
	//			}
	//			catch (const std::exception& e) {
	//				std::cerr << "Deterministic Equivalent failed for " << full_name << ": " << e.what() << "\n";
	//			}
	//			std::cout << "\n\n=== LBBD-P-WS ===\n";
	//			try {
	//				run_classic_lbbd(
	//					full_name,
	//					time_limit_seconds_exact,
	//					active_pruning_condition,
	//					active_warm_start,
	//					export_models
	//				);
	//			}
	//			catch (const std::exception& e) {
	//				std::cerr << "Classic LBBD failed for " << full_name << ": " << e.what() << "\n";
	//			}
	//			std::cout << "\n\n=== NLBBD-P-WS ===\n";
	//			try {
	//				run_nested_lbbd(
	//					full_name,
	//					time_limit_seconds_exact,
	//					active_pruning_condition,
	//					active_warm_start,
	//					export_models
	//				);
	//			}
	//			catch (const std::exception& e) {
	//				std::cerr << "NLBBD failed for " << full_name << ": " << e.what() << "\n";
	//			}
	//			std::cout << "\n\n=== Heuristic ===\n";
	//			try {
	//				run_heuristic(
	//					full_name,
	//					HeuristicRunnerParams(),
	//					time_limit_seconds_heuristic
	//				);
	//			}
	//			catch (const std::exception& e) {
	//				std::cerr << "Heuristic failed for " << full_name << ": " << e.what() << "\n";
	//			}
	//			std::cout << "\n\n=== SAA ===\n";
	//			try {
	//				run_SAA(
	//					full_name,
	//					time_limit_seconds_heuristic
	//				);
	//			}
	//			catch (const std::exception& e) {
	//				std::cerr << "SAA failed for " << full_name << ": " << e.what() << "\n";
	//			}
	//			std::cout << "\n\n=== WS ===\n";
	//			try {
	//				run_wait_and_see(full_name, 0.0, export_models);
	//			}
	//			catch (const std::exception& e) {
	//				std::cerr << "Wait-and-See failed for " << full_name << ": " << e.what() << "\n";
	//			}
	//			std::cout << "\n\n=== EV ===\n";
	//			try {
	//				run_expected_value_problem(full_name, 0.0, export_models);
	//			}
	//			catch (const std::exception& e) {
	//				std::cerr << "Expected Value Problem failed for " << full_name << ": " << e.what() << "\n";
	//			}
	//		}
	//	}
	//	break;

	//case 3:
	//	// Phase 3: LBBD-P-WS, NLBBD-P-WS, Heuristic, SAA (factorial analysis of the best methods)
	//	for (const auto& name : instance_types) {
	//		for (int instance_index = 1; instance_index <= 5; ++instance_index) {
	//			std::string full_name = name + std::to_string(instance_index);
	//			std::cout << "\n\n\n\n========== running instance: " << full_name << " ==========\n";
	//			std::cout << "\n\n=== LBBD-P-WS ===\n";
	//			try {
	//				run_classic_lbbd(
	//					full_name,
	//					time_limit_seconds_exact,
	//					active_pruning_condition,
	//					active_warm_start,
	//					export_models
	//				);
	//			}
	//			catch (const std::exception& e) {
	//				std::cerr << "Classic LBBD failed for " << full_name << ": " << e.what() << "\n";
	//			}
	//			std::cout << "\n\n=== NLBBD-P-WS ===\n";
	//			try {
	//				run_nested_lbbd(
	//					full_name,
	//					time_limit_seconds_exact,
	//					active_pruning_condition,
	//					active_warm_start,
	//					export_models
	//				);
	//			}
	//			catch (const std::exception& e) {
	//				std::cerr << "NLBBD failed for " << full_name << ": " << e.what() << "\n";
	//			}
	//			std::cout << "\n\n=== Heuristic ===\n";
	//			try {
	//				run_heuristic(
	//					full_name,
	//					HeuristicRunnerParams(),
	//					time_limit_seconds_heuristic
	//				);
	//			}
	//			catch (const std::exception& e) {
	//				std::cerr << "Heuristic failed for " << full_name << ": " << e.what() << "\n";
	//			}
	//			std::cout << "\n\n=== SAA ===\n";
	//			try {
	//				run_SAA(
	//					full_name,
	//					time_limit_seconds_heuristic
	//				);
	//			}
	//			catch (const std::exception& e) {
	//				std::cerr << "SAA failed for " << full_name << ": " << e.what() << "\n";
	//			}
	//		}
	//	}
	//	break;

	//case 4:

	//	// Phase 4: NLBBD-P-WS (sensitivity analysis of a subset of instances)
	//	for (const auto& name : instance_types) {
	//		for (int instance_index = 1; instance_index <= 5; ++instance_index) {
	//			std::string full_name = name + std::to_string(instance_index);
	//			std::cout << "\n\n\n\n========== running instance: " << full_name << " ==========\n";
	//			std::cout << "\n\n=== NLBBD-P-WS ===\n";
	//			try {
	//				run_nested_lbbd(
	//					full_name,
	//					time_limit_seconds_exact,
	//					active_pruning_condition,
	//					active_warm_start,
	//					export_models
	//				);
	//			}
	//			catch (const std::exception& e) {
	//				std::cerr << "NLBBD failed for " << full_name << ": " << e.what() << "\n";
	//			}
	//		}
	//	}
	//	break;
	//default:
	//	std::cerr << "Invalid phase\n";
	//	break;
	//}

	return 0;
}
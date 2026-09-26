// Nested_Logic-Based_Benders_Decomposition.cpp : This file contains the 'main' function. Program execution begins and ends there.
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

// Reads an integer environment variable (0 if unset/invalid). Uses _dupenv_s on
// Windows/MSVC, where getenv triggers warning C4996.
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
	// instance "benchmark_2_11_3-2", the DE and the NLBBD return two different values
	// Add the reassignment decisions in the export of the heuristic and LBBD
	// 
	// In NLBBD only branch when there is overassignement.
	// 
	// Improve the cuts:

	// CORE ASSUMPTIONS:
	// The agents must be sorted, in the instance file, in an non-decreasing order of starting period.

	// POSSIBLE FUTURE WORK:
	// - Study other improvement strategies to improve the performance of the code.

	// ============== CONFIGURATION OPTIONS ==============

	// bool export_models:
	// Optional, off by default: if true, the solver will export the models
	// it builds to .lp files in the current working directory. 
	// See TreeSolver::set_export_models() / tree_solver.h.

	// bool active_pruning_condition:
	// Optional, on by default: if true, activates the pruning condition in
	// the NLBBD. See solver_runner.h

	// bool active_warm_start:
	// Optional, on by default: If true, activates the warm starting with 
	// the MRGAP solution. The MRGAP provides the worst-case solution, 
	// which is a valid LB. See mrgap.h

	// double time_limit_seconds:
	// Wall-clock budget for the whole run, in seconds. <= 0.0 means no
	// limit (run to convergence/exhaustion as before). See
	// solver_runner.h's time_limit_seconds doc for exactly where this is
	// checked and what happens when it's hit.


	// ==================================================

	std::vector<std::string> instance_names = {
		"benchmark_2_05_3-1",
		"benchmark_2_11_3-2",
		"benchmark_2_05_3-3",
		"benchmark_2_05_3-4",
		"benchmark_2_05_3-5",
	};

	const bool export_models = false;
	const bool active_pruning_condition = true;
	const bool active_warm_start = true;
	const double time_limit_seconds_exact = 60 * 60 * 3;
	const double time_limit_seconds_heuristic = 60 * 10;

	// Number of threads to use. 1 = fully sequential (use this for timing
	// benchmarks); 0 = auto (SLURM_CPUS_PER_TASK if set, otherwise all
	// hardware threads). Drives worker_threads (parallel tree sweep / parallel
	// GA / parallel classic-LBBD branch solves) and the CPLEX threads of the
	// master problem and the deterministic equivalent. Subproblem CPLEX
	// threads stay at 1 (see constants.h).
	const int requested_threads = 0;
	{
		int t = requested_threads;
		if (t <= 0) {
			t = static_cast<int>(std::thread::hardware_concurrency());
			const int v = env_int("SLURM_CPUS_PER_TASK");
			if (v > 0) t = v;
		}
		t = std::max(1, t);
		worker_threads = t;
		master_threads = t;
		n_threads = 1;
		std::cout << "Using " << t << " thread(s).\n";
	}

	std::string short_name = "NLBBD";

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

	for (const auto& name : instance_names) {
		std::cout << "\n========== running instance: " << name << " ==========\n";

		// ===================== MRGAP =====================
		// used only to verify if an instance admists feasible solution
		/*std::cout << "\nMRGAP\n";
		run_mrgap(name);*/

		// ================= Wait And See =================
		try {
			std::cout << "\n\n=== nWait and See ===\n";

			run_wait_and_see(name, 0.0, export_models);
		}
		catch (const std::exception& e) {
			std::cerr << "WS failed for " << name << ": " << e.what() << "\n";
		}

		// ============ Expected Value Problem ============
		try {
			std::cout << "\n\n=== Expected Value Problem ===\n";

			run_expected_value_problem(name, 0.0, export_models);
		}
		catch (const std::exception& e) {
			std::cerr << "EVP failed for " << name << ": " << e.what() << "\n";
		}

		// ===================== NLBBD =====================
		try {
			std::cout << "\n\n=== Nested Logic-Based Benders Decomposition using the Fast-Forward Heuristic - "
				<< short_name << " ===\n";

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

		// ================= CLASSIC LBBD =================
		try {
			std::cout << "\n\n=== Classic Logic-Based Benders Decomposition ===\n";
		
			run_classic_lbbd(name, time_limit_seconds_exact, active_pruning_condition, active_warm_start, export_models);
		
		}
		catch (const std::exception& e) {
			std::cerr << "Classic LBBD failed for " << name << ": " << e.what() << "\n";
		}

		// ============ DETERMINISTIC EQUIVALENT ============
		try {
			std::cout << "\n\n=== Deterministic Equivalent ===\n";
			run_deterministic_equivalent(name, time_limit_seconds_exact);
		}
		catch (const std::exception& e) {
			std::cerr << "Deterministic Equivalent failed for "
				<< name << ": " << e.what() << "\n";
		}

		// ================ HEURISTIC SOLVER ================
		try {
			std::cout << "\n\n=== Heuristic ===\n";
			run_heuristic(
				name,
				HeuristicRunnerParams(),
				time_limit_seconds_heuristic
			);
		}
		catch (const std::exception& e) {
			std::cerr << "Heuristic failed for "
				<< name << ": " << e.what() << "\n";
		}
	}

	return 0;
}
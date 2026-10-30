// ============================================================================
// main.cpp
// ============================================================================
// Entry point for the Nested Logic-Based Benders Decomposition (NLBBD) solver
// and comparison methods for the Multi-Period Multi-Resource Stochastic
// Generalized Assignment Problem (MPMRSGAP).
//
// This file:
// 1. Defines the list of problem instances to solve (one instance class per
//    call, selected by command-line arguments; 5 instances per class)
// 2. Configures solver options (pruning, warm-start, time limits, threading)
// 3. Instantiates and calls all solution methods for each instance:
//    - Nested Logic-Based Benders Decomposition (exact, nested cuts)
//    - Classic Logic-Based Benders Decomposition (exact, 2-stage)
//    - Deterministic Equivalent (exact, monolithic, for small instances only)
//    - Heuristic solver (metaheuristic: GA + Simulated Annealing), run 3 times
//      per instance, only the best run is kept in the output folder
//    - Wait-and-see bound (recourse optimized after realization)
//    - Expected Value Problem bound (deterministic, all jobs certain)
// 4. Manages threading and environment variable parsing
//
// USAGE:
//   --phase P --nN N --nT T --nR R --nH H --prob PROB [--index K]
//   --index 0 (default) runs instances 1..5 of the class, --index K only K.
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
#include "../include/read_instance.h"
#include <ilcplex/ilocplex.h>
#include <vector>
#include <string>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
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

// ============================================================================
// Command-line arguments
// ============================================================================
struct Args {
	int phase = 1;
	int nN = 2, nT = 2, nR = 10, nH = 3;
	std::string prob = "Mixed";              // e.g. "Low", "Moderate", "High", "Mixed"
	int index = 0;                 // 0 = run instances 1..5, k = only instance k
};

// Zero-pads a number to at least 2 digits (3 -> "03", 20 -> "20", 120 -> "120").
static std::string two_digits(int v) {
	return (v < 10 ? "0" : "") + std::to_string(v);
}

static std::string instance_name(const Args& a, int k) {   // must match your generator's file names
	return "inst_" + two_digits(a.nN) + "_" + two_digits(a.nT) + "_" +
		two_digits(a.nR) + "_" + two_digits(a.nH) + "_" + a.prob + "-" +
		std::to_string(k);
}

static Args parse_args(int argc, char** argv) {
	Args a;
	for (int i = 1; i < argc; i += 2) {
		if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[i]);
		const std::string k = argv[i], v = argv[i + 1];
		if (k == "--phase") a.phase = std::stoi(v);
		else if (k == "--nN") a.nN = std::stoi(v);
		else if (k == "--nT") a.nT = std::stoi(v);
		else if (k == "--nR") a.nR = std::stoi(v);
		else if (k == "--nH") a.nH = std::stoi(v);
		else if (k == "--prob") a.prob = v;
		else if (k == "--index") a.index = std::stoi(v);
		else throw std::runtime_error("unknown arg " + k);
	}
	if (a.phase < 0 || a.phase > 4) throw std::runtime_error("--phase must be 0..4");
	if (a.nN <= 0 || a.nT <= 0 || a.nR <= 0 || a.nH <= 0 || a.prob.empty())
		throw std::runtime_error("--nN --nT --nR --nH --prob are required");
	if (a.index < 0 || a.index > 5) throw std::runtime_error("--index must be 0..5");
	return a;
}

// ============================================================================
// run_heuristic_best_of: run the SA+GA heuristic several times, keep the best
// ============================================================================
// Runs run_heuristic() `repetitions` times (each run seeds itself from
// std::random_device, so the runs are independent). Every run writes
// output/<name>_heuristic.json, overwriting the previous one; at the end the
// JSON is rewritten from the run with the highest objective (revenue -
// recourse), so the output folder contains ONLY the best run's file.
// time_limit is the wall-clock budget of EACH run.
// ============================================================================
static void run_heuristic_best_of(const std::string& name, double time_limit, int repetitions) {
	HeuristicRunnerResult best;
	bool have_best = false;

	for (int rep = 1; rep <= repetitions; ++rep) {
		std::cout << "\n--- heuristic run " << rep << "/" << repetitions << " ---\n";
		HeuristicRunnerResult r;
		try {
			run_heuristic(name, HeuristicRunnerParams(), time_limit, &r);
		}
		catch (const std::exception& e) {
			std::cerr << "Heuristic run " << rep << " failed for " << name << ": " << e.what() << "\n";
			continue;
		}
		if (r.feasible && (!have_best || r.objective_value > best.objective_value)) {
			best = r;
			have_best = true;
		}
	}

	if (have_best) {
		std::cout << "\n[heuristic best-of-" << repetitions << "] objective = "
			<< best.objective_value << "\n";
		// The last run's file is on disk; replace it with the best run's file.
		write_heuristic_results_json(read_instance(name), name, best);
	}
	else {
		std::cerr << "[heuristic] no feasible run for " << name << "\n";
	}
}

int main(int argc, char** argv) {
	std::cout << std::unitbuf;   // flush every write so SLURM logs are readable while running

	Args a;
	try {
		a = parse_args(argc, argv);
	}
	catch (const std::exception& e) {
		std::cerr << "Argument error: " << e.what() << "\n"
			<< "Usage: --phase P --nN N --nT T --nR R --nH H --prob PROB [--index K]\n";
		return 2;
	}
	// ========================================================================
	// CONFIGURATION SECTION: Edit these settings to customize solver behavior
	// ========================================================================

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

	// active_lagrangian_cuts: When true, NLBBD and Classic LBBD add Lagrangian Benders cuts
	// (see lagrangian.h):
	//   - master (both methods): after every RelaxedSubproblem solve (or, with pruning off, for
	//     every master x*), a cut  sum_k theta_k >= intercept + sum_ir slope_ir x_ir  built from
	//     the LP duals of the all-ones relaxation. Valid for every x, so it also cuts away x's
	//     the master has not generated yet.
	//   - nested subproblems (NLBBD only): before a non-trivial node is solved, one cut per
	//     child theta, linear in the node's own reassignment variables w.
	// The Classic LBBD branch subproblems are monolithic MIPs without thetas, so they have
	// nothing to cut. Result files/stats get the suffix "-l" (e.g. nlbbd-p-ws-l).
	// Default: true.
	const bool active_lagrangian_cuts = false;

	// report_decomposition_stats: When true, NLBBD and Classic LBBD collect effort
	// statistics (master solves/cuts, relaxed-subproblem pruning, scenario-tree nodes,
	// subproblem solves, wall/CPU time per phase and per level) and write them to
	//   output/stats_<instance>_nlbbd_<config>.json   (nested LBBD)
	//   output/stats_<instance>_lbbd_<config>.json    (classic LBBD)
	// where <config> is e.g. "P-WS". Works on Windows and Linux. When false, nothing
	// is measured and no stats file is written (zero overhead).
	// Default: true (set to false for pure timing benchmarks).
	const bool report_decomposition_stats = false;

	// heuristic_repetitions: number of independent runs of the heuristic per
	// instance; only the best run's JSON is kept (see run_heuristic_best_of).
	const int heuristic_repetitions = 3;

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
	// (GA + Simulated Annealing). Similar semantics as above. Applies to EACH
	// of the heuristic_repetitions runs, and to SAA.
	// Default: 10 minutes (600 seconds)
	const double time_limit_seconds_heuristic = 60 * 10;

	// ---- Parallelism ----

	// requested_threads: Number of worker threads for parallel operations:
	//   - 0: Auto-detect (uses SLURM_CPUS_PER_TASK if set, else all hardware threads;
	//        inside a SLURM job without SLURM_CPUS_PER_TASK it falls back to 1)
	//   - 1: Fully sequential (use for timing benchmarks)
	//   - N > 1: Explicitly use N threads
	// Affects:
	//   - TreeSolver: parallel tree level solver
	//   - ClassicLBBDSolver: parallel branch solvers
	//   - GA: per-node and per-scenario GA runs in parallel
	//   - MasterProblem/DeterministicEquivalent: CPLEX threading
	// Subproblem solvers always use 1 thread (n_threads is set to 1 below).
	const int requested_threads = 0; //===== DEGUG =====

	// ======= Thread Setup =======
	{
		int t = requested_threads;
		if (t <= 0) {
			t = static_cast<int>(std::thread::hardware_concurrency());
			const int v = env_int("SLURM_CPUS_PER_TASK");
			if (v > 0) t = v;
			else if (env_int("SLURM_JOB_ID") > 0) t = 1;   // in SLURM without --cpus-per-task: don't grab the whole node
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

	std::string short_name_nllbd = make_short_name("NLBBD", active_pruning_condition, active_warm_start, active_lagrangian_cuts);
	std::string short_name_lbbd = make_short_name("LBBD", active_pruning_condition, active_warm_start, active_lagrangian_cuts);

	// Runs one method, printing its label and catching any exception so a
	// failure never stops the remaining methods/instances.
	auto attempt = [](const std::string& label, const std::string& name, auto&& fn) {
		std::cout << "\n\n=== " << label << " ===\n";
		try {
			fn();
		}
		catch (const std::exception& e) {
			std::cerr << label << " failed for " << name << ": " << e.what() << "\n";
		}
		catch (...) {
			std::cerr << label << " unknown exception for " << name << "\n";
		}
		};

	const int first = a.index > 0 ? a.index : 1;
	const int last = a.index > 0 ? a.index : 5;

	for (int instance_index = first; instance_index <= last; ++instance_index) {
		const std::string full_name = instance_name(a, instance_index);
		std::cout << "\n\n\n\n========== running instance: " << full_name
			<< " (phase " << a.phase << ") ==========\n";

		if (!std::ifstream("instances/" + full_name + ".txt").good()) {
			std::cerr << "Instance file instances/" << full_name << ".txt not found; skipping.\n";
			continue;
		}

		//===== DEGUG =====

		lagrangian_all_ones_only = true;
		overassignment_cuts = false;
		attempt(
			make_short_name(
				"LBBD",
				true,
				true,
				false
			),
			full_name,
			[&] {
				run_classic_lbbd(
					full_name,
					time_limit_seconds_exact,
					true,
					true,
					false,
					export_models
				);
			}
		);
		//attempt(
		//	make_short_name(
		//		"LBBD",
		//		true,
		//		true,
		//		true
		//	),
		//	full_name,
		//	[&] {
		//		run_classic_lbbd(
		//			full_name,
		//			time_limit_seconds_exact,
		//			true,
		//			true,
		//			true,
		//			export_models
		//		);
		//	}
		//);
		//lagrangian_all_ones_only = false;
		//attempt(
		//	make_short_name(
		//		"LBBD",
		//		true,
		//		true,
		//		true
		//	),
		//	full_name,
		//	[&] {
		//		run_classic_lbbd(
		//			full_name,
		//			time_limit_seconds_exact,
		//			true,
		//			true,
		//			true,
		//			export_models
		//		);
		//	}
		//);
		//
		//lagrangian_all_ones_only = true;
		//overassignment_cuts = true;
		//attempt(
		//	make_short_name(
		//		"LBBD",
		//		true,
		//		true,
		//		false
		//	),
		//	full_name,
		//	[&] {
		//		run_classic_lbbd(
		//			full_name,
		//			time_limit_seconds_exact,
		//			true,
		//			true,
		//			false,
		//			export_models
		//		);
		//	}
		//);
		//attempt(
		//	make_short_name(
		//		"LBBD",
		//		true,
		//		true,
		//		true
		//	),
		//	full_name,
		//	[&] {
		//		run_classic_lbbd(
		//			full_name,
		//			time_limit_seconds_exact,
		//			true,
		//			true,
		//			true,
		//			export_models
		//		);
		//	}
		//);
		//lagrangian_all_ones_only = false;
		//attempt(
		//	make_short_name(
		//		"LBBD",
		//		true,
		//		true,
		//		true
		//	),
		//	full_name,
		//	[&] {
		//		run_classic_lbbd(
		//			full_name,
		//			time_limit_seconds_exact,
		//			true,
		//			true,
		//			true,
		//			export_models
		//		);
		//	}
		//);
		//
		//lagrangian_all_ones_only = true;
		//overassignment_cuts = false;
		//attempt(
		//	make_short_name(
		//		"NLBBD",
		//		true,
		//		true,
		//		false
		//	),
		//	full_name,
		//	[&] {
		//		run_nested_lbbd(
		//			full_name,
		//			time_limit_seconds_exact,
		//			true,
		//			true,
		//			false,
		//			export_models
		//		);
		//	}
		//);
		//attempt(
		//	make_short_name(
		//		"NLBBD",
		//		true,
		//		true,
		//		true
		//	),
		//	full_name,
		//	[&] {
		//		run_nested_lbbd(
		//			full_name,
		//			time_limit_seconds_exact,
		//			true,
		//			true,
		//			true,
		//			export_models
		//		);
		//	}
		//);
		//lagrangian_all_ones_only = false;
		//attempt(
		//	make_short_name(
		//		"NLBBD",
		//		true,
		//		true,
		//		true
		//	),
		//	full_name,
		//	[&] {
		//		run_nested_lbbd(
		//			full_name,
		//			time_limit_seconds_exact,
		//			true,
		//			true,
		//			true,
		//			export_models
		//		);
		//	}
		//);
		//lagrangian_all_ones_only = true;
		//overassignment_cuts = true;
		//attempt(
		//	make_short_name(
		//		"NLBBD",
		//		true,
		//		true,
		//		false
		//	),
		//	full_name,
		//	[&] {
		//		run_nested_lbbd(
		//			full_name,
		//			time_limit_seconds_exact,
		//			true,
		//			true,
		//			false,
		//			export_models
		//		);
		//	}
		//);
		//attempt(
		//	make_short_name(
		//		"NLBBD",
		//		true,
		//		true,
		//		true
		//	),
		//	full_name,
		//	[&] {
		//		run_nested_lbbd(
		//			full_name,
		//			time_limit_seconds_exact,
		//			true,
		//			true,
		//			true,
		//			export_models
		//		);
		//	}
		//);
		//lagrangian_all_ones_only = false;
		//attempt(
		//	make_short_name(
		//		"NLBBD",
		//		true,
		//		true,
		//		true
		//	),
		//	full_name,
		//	[&] {
		//		run_nested_lbbd(
		//			full_name,
		//			time_limit_seconds_exact,
		//			true,
		//			true,
		//			true,
		//			export_models
		//		);
		//	}
		//);
		continue;
		//return 0;
		//================

		switch (a.phase) {
		case 0: {
			attempt("MRGAP", full_name, [&] { run_mrgap(full_name); });
			break;
		}
		case 1: {
			//Phase 1 : LBBD - P - WS, LBBD - P - CS, LBBD - NP - WS, LBBD - NP - CS, NLBBD - P - WS, NLBBD - P - CS, NLBBD - NP - WS, NLBBD - NP - CS(identify the best configuration for each method)
			bool lagrangian_cuts = false;

			for (bool pruning : {true, false}) {
				for (bool warm_start : {true, false}) {
					attempt(
						make_short_name("LBBD", pruning, warm_start, lagrangian_cuts),
						full_name,
						[&] {
							run_classic_lbbd(
								full_name,
								time_limit_seconds_exact,
								pruning,
								warm_start,
								lagrangian_cuts,
								export_models
							);
						}
					);

					attempt(
						make_short_name("NLBBD", pruning, warm_start, lagrangian_cuts),
						full_name,
						[&] {
							run_nested_lbbd(
								full_name,
								time_limit_seconds_exact,
								pruning,
								warm_start,
								lagrangian_cuts,
								export_models
							);
						}
					);
				}
			}

			//attempt(
			//	make_short_name(
			//		"LBBD",
			//		active_pruning_condition,
			//		active_warm_start,
			//		active_lagrangian_cuts
			//	),
			//	full_name,
			//	[&] {
			//		run_classic_lbbd(
			//			full_name,
			//			time_limit_seconds_exact,
			//			active_pruning_condition,
			//			active_warm_start,
			//			active_lagrangian_cuts,
			//			export_models
			//		);
			//	}
			//);
			//
			//attempt(
			//	make_short_name(
			//		"NLBBD",
			//		active_pruning_condition,
			//		active_warm_start,
			//		active_lagrangian_cuts
			//	),
			//	full_name,
			//	[&] {
			//		run_nested_lbbd(
			//			full_name,
			//			time_limit_seconds_exact,
			//			active_pruning_condition,
			//			active_warm_start,
			//			active_lagrangian_cuts,
			//			export_models
			//		);
			//	}
			//);

			break;
		}
		case 2: {
			// Phase 2: DE, LBBD-P-WS, NLBBD-P-WS, Heuristic, SAA (identify the best method for each instance), WS, EV (wait and see and expected value problem bounds for comparison)
			attempt("DE", full_name, [&] {
				run_deterministic_equivalent(full_name, time_limit_seconds_exact);
				});
			attempt("LBBD-P-WS", full_name, [&] {
				run_classic_lbbd(
					full_name,
					time_limit_seconds_exact,
					active_pruning_condition,
					active_warm_start,
					active_lagrangian_cuts,
					export_models
				);
				});
			attempt("NLBBD-P-WS", full_name, [&] {
				run_nested_lbbd(
					full_name,
					time_limit_seconds_exact,
					active_pruning_condition,
					active_warm_start,
					active_lagrangian_cuts,
					export_models
				);
				});
			attempt("Heuristic", full_name, [&] {
				run_heuristic_best_of(full_name, time_limit_seconds_heuristic, heuristic_repetitions);
				});
			attempt("SAA", full_name, [&] {
				run_SAA(
					full_name,
					time_limit_seconds_heuristic
				);
				});
			attempt("WS", full_name, [&] {
				run_wait_and_see(full_name, 0.0, export_models);
				});
			attempt("EV", full_name, [&] {
				run_expected_value_problem(full_name, 0.0, export_models);
				});
			break;
		}
		case 3: {
			// Phase 3: NLBBD-P-WS, Heuristic, (factorial analysis of the best methods)
			//attempt("LBBD-P-WS", full_name, [&] {
			//	run_classic_lbbd(
			//		full_name,
			//		time_limit_seconds_exact,
			//		active_pruning_condition,
			//		active_warm_start,
			//		export_models
			//	);
			//	});
			attempt("NLBBD-P-WS", full_name, [&] {
				run_nested_lbbd(
					full_name,
					time_limit_seconds_exact,
					active_pruning_condition,
					active_warm_start,
					active_lagrangian_cuts,
					export_models
				);
				});
			attempt("Heuristic", full_name, [&] {
				run_heuristic_best_of(full_name, time_limit_seconds_heuristic, heuristic_repetitions);
				});
			//attempt("SAA", full_name, [&] {
			//	run_SAA(
			//		full_name,
			//		time_limit_seconds_heuristic
			//	);
			//	});
			break;
		}
		case 4: {
			// Phase 4: NLBBD-P-WS (sensitivity analysis of a subset of instances)
			attempt("NLBBD-P-WS", full_name, [&] {
				run_nested_lbbd(
					full_name,
					time_limit_seconds_exact,
					active_pruning_condition,
					active_warm_start,
					active_lagrangian_cuts,
					export_models
				);
				});
			break;
		}
		}
	}

	return 0;
}
// Nested_Logic-Based_Benders_Decomposition.cpp : This file contains the 'main' function. Program execution begins and ends there.
#include "../include/solver_runner.h"
#include "../include/heuristic_runner.h"
#include <vector>
#include <string>
#include <iostream>


int main() {

	// TO DO:
	// Have a hard constraint for time limit in the heuristic solver.
	// Update README.
	// Have a single global seed for the heuristic solver. The current code has two different seeds for the SA and GA heuristics. This is not ideal because it makes it difficult to reproduce results. The global seed should be used to seed both the SA and GA heuristics.
	// Update the parameters of the GA. The GA heuristic takes many parameters as arguments but many of them are not defined in the parameters of the heuristic solver. This makes it difficult to reproduce results. The parameters of the GA should be defined in the parameters of the heuristic solver.
	// Delete nodes in the heuristic.

	// KNOWN (POTENTIAL) BUGS:
	// For instance "benchmark_4_15_3-1", an error is thrown when the leaf nodes are reached and the algorithm is trying to go back. ERROR:  terminate called after throwing an instance of 'std::out_of_range' \n what() : unordered_map::at \n srun : error: mem001: task 0 : Aborted(core dumped)
	// CORE ASSUMPTIONS:
	// Thre must only be one agent per period. If more than one agent is in a period, then the model is not valid. The W variables were not designed for this case. Changes in the code must be made.
	// There must only be one agent in the last period. If more than one agent is in the last period, then the model is not valid. If there are more than one agent in the last period, then a manual reformulation of the model must be done; by introducing a new decision variable to guarantee that there is at least one agent in the last period that is not overassgined.

	// POSSIBLE FUTURE WORK:
	// - Adapt the code to solve the multi-period multi-resource stochastic generalized assignment problem with more than one agent per period.
	// - Add multiple threads to the code to solve the problem faster. The current code is single-threaded.
	// - Study other improvement strategies to improve the performance of the code.

	// ============== CONFIGURATION OPTIONS ==============

	// bool export_models:
	// Optional, off by default: if true, the solver will export the models
	// it builds to .lp files in the current working directory. 
	// See TreeSolver::set_export_models() / tree_solver.h.

	// bool aggregate_trivial_paths:
	// Optional, off by default: collapses any root-to-leaf scenario path
	// that's provably trivial the whole way down into a single zero-cost
	// leaf instead of enumerating it branch by branch -- reduces the
	// scenario tree's branching without changing the reported solution.
	// See TreeSolver::set_aggregate_trivial_paths() / tree_solver.h.

	// double time_limit_seconds:
	// Wall-clock budget for the whole run, in seconds. <= 0.0 means no
	// limit (run to convergence/exhaustion as before). See
	// solver_runner.h's time_limit_seconds doc for exactly where this is
	// checked and what happens when it's hit.

	// ================== EXACT SOVLER ==================
	
	const bool export_models = false;
	const bool aggregate_trivial_paths = true;
	double time_limit_seconds = 60 * 60 * 3;

	std::vector<std::string> instance_names = {
		//"benchmark_2_05_3-1",
		//"benchmark_2_05_3-2",
		"benchmark_2_05_3-3",
		//"benchmark_2_05_3-4",
		//"benchmark_2_05_3-5",
	};

	for (const auto& name : instance_names) {
		std::cout << "\n========== running instance: " << name << " ==========\n";
		run_nested_lbbd(name, export_models, aggregate_trivial_paths, time_limit_seconds);
	}

	// ================ HEURISTIC SOLVER ================

	/*const std::vector<std::string> instance_names = {
		"benchmark_2_05_3-1",
	};*/
	
	time_limit_seconds = 60 * 5;
	
	for (const auto& name : instance_names) {
		std::cout << "\n========== Running instance: " << name << " ==========\n";
		run_heuristic(name, HeuristicRunnerParams(), time_limit_seconds);
	}


	return 0;
}
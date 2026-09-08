// Nested_Logic-Based_Benders_Decomposition.cpp : This file contains the 'main' function. Program execution begins and ends there.
#include "../include/solver_runner.h"
#include <vector>
#include <string>
#include <iostream>


int main() {

	// TO DO:
	// - Final excel export of the results (including the solution) for each instance.

	// CORE ASSUMPTIONS:
	// Thre must only be one agent per period. If more than one agent is in a period, then the model is not valid. The W variables were not designed for this case. Changes in the code must be made.
	// There must only be one agent in the last period. If more than one agent is in the last period, then the model is not valid. If there are more than one agent in the last period, then a manual reformulation of the model must be done; by introducing a new decision variable to guarantee that there is at least one agent in the last period that is not overassgined.

	// PUBLICATION (submitted to):
	// Cambotas De Medeiros, D., Fazi, S., & Rezaei, J. (n.d.). Multi-Period Multi-Resource Stochastic Generalized Assignment Problem : model and exact approach. European Journal of Operational Research.

	// POSSIBLE FUTURE WORK:
	// - Adapt the code to solve the multi-period multi-resource stochastic generalized assignment problem with more than one agent per period.
	// - Add multiple threads to the code to solve the problem faster. The current code is single-threaded.
	// - Study other improvement strategies to improve the performance of the code.

	// Last edit: 08/09/2026 11:55 by Duarte Cambotas De Medeiros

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

	const bool export_models = false;
	const bool aggregate_trivial_paths = true;
	const double time_limit_seconds = 300.0;

	std::vector<std::string> instance_names = {
		"mpmrsgap_01",
		"mpmrsgap_02",
	};

	for (const auto& name : instance_names) {
		std::cout << "\n========== Running instance: " << name << " ==========\n";
		run_nested_lbbd(name, export_models, aggregate_trivial_paths, time_limit_seconds);
	}

	return 0;
}
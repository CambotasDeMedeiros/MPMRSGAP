// Nested_Logic-Based_Benders_Decomposition.cpp : This file contains the 'main' function. Program execution begins and ends there.
#include "../include/solver_runner.h"

int main() {

	// TO DO:
	// - Final excel export of the results (including the solution) for each instance. The current excel export is not complete.
	// - Generalize the main.cpp file to run all instances in a folder. The current main.cpp file is hardcoded to run only one instance.
	// - Create an instance generator file to generate instances of the MPMRSGAP problem, using python. The current main.cpp file is hardcoded to run only one instance.
	// - Make sure exporting the best LB and UB if the time limit is reached. The current main.cpp file is hardcoded to run only one instance.
	// - Update README file.
	// - Create a python file to change the format of the original instances to the format used in this code.

	// CORE ASSUMPTION:
	// Thre must only be one agent per period. If more than one agent is in a period, then the model is not valid. The W variables were not designed for this case. Changes in the code must be made.
	// There must only be one agent in the last period. If more than one agent is in the last period, then the model is not valid. If there are more than one agent in the last period, then a manual reformulation of the model must be done; by introducing a new decision variable to guarantee that there is at least one agent in the last period that is not overassgined.

	// PUBLICATION (submitted to):
	// Cambotas De Medeiros, D., Fazi, S., & Rezaei, J. (n.d.). Multi-Period Multi-Resource Stochastic Generalized Assignment Problem : model and exact approach. European Journal of Operational Research.

	std::string instance_name = "mpmrsgap_02";

	// Optional, off by default: if true, the solver will export the models
	// it builds to .lp files in the current working directory. 
	// See TreeSolver::set_export_models() / tree_solver.h.
	bool export_models = false;

	// Optional, off by default: collapses any root-to-leaf scenario path
	// that's provably trivial the whole way down into a single zero-cost
	// leaf instead of enumerating it branch by branch -- reduces the
	// scenario tree's branching without changing the reported solution.
	// See TreeSolver::set_aggregate_trivial_paths() / tree_solver.h.
	bool aggregate_trivial_paths = true;

	// Wall-clock budget for the whole run, in seconds. <= 0.0 means no
	// limit (run to convergence/exhaustion as before). See
	// solver_runner.h's time_limit_seconds doc for exactly where this is
	// checked and what happens when it's hit.
	double time_limit_seconds = 300.0;   // e.g. 5 minutes

	return run_nested_lbbd(instance_name, export_models, aggregate_trivial_paths, time_limit_seconds);
}
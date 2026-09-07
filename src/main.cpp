// Nested_Logic-Based_Benders_Decomposition.cpp : This file contains the 'main' function. Program execution begins and ends there.
#include "../include/solver_runner.h"

int main() {

    // TO DO:
    //  - If in a subproblem an agent the capacity is not violated, then the correspoding w can be fixed to zero;
    //  - If in a subproblem every agent does not have the capcity violated, we may not solve the problem, because the we can fix the variables to zero;
    //  - We can aggregate scenarios where the realization of gamma leads to never violated capacities.
    //Y - Add pruning condition.
    //  - Add pruning conditons while exploring the tree

    std::string instance_name = "mpmrsgap_02";

	bool export_models = false;

    return run_nested_lbbd(instance_name, export_models);
}
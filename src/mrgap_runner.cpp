// solver_runner.cpp
// -----------------------------------------------------------------------
// See solver_runner.h for the entry point description. Body moved
// verbatim out of the old main() -- see that function's own former
// comments (preserved below) for the algorithm's design rationale.
// -----------------------------------------------------------------------
#include "../include/mrgap_runner.h"

#include "../include/read_instance.h"
#include "../include/mrgap.h"

#include <filesystem>

#include <iostream>

int run_mrgap(const std::string& instance_name) {

    std::filesystem::create_directories("output");
    Instance inst = read_instance(instance_name);

    try {
        const std::vector<std::vector<double>> x_mrgap = solve_mrgap(inst);  
        std::cout << "[mrgap] MRGAP Feasible" << "\n";
    }
    catch (const std::exception& e) {
        std::cerr << "[mrgap] MRGAP Infeasible: " << e.what() << "\n";
        return 1;
    }
    
    return 0;
}
// solver_runner.cpp
// -----------------------------------------------------------------------
// See solver_runner.h for the entry point description. Body moved
// verbatim out of the old main() -- see that function's own former
// comments (preserved below) for the algorithm's design rationale.
// -----------------------------------------------------------------------
#include "../include/de_runner.h"

#include "../include/read_instance.h"
#include "../include/tree_solver.h"
#include "../include/deterministic_equivalent.h"
#include "../include/deterministic_equivalent_results_export.h"
#include <filesystem>

#include <chrono>
#include <cmath>
#include <random>
#include <iostream>
#include <limits>
#include <utility>

int run_deterministic_equivalent(const std::string& instance_name, const double time_limit_seconds, RunResult* out_result) {

    std::filesystem::create_directories("output");

    Instance inst = read_instance(instance_name);

    // --- Wall-clock budget for the whole run (starts ticking here, so
    // it also covers the initial MRGAP solve below). time_limit_seconds
    // <= 0.0 means unlimited -- time_limit_exceeded() is then always
    // false and costs one comparison per call, nothing more.
    const auto deterministic_equivalent_start_time = std::chrono::steady_clock::now();
    auto elapsed_seconds = [&deterministic_equivalent_start_time]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - deterministic_equivalent_start_time).count();
        };

    RunResult result;   // reused as a convenient field bag -- NOT written via write_results_json,
    // since that would emit an "mrgap" block this pipeline has no use for;
    // see deterministic_equivalent_results_export.h.

    // NOTE: DeterministicEquivalent's own multi-last-period handling is
    // deferred (it needs its own new decision variable for that case --
    // see subproblem.h's generalization notes); this function is
    // unchanged.
    if (inst.nR > 20) {
        std::cerr << "Refusing to build the deterministic equivalent for '" << instance_name
            << "': nR = " << inst.nR << " would need on the order of 2^" << inst.nR
            << " scenarios plus a comparable multiple of non-anticipativity constraints -- "
            "far beyond what this validation-only formulation is meant for. Use a smaller "
            "instance instead.\n";
        result.nlbbd_feasible = false;
        write_deterministic_equivalent_results_json(inst, instance_name, result);
        if (out_result) *out_result = result;
        return 1;
    }

    DeterministicEquivalent deterministic_equivalent(inst);

    deterministic_equivalent.build();

    // Set the limit AFTER build(): building 2^nR scenarios can itself take a
    // while, and CPLEX's TimeLimit only counts the solve. Pass only the time
    // that is actually left.
    bool skip_solve = false;
    if (time_limit_seconds > 0.0) {
        const double remaining = time_limit_seconds - elapsed_seconds();
        if (remaining <= 0.0) {
            skip_solve = true;   // budget exhausted by the build itself
        }
        else {
            deterministic_equivalent.set_time_limit(remaining);
        }
    }

    std::cout << "\n[deterministic_equivalent] '" << instance_name << "': built with "
        << deterministic_equivalent.num_scenarios() << " scenarios; solving...\n";

    const bool ok = skip_solve ? false : deterministic_equivalent.solve();
    const double elapsed = elapsed_seconds();

    result.nlbbd_feasible = ok;
    result.nlbbd_time_sec = elapsed;
    result.iterations = 1;   // one monolithic CPLEX solve, no outer Benders loop
    result.time_limit_hit = skip_solve;

    if (ok) {
        const DeterministicEquivalentSolution& sol = deterministic_equivalent.get_solution();

        // LB = incumbent, UB = CPLEX best bound (maximization). If optimal, they coincide.
        result.nlbbd_objective = sol.objective_value;
        result.lb = sol.objective_value;
        result.ub = sol.best_bound;
        result.gap = (std::abs(result.lb) > EPS && std::isfinite(result.ub))
            ? (result.ub - result.lb) / std::abs(result.lb) : 0.0;
        result.proven_optimal = sol.optimal;
        result.time_limit_hit = sol.time_limit_reached;
        result.mpmrsgap_x = sol.x;
        result.scenarios = sol.scenarios;

        std::cout << "[deterministic_equivalent] '" << instance_name << "': objective = "
            << sol.objective_value << ", UB = " << sol.best_bound
            << ", gap = " << result.gap * 100.0 << "%"
            << (sol.optimal ? " (optimal)" : " (time limit: best feasible solution, NOT proven optimal)")
            << "  (solved in " << elapsed << "s)\n";
    }
    else {
        if (!skip_solve) {
            const DeterministicEquivalentSolution& sol = deterministic_equivalent.get_solution();
            result.time_limit_hit = sol.time_limit_reached;
            result.ub = sol.best_bound;   // may still be finite even without an incumbent
        }
        std::cout << "[deterministic_equivalent] '" << instance_name << "': "
            << (result.time_limit_hit ? "time limit reached with NO feasible solution found"
                : "INFEASIBLE")
            << " after " << elapsed << "s.\n";
    }

    write_deterministic_equivalent_results_json(inst, instance_name, result);
    if (out_result) *out_result = result;

    return ok ? 0 : 1;
}
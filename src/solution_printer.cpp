// solution_printer.cpp
// -----------------------------------------------------------------------
// See solution_printer.h for what gets printed and why.
// -----------------------------------------------------------------------
#include "../include/solution_printer.h"

#include <iomanip>
#include <iostream>
#include <string>

namespace {

    void print_assignment(const Instance& instance, const std::vector<std::vector<double>>& x, double& revenue_at_x) {
        std::cout << "\n=== Master assignment (x) ===\n";

        revenue_at_x = 0.0;
        for (int i = 0; i < instance.nN; ++i) {
            std::cout << "  Agent " << i << " (starts period " << instance.t[i] << "): jobs {";
            double agent_revenue = 0.0;
            bool first = true;
            for (int r = 0; r < instance.nR; ++r) {
                if (x[i][r] > 0.5) {
                    if (!first) std::cout << ", ";
                    std::cout << r;
                    first = false;
                    agent_revenue += instance.a[i][r];
                }
            }
            std::cout << "}  (revenue = " << agent_revenue << ")\n";
            revenue_at_x += agent_revenue;
        }
        std::cout << "  Total revenue f(x*) = " << revenue_at_x << "\n";
    }

    void print_resource_usage(const Instance& instance, const std::vector<std::vector<double>>& x) {
        std::cout << "\n=== Resource usage vs. capacity (from x, deterministic baseline) ===\n";
        //std::cout << "  (usage over capacity here is expected/normal for any agent whose\n"
        //    "   period isn't the last one -- the scenario tree's reassignment\n"
        //    "   machinery is exactly what resolves that uncertainty; it is NOT\n"
        //    "   itself a feasibility violation.)\n";

        for (int i = 0; i < instance.nN; ++i) {
            std::cout << "  Agent " << i << ": ";
            for (int h = 0; h < instance.nH; ++h) {
                double assigned = 0.0;
                for (int r = 0; r < instance.nR; ++r) {
                    if (x[i][r] > 0.5) {
                        assigned += instance.q[i][h][r];
                    }
                }
                std::cout << "resource " << h << ": " << assigned << " / " << instance.Q[i][h];
                if (h + 1 < instance.nH) std::cout << "   ";
            }
            std::cout << "\n";
        }
    }

    // Prints every root-to-leaf scenario's own merged w, one block per
    // scenario -- reading only the cached ScenarioSolution snapshots, no
    // TreeSolver/ScenarioTree/CPLEX object required.
    void print_scenario_reassignments(const Instance& instance, const std::vector<ScenarioSolution>& scenarios) {
        std::cout << "\n=== Scenario reassignment decisions (w), per root-to-leaf scenario ===\n";

        if (scenarios.empty()) {
            std::cout << "  (no scenarios recorded)\n";
            return;
        }

        for (std::size_t s = 0; s < scenarios.size(); ++s) {
            const ScenarioSolution& scen = scenarios[s];
            std::cout << "  -- Scenario " << s << " (probability = " << scen.probability << ") --\n    ";

            bool any = false;
            std::string details;
            for (int i = 0; i < instance.nN; ++i) {
                for (int j = 0; j < instance.nN; ++j) {
                    for (int r = 0; r < instance.nR; ++r) {
                        if (scen.w[i][j][r] > 0.5) {
                            if (any) details += ", ";
                            details += "job " + std::to_string(r) + ": agent " + std::to_string(i)
                                + " -> agent " + std::to_string(j);
                            any = true;
                        }
                    }
                }
            }

            std::cout << (any ? details : std::string("(no reassignment)")) << "\n";
        }
    }

} // namespace

void print_final_solution(const Instance& instance,
    const std::vector<std::vector<double>>& x,
    double recourse_cost,
    const std::vector<ScenarioSolution>& scenarios) {
    std::cout << "\n"
        << "############################################\n"
        << "###          FINAL SOLUTION              ###\n"
        << "############################################\n";

    double revenue_at_x = 0.0;
    print_assignment(instance, x, revenue_at_x);
    print_resource_usage(instance, x);
    print_scenario_reassignments(instance, scenarios);

    // "Master (relaxed) objective" = sum_ir a_ir * x_ir, i.e. f(x*) alone
    // (no -theta term). Deliberately just revenue_at_x, recomputed from
    // the SAME x printed above -- NOT read from MasterProblem's own
    // last-solved objective_value, which can belong to a different,
    // possibly-unevaluated x (see the header comment for why).
    std::cout << "\n=== Objective summary ===\n";
    std::cout << "  Master (relaxed) objective f(x*)   = " << revenue_at_x << "\n";
    std::cout << "  Total recourse cost Q(x*)          = " << recourse_cost << "\n";
    std::cout << "  True total objective f(x*) - Q(x*) = " << (revenue_at_x - recourse_cost) << "\n";
    std::cout << "############################################\n\n";
}
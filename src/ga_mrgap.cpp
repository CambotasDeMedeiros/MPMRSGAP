// ga_mrgap.cpp
// -----------------------------------------------------------------------
// See ga_mrgap.h for the model mapping and feasibility caveat.
// -----------------------------------------------------------------------
#include "../include/ga_mrgap.h"
#include "../include/ga_heuristic.h"

#include <iostream>
#include <random>
#include <stdexcept>

MRGAPHeuristicResult solve_mrgap_ga(const Instance& instance, std::mt19937_64& rng, const MrgapGAParams& params) {

    MRGAPHeuristicResult solution;

    const int nN = instance.nN;
    const int nR = instance.nR;
    const int nH = instance.nH;

    // --- Build the ga_recourse::Instance: every agent as a candidate
    // target (m = nN), every job in the instance (n = nR), every
    // agent's REAL capacity enforced (see file header). ---
    ga_recourse::Instance gi;
    gi.m = nN;
    gi.n = nR;
    gi.k = nH;

    gi.cap.assign(nN, std::vector<double>(nH, 0.0));
    for (int i = 0; i < nN; ++i) {
        for (int h = 0; h < nH; ++h) {
            gi.cap[i][h] = static_cast<double>(instance.Q[i][h]);
        }
    }

    gi.use.assign(nN, std::vector<std::vector<double>>(nR, std::vector<double>(nH, 0.0)));
    gi.cost.assign(nN, std::vector<double>(nR, 0.0));
    for (int i = 0; i < nN; ++i) {
        for (int r = 0; r < nR; ++r) {
            for (int h = 0; h < nH; ++h) {
                gi.use[i][r][h] = static_cast<double>(instance.q[i][h][r]);
            }
            // GA minimizes cost; MRGAP maximizes revenue a_ir -- negate.
            gi.cost[i][r] = -static_cast<double>(instance.a[i][r]);
            double cost_of_non_materialization = 0.0;
            if (bool_penalty_for_no_materialization) {
                cost_of_non_materialization = value_penalty_for_no_materialization * static_cast<double>(instance.a[i][r]) * (1 - instance.p[r]);
            }
            gi.cost[i][r] += cost_of_non_materialization;
        }
    }

    const ga_recourse::Solution sol = ga_recourse::solve(gi, rng,
        params.population_size, params.generations, params.mutation_rate);

    if (!ga_recourse::is_feasible(gi, sol)) {
        throw std::runtime_error(
            "solve_mrgap_ga: GA's best solution is infeasible (no feasible assignment found -- "
            "this does NOT necessarily mean the MRGAP itself is infeasible, see mrgap_ga.h's "
            "FEASIBILITY note; try solve_mrgap() for an exact feasibility check).");
    }

    if (params.verbose) {
        std::cout << "[solve_mrgap_ga] GA best cost = " << sol.cost
            << "  (revenue = " << -sol.cost << ")\n";
    }

    std::vector<std::vector<double>> x(nN, std::vector<double>(nR, 0.0));
    for (int r = 0; r < nR; ++r) {
        x[sol.assign[r]][r] = 1.0;
    }
    solution.x = x;
    solution.objective_value = -sol.cost;
    return solution;
}
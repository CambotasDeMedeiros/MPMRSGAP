// lagrangian.h
// -----------------------------------------------------------------------
// Lagrangian relaxation of the capacity constraints of the (all-ones) recourse
// problem, shared by every place that builds a Lagrangian Benders cut
// (RelaxedSubproblem -> master, TreeSolver -> Subproblem thetas).
//
// MODEL (a "relaxed recourse problem"):
//   agents    : the active agents.
//   movable[i]: jobs owned by i that are materialized (gamma = 1) and may be
//               reassigned once, to a target j != i with t_j >= t_i (j active).
//   base_load : fixed load [i][h] of each active agent = its own realized demand
//               + exogenous inbound jobs (constants).
//
//   min  sum c_ijr w_ijr
//   s.t. sum_j w_ijr <= 1                                   (eligibility, kept in the inner problem)
//        base_i^h + sum_{k,r} q_ir^h w_kir - sum_{j,r} q_ir^h w_ijr <= Q_i^h   (dualized with lambda_i^h >= 0)
//
// For ANY lambda >= 0:
//   L(lambda) = sum_{i,h} lambda_i^h (base_i^h - Q_i^h) + sum_{(i,r) movable} best_gain[i][r]
//   best_gain[i][r] = min{0, min_{j in T(i)} (c_ijr + sum_h q_jr^h lambda_j^h - sum_h q_ir^h lambda_i^h)}
// is a valid lower bound on the optimum. The inner problem has the integrality
// property, so the best lambda is given by the duals of the capacity rows of the
// LP relaxation -- that is what solve_dual() returns.
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"
#include <vector>

namespace lagrangian {

    struct Model {
        std::vector<int> agents;                         // active agents (global ids)
        std::vector<std::vector<int>> movable;           // [i] (size nN): movable jobs of agent i
        std::vector<std::vector<double>> base_load;      // [i][h] (size nN x nH)
    };

    struct Result {
        bool feasible = false;                           // LP feasible and solved to optimality
        bool any_positive = false;                       // some lambda > 0 (otherwise the cut is trivial)
        double lp_value = 0.0;                           // LP optimum (unweighted)
        double dual_value = 0.0;                         // L(lambda) recomputed from the formula (== lp_value up to tolerance)
        std::vector<std::vector<double>> lambda;         // [i][h] >= 0 (0 for rows without any variable)
        std::vector<std::vector<double>> best_gain;      // [i][r] <= 0, for every ACTIVE agent and EVERY job r
    };

    Result solve_dual(const Instance& inst, const Model& model);

} // namespace lagrangian


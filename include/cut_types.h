// cut_types.h
// -----------------------------------------------------------------------
// Defines the cuts both to the master problem and to the subproblem for 
// the NLBBD and the classical LBBD.
// -----------------------------------------------------------------------

#pragma once

#include <vector>

// One term of a linear cut. Two variants, not one shared struct, because
// MasterProblem's x_ir and Subproblem's w_jr aren't indexed the same shape:
//   - CutMasterTerm:     coeff * x[agent][job]                 (2 indices)
//   - CutSubproblemTerm: coeff * w[old_agent][new_agent][job]  (3 indices --
//     w_jr is really w indexed by the SOURCE agent, the TARGET agent, and
//     the job, since a reallocation always has a "from" and a "to")
struct CutSubproblemTerm {
    int old_agent;
    int new_agent;
    int job;
    double coeff;
};

struct CutMasterTerm {
    int agent;
    int job;
    double coeff;
};

// Sense of a cut / linear constraint.
enum class CutSense { LessEq, GreaterEq, Equal };

// Logic-based Benders cuts come in two flavors:
//   - Feasibility cut: rules out an infeasible solution, carries no
//     objective/solution information of its own.
//   - Optimality cut: encodes a bound on a recourse variable (theta_k in
//     MasterProblem, theta_t in Subproblem) tied to a specific decision
//     (the one that was evaluated by a child subproblem to produce this
//     cut). We keep that decision and its objective value alongside the
//     cut so calling code can inspect a cut's provenance later (logging,
//     debugging, warm-starting a subproblem, etc.).
enum class CutType { Feasibility, Optimality };

// Metadata recorded for one cut, kept separately from the linear
// constraint itself (which is only visible to CPLEX).
struct CutSubproblemInfo {
    CutType type;
    // Only meaningful when type == CutType::Optimality:
    int subproblem_index = -1;                     // which recourse variable (theta_k / alpha_t) this cut bounds
    double objective_value = 0.0;                  // child objective Q used to build the cut
   std::vector<std::vector<std::vector<double>>> w_solution;   // the decision matrix (x or w) this cut was derived from
};

struct CutMasterInfo {
    CutType type;
    // Only meaningful when type == CutType::Optimality:
    double objective_value = 0.0;                  // child objective Q used to build the cut
    std::vector<std::vector<double>> x_solution;   // the decision matrix (x or w) this cut was derived from
};
// One Lagrangian "event" cut for the master: phi_e >= intercept + sum slope[i][r] * x_ir, phi_e >= 0,
// where the event has probability prob and phi_e bounds the full-information recourse cost of its
// minimal realization. See MasterProblem::add_lagrangian_event_cuts.
struct LagrangianEvent {
    std::vector<std::vector<double>> slope;   // [agent][job], UNweighted
    double intercept = 0.0;
    double prob = 0.0;
};

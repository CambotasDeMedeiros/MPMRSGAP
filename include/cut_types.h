#pragma once

#include <vector>

// One term of a linear cut: coeff * var[row][col], where (row, col) is
// (agent, job) for MasterProblem's x_ir, or (target agent, job) for
// Subproblem's w_jr -- both are indexed the same shape, so this struct
// is reused verbatim by both.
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
//     MasterProblem, alpha_t in Subproblem) tied to a specific decision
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
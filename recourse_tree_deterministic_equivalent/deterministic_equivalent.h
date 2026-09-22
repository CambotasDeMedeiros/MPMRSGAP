// deterministic_equivalent.h
// -----------------------------------------------------------------------
// Deterministic-equivalent (DEQ) formulation of the RECOURSE problem for a
// FIXED master assignment x -- reviewer request (A): build the entire
// scenario tree for x explicitly (every branch, full enumeration -- see
// ScenarioTree::generate_all_scenarios()) and hand CPLEX ONE non-decomposed
// MIP for it, instead of TreeSolver's nested Benders forward/backward
// sweep (tree_solver.h).
//
// PURPOSE: not a replacement for TreeSolver in the outer Nested-LBBD loop
// -- x is a fixed input here, exactly like TreeSolver's own ScenarioTree
// parameter. Exists purely to (a) validate TreeSolver's decomposition is
// exact (both should report the identical Q(x), up to solver tolerance,
// for the same x) and (b) benchmark one big MIP against the nested-Benders
// sweep for the same recourse problem.
//
// WHY NO NON-ANTICIPATIVITY CONSTRAINTS ARE NEEDED: unlike a textbook DEQ
// (one set of recourse variables per LEAF scenario, tied together via
// explicit NACs), this model's variables are indexed by scenario-tree
// NODE, exactly like Subproblem's own w_jr. A node already IS "the
// information known up to this point," so every leaf passing through it
// shares its decision by construction -- non-anticipativity is automatic
// from the indexing scheme, not something to enforce separately. This also
// sidesteps the harder decision-DEPENDENT information-structure question
// entirely: x is fixed here, so the tree's topology never depends on
// anything this model decides.
//
// MODEL: the union of every Subproblem's own model over every node of the
// fully expanded tree, minus the theta_t/cut machinery Subproblem needs
// only for Benders decomposition:
//   - inbound_i^h at node n (agent i active at n's level) is written
//     directly as a sum over ANCESTOR nodes' own w variables (for every
//     ancestor m of n, r among m's owned jobs: q[i][h][r] * w_m[i][r]) --
//     i is guaranteed to be among m's later_agents, since m's level always
//     precedes n's -- instead of Subproblem's fixed external parameter,
//     since there's no separate "already-solved ancestor" in one
//     simultaneous model.
//   - the objective is directly sum over EVERY node n of
//         rho_n * sum_{j later, r in jobs_n} c[i][j][r] * w_n[j][r]
//     (rho_n = ScenarioTree::path_probability(n)) -- the flattened,
//     non-recursive form of the same identity tree_solver.h derives (see
//     its "WHY THE OBJECTIVE = rho * total_recourse_cost" section).
//
// ASSUMPTION (same as Subproblem/MasterProblem/RelaxedSubproblem): exactly
// one active agent per period. Throws if any level has more than one.
//
// SCALE WARNING: enumerates the FULL tree up front, exactly like
// ScenarioTree::generate_all_scenarios() -- 2^(number of assigned jobs)
// leaves worst case (see README's Complexity section). Intended for
// small/benchmark instances only, same caveat as generate_all_scenarios().
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"
#include "../include/scenario_tree.h"

#include <string>
#include <vector>

struct DeterministicEquivalentResult {
    bool feasible = false;
    double recourse_cost = 0.0;    // total expected recourse cost Q(x) == sum_n rho_n * local_cost_n
    double revenue = 0.0;          // sum_ir a_ir x_ir, computed directly from x
    double objective_value = 0.0;  // revenue - recourse_cost (0.0 if infeasible)
    double solve_time_sec = 0.0;   // wall-clock time of the CPLEX solve only (model build excluded)
    int num_nodes = 0;             // scenario-tree nodes enumerated (diagnostic -- tree size)
    int num_variables = 0;         // w_n[j][r] variables actually created (diagnostic)
};

// Builds the full scenario tree for x and solves it as ONE non-decomposed
// CPLEX MIP -- see file header for the model and why no explicit
// non-anticipativity constraints are needed.
//
// x                  : a FIXED master assignment (dense, MasterSolution::x
//                      convention). Not a decision here -- same role as
//                      TreeSolver's own `tree` parameter.
// verbose            : forwarded to CPLEX's own solve log (off by default).
// export_lp_filename : if non-empty, exports the built model here (see
//                      MasterProblem::export_model for format/semantics)
//                      before solving. No-op if the model has zero
//                      variables (nothing was extracted for CPLEX).
//
// Returns feasible = false (recourse_cost/objective_value left at their
// defaults) only if some node's capacity row is a structurally negative
// numeric fact with zero possible in/outbound terms -- mirrors
// Subproblem's/RelaxedSubproblem's own degenerate-row convention. Every
// other row always has w free to sit at 0, so this is the only way the
// monolithic model can be infeasible.
DeterministicEquivalentResult solve_deterministic_equivalent(
    const Instance& instance, const std::vector<std::vector<double>>& x,
    bool verbose = false, const std::string& export_lp_filename = "");
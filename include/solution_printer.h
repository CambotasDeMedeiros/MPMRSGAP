// solution_printer.h
// -----------------------------------------------------------------------
// One-shot printer for the FINAL converged solution -- not meant to be
// called mid-loop (that's what TreeSolver's own verbose logging is for).
//
// Takes the master's x and the tree's per-scenario w decisions as plain
// data (x, recourse_cost, scenarios), rather than a live ScenarioTree /
// TreeSolver. This is deliberate: it lets the outer Benders loop capture
// TreeSolver::per_scenario_solutions() the moment best_x improves (while
// that round's tree/solver -- and their live CPLEX environments -- are
// still in scope) and print from that cached snapshot at the very end,
// instead of re-solving best_x's entire scenario tree from scratch just
// to print it.
//
// Prints, in order:
//   1. The master's assignment x: for each agent, which jobs it was
//      given and their revenue, plus total revenue f(x*).
//   2. Resource usage vs. capacity, PER AGENT, computed from x alone
//      (sum_r q_ir^h * x_ir vs Q_i^h) -- the deterministic baseline,
//      not tied to any one scenario. (An agent showing usage over its
//      own capacity here is expected/normal for any agent whose period
//      isn't the last one -- that's exactly the uncertainty the
//      scenario-tree reassignment machinery exists to resolve; it is
//      NOT itself a feasibility violation.)
//   3. Every root-to-leaf scenario's own merged w (reassignment)
//      decisions, one block per scenario, labeled by its index and
//      tagged with its full path probability. Scenarios with no
//      reassignment at all are noted as such rather than omitted, so
//      the full scenario set is still visible.
//   4. The objective summary: the master's own (relaxed) objective, the
//      true total recourse cost Q(x*), and the true total objective
//      f(x*) - Q(x*) -- which should match the master's relaxed
//      objective within tolerance once converged.
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"
#include "../include/tree_solver.h"   // for ScenarioSolution

#include <vector>

// x               : the master's chosen assignment (best_x) -- the SAME
//                   x that scenarios[*] was computed against.
// recourse_cost   : the true total expected recourse cost Q(x*) for x,
//                   as returned by TreeSolver::solve() for this x (NOT
//                   re-derived here).
// scenarios       : one entry per root-to-leaf scenario, as produced by
//                   TreeSolver::per_scenario_solutions() for the SAME
//                   solve() call that produced recourse_cost. Passed by
//                   value-like const reference; no live TreeSolver /
//                   ScenarioTree / CPLEX object is required to still
//                   exist by the time this is called.
//
// NOTE (deliberately NOT a parameter): a master.get_solution().objective_value
// read from the MasterProblem after the outer loop ends is NOT safe to
// print here. The master's very last solve() can correspond to a round
// whose x was never evaluated against the real subproblems at all (the
// loop can `break` on convergence immediately after the UB/LB check,
// before this round's x is ever built into a tree) -- so that x may
// differ from `x` (best_x) entirely, silently mixing two different
// solutions in one printout. Instead, the "master (relaxed) objective"
// reported below is computed the same way f(x*) is: by summing a_ir
// over x directly -- guaranteeing it's evaluated at the SAME x used
// everywhere else in this printout.
void print_final_solution(const Instance& instance,
    const std::vector<std::vector<double>>& x,
    double recourse_cost,
    const std::vector<ScenarioSolution>& scenarios);
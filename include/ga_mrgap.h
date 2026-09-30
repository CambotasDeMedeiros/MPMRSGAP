// ga_mrgap.h
// -----------------------------------------------------------------------
// GA-based alternative to solve_mrgap() (mrgap.h): builds the exact same
// deterministic MRGAP model (every job assigned to exactly one agent,
// every agent's own capacity enforced directly, gamma == 1 everywhere --
// see mrgap.h's own header comment for the full model) but hands it to
// the generic ga_recourse GA machinery (ga_heuristic.h) instead of
// CPLEX, reusing it exactly as it already is for a node's LOCAL
// reallocation problem in ga_heuristic.cpp -- just scaled up to the
// WHOLE instance at once (every agent is a candidate target, not just
// "later" ones, and no target gets "unlimited capacity" -- every
// agent's capacity here is real).
//
// WHY THIS EXISTS: gives run_heuristic() (heuristic_runner.h) a fully
// CPLEX-free path to its initial incumbent, so a caller that only wants
// the heuristic pipeline never needs to touch CPLEX at all for
// constructing the starting x. solve_mrgap() (mrgap.h) remains
// available unchanged for callers (e.g. run_nested_lbbd) that still
// want the exact deterministic warm start.
//
// MAPPING TO ga_recourse::Instance (see ga_heuristic.h):
//   m = nN (every agent is a candidate target)
//   n = nR (every job in the instance)
//   k = nH
//   cap[i][h]    = Q[i][h]              (every agent's REAL capacity, not infinite)
//   use[i][j][h] = q[i][h][r], r == j   (job index == real job index, 1:1)
//   cost[i][j]   = -a[i][r]             (GA minimizes cost; MRGAP maximizes revenue)
// job_id/target_agent/owner (ga_recourse::Instance's other fields, used
// by the local per-node model to record a SUBSET mapping) are left at
// their defaults -- unused here, since every job/agent slot maps 1:1 to
// a real job/agent index.
//
// FEASIBILITY: unlike CPLEX, the GA is not guaranteed to find (or even
// guaranteed to exist to find) a feasible solution -- ga_recourse::
// solve() always returns SOME solution, feasible or not (penalized when
// infeasible; see is_feasible()/calculate_penalty() in ga_heuristic.h).
// This function checks is_feasible() on the GA's own best result and
// throws std::runtime_error if it is not feasible, mirroring
// solve_mrgap()'s own convention -- BUT this is a WEAKER guarantee than
// solve_mrgap(): a thrown exception here means "the GA didn't find a
// feasible assignment", not "no feasible assignment exists". A caller
// that needs the latter should use solve_mrgap() instead.
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"

#include <cstdint>
#include <random>
#include <vector>

struct MrgapGAParams {
    int population_size = 50;
    int generations = 500;
    double mutation_rate = 0.2;
    bool verbose = false;   // print the GA's own best cost/revenue after conversion
};

struct MRGAPHeuristicResult {
    std::vector<std::vector<double>> x;   // best FEASIBLE assignment found (dense, x[i][r])
    double revenue = 0.0;                 // sum a_ir x_ir at best x
    double recourse_estimate = 0.0;       // Q_hat/true recourse used to evaluate best x (see recourse_estimate_is_true below)
    double objective_value = 0.0;         // revenue - recourse_estimate, the quantity SA actually maximized
    bool recourse_estimate_is_true = true;   // true iff best x's recourse_estimate came from the cache (exact), not RelaxedSubproblem (an upper-bound proxy)
};

// Solves the same deterministic MRGAP model solve_mrgap() (mrgap.h)
// solves, using the ga_recourse GA machinery instead of CPLEX. Returns
// x[i][r] in {0,1} (same shape/convention as MasterSolution::x /
// solve_mrgap()'s own return value).
//
// Throws std::runtime_error if the GA's own best solution is infeasible
// (see file header's FEASIBILITY note). Callers should catch this
// exactly like a solve_mrgap() failure and proceed without a warm
// start.
MRGAPHeuristicResult solve_mrgap_ga(const Instance& instance, std::mt19937_64& rng,
    const MrgapGAParams& params = MrgapGAParams());
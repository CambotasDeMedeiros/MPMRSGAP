// sa_heuristic.h
// -----------------------------------------------------------------------
// Simple Simulated Annealing heuristic for the MPMRSGAP master
// assignment problem, using the same two ingredients the Nested LBBD
// loop uses to evaluate one candidate x*, just swapped out for a cheap
// metaheuristic instead of an exact Benders loop:
//
//   f(x)      = sum_ir a_ir * x_ir                    (MasterProblem's own objective term)
//   Q_hat(x)  = RelaxedSubproblem::solve(x)            (rho-weighted UPPER estimate of the
//                                                        true expected recourse cost -- see
//                                                        relaxed_subproblem.h)
//
//   estimated objective(x) = f(x) - Q_hat(x)
//
// This is NOT exact: Q_hat(x) is only a valid bound on the true recourse
// cost Q(x) in the "everything materializes" scenario (see
// relaxed_subproblem.h's own class comment), not an unbiased estimate of
// the tree's true expected value -- so SA is optimizing a proxy, exactly
// like the pruning loop in solver_runner.cpp does, just as the objective
// driving the whole search instead of a one-shot bound. Intended as a
// FAST, self-contained alternative to the full Nested LBBD loop when an
// approximate assignment is good enough (e.g. to seed the exact method's
// MIP start the way solve_mrgap() does today, or as a standalone
// heuristic run in its own right).
//
// OPTIONAL RECOURSE CACHE (see heuristic_runner.h for how this is meant
// to be used end to end):
//   solve_sa_heuristic() optionally accepts a RecourseCache*, a map from
//   a candidate assignment's owner_of[] representation to a PREVIOUSLY,
//   EXACTLY evaluated expected recourse cost Q(x) (e.g. computed by
//   ga_recourse::RecourseEstimator over the real scenario tree, one
//   real GA solve per node that actually needs a reallocation decision
//   -- see ga_recourse.h). Whenever a candidate move's resulting x
//   matches a key already in the cache, THAT value is used in place of
//   Q_hat(x) for this candidate (skipping the RelaxedSubproblem solve
//   entirely) -- i.e. the search always prefers ground truth over the
//   cheap upper-bound proxy whenever it happens to already have it.
//   Every other candidate (not yet in the cache) still falls back to
//   RelaxedSubproblem::solve(), exactly as when no cache is supplied
//   (recourse_cache == nullptr, the default -- behavior is then
//   byte-for-byte identical to before this cache existed).
//
//   solve_sa_heuristic() itself never WRITES to the cache -- filling it
//   in (running the GA evaluator and recording the result) is the
//   caller's responsibility, typically done once per outer round by
//   heuristic_runner.cpp, which owns the cache's lifetime across many
//   solve_sa_heuristic() calls.
//
// SEARCH SPACE / MOVE:
//   A candidate solution is represented densely as x[i][r] in {0,1},
//   same shape/convention as MasterSolution::x -- but internally the
//   search walks a compact owner_of[r] array (owner_of[r] = the single
//   agent currently holding job r), since the assignment constraint
//   sum_i x_ir = 1 makes that representation exactly equivalent and
//   trivially keeps it satisfied by construction (every move just
//   changes one job's single owner, never creates/destroys ownership).
//   This is also the representation used as the RecourseCache's key
//   (see owner_of_from_x() / dense_x_from_owner() below), since it's
//   smaller and easier to hash than the dense nN x nR matrix while
//   carrying exactly the same information.
//
//   One move = reassign one random job r from its current owner to a
//   different, randomly chosen agent. Only the (single, current-code-
//   assumption) hard constraint MasterProblem::build() itself enforces
//   -- last-period agent(s)' deterministic capacity, sum_r q_ir^h x_ir
//   <= Q_i^h for i with t_i == nT -- is enforced as a HARD constraint
//   here too (a move that would violate it is rejected outright, before
//   ever calling the relaxed subproblem); every other agent's capacity
//   is deliberately left unconstrained, exactly as in MasterProblem,
//   since resolving it is the recourse mechanism's job, not the
//   assignment's.
//
// ACCEPTANCE: standard Metropolis criterion on the estimated objective
// above, geometric cooling (T <- T * cooling_rate each outer iteration).
// Always tracks (and returns) the best FEASIBLE estimated-objective
// solution seen, independent of the current (possibly worse, temporarily
// accepted) SA state at the end of the run.
//
// COST: every candidate move NOT already in the cache pays for one full
// RelaxedSubproblem::solve() call (a small rebuilt-from-scratch CPLEX
// MIP -- see relaxed_subproblem.h), which is far cheaper than a full
// ScenarioTree/TreeSolver sweep (or a full ga_recourse GA sweep) but not
// free; max_iterations should be set with that in mind for larger
// instances.
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"
#include "../include/relaxed_subproblem.h"

#include <cstdint>
#include <random>
#include <unordered_map>
#include <vector>

struct SAHeuristicParams {
    double initial_temperature = 100.0;    // T0
    double cooling_rate = 0.995;          // geometric: T <- T * cooling_rate, applied once per outer iteration
    int max_iterations = 100;            // number of candidate moves attempted
    int max_infeasible_redraws = 50;      // per iteration, how many times to redraw a move that violates the hard last-period capacity constraint before giving up on that iteration entirely
    bool verbose = true;                  // print progress every 50 iterations
};

struct SAHeuristicResult {
    std::vector<std::vector<double>> x;   // best FEASIBLE assignment found (dense, x[i][r])
    double revenue = 0.0;                 // sum a_ir x_ir at best x
    double recourse_estimate = 0.0;       // Q_hat/true recourse used to evaluate best x (see recourse_estimate_is_true below)
    double objective_value = 0.0;         // revenue - recourse_estimate, the quantity SA actually maximized
    bool recourse_estimate_is_true = false;   // true iff best x's recourse_estimate came from the cache (exact), not RelaxedSubproblem (an upper-bound proxy)
    int iterations_run = 0;               // candidate moves actually evaluated (<= params.max_iterations)
    int accepted_moves = 0;               // moves accepted (improving or via Metropolis criterion)
    int improving_updates = 0;            // times the tracked best was improved
    int cache_hits = 0;                   // number of candidate moves whose recourse came from recourse_cache instead of RelaxedSubproblem
};

// Owner-of representation of a candidate assignment: owner_of[r] = the
// single agent holding job r. Equivalent to (and derivable from) a dense
// x[i][r] via the assignment constraint sum_i x_ir = 1 -- see the class
// comment above for why this is SA's own internal search state, and
// therefore also the natural, compact key for RecourseCache below.
std::vector<int> owner_of_from_x(const Instance& instance, const std::vector<std::vector<double>>& x);

// Inverse of owner_of_from_x(): expands a compact owner_of[] back into a
// dense x[i][r] (same shape/convention as MasterSolution::x).
std::vector<std::vector<double>> dense_x_from_owner(const Instance& instance, const std::vector<int>& owner_of);

// Hash functor for owner_of[] vectors, so they can key a RecourseCache
// (std::vector has no default std::hash specialization). Simple
// order-sensitive combine -- fine here since owner_of[] entries are
// positional (owner_of[r] is always job r's owner), never reordered.
struct OwnerOfHash {
    std::size_t operator()(const std::vector<int>& v) const noexcept {
        std::size_t seed = v.size();
        for (int x : v) {
            // Boost::hash_combine-style mixing.
            seed ^= static_cast<std::size_t>(x) + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
        }
        return seed;
    }
};

// x (owner_of[] representation) -> a PREVIOUSLY, EXACTLY evaluated
// expected recourse cost Q(x) -- typically filled in by
// ga_recourse::RecourseEstimator::solve() over the real scenario tree
// (see heuristic_runner.h for the full round-by-round protocol). A
// stored value of -infinity means "proven structurally infeasible under
// the true recourse model", mirroring RelaxedSubproblem::solve()'s own
// convention for an infeasible x.
using RecourseCache = std::unordered_map<std::vector<int>, double, OwnerOfHash>;

// Runs the SA heuristic described above.
//
// instance     : the GAP-U instance.
// relaxed      : a RelaxedSubproblem already constructed against
//                `instance` (reused across every candidate move's
//                solve() call -- see relaxed_subproblem.h for why it
//                rebuilds its own model from scratch on every solve()
//                regardless, so reuse here only saves the IloEnv/IloCplex
//                object construction itself, not the per-call rebuild).
// initial_x    : starting assignment (dense, same shape as
//                MasterSolution::x). Must already satisfy the
//                assignment constraint (sum_i x_ir = 1 for every r) and
//                the last-period agent capacity constraint -- e.g. the
//                output of solve_mrgap() (mrgap.h), which satisfies
//                both (mrgap enforces every agent's capacity, a
//                strictly stronger condition). Throws std::invalid_argument
//                if initial_x violates either, and std::runtime_error if
//                neither the cache nor the RelaxedSubproblem reports
//                initial_x feasible.
// params       : SA hyperparameters, see SAHeuristicParams above.
// recourse_cache : optional (default nullptr, meaning "behave exactly as
//                before this parameter existed"). When supplied, every
//                candidate move (and the initial evaluation of
//                initial_x) first checks whether its own owner_of[]
//                already has an entry here; if so, that value is used
//                in place of RelaxedSubproblem::solve() for this
//                candidate (see the class comment's "OPTIONAL RECOURSE
//                CACHE" section). Read-only from this function's point
//                of view -- it is never written to here.
SAHeuristicResult solve_sa_heuristic(const Instance& instance,
    RelaxedSubproblem& relaxed,
    const std::vector<std::vector<double>>& initial_x,
    std::mt19937_64& rng,
    const SAHeuristicParams& params = SAHeuristicParams(),
    RecourseCache* recourse_cache = nullptr);

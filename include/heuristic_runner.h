// heuristic_runner.h
// -----------------------------------------------------------------------
// Alternates between two heuristics on the SAME instance, coupling a
// fast, cheap-relaxation-driven Simulated Annealing search over the
// master assignment x (sa_heuristic.h) with a slow-but-non-anticipative
// GA-based evaluation of the TRUE recourse cost Q(x) for one x per round
// (ga_recourse.h) -- so the search progressively upgrades its own
// objective for whatever x's it has actually paid to evaluate exactly,
// instead of trusting RelaxedSubproblem's cheap upper-bound estimate for
// those x's forever.
//
// ONE OUTER ROUND:
//   1. Run the SA heuristic (solve_sa_heuristic) to (re)optimize x. SA is
//      handed the SAME RecourseCache accumulated across every previous
//      round: whenever a candidate move it considers exactly matches an
//      x this runner has already evaluated with the GA, SA uses that
//      TRUE recourse cost instead of falling back to
//      RelaxedSubproblem::solve() for it (see sa_heuristic.h's
//      RecourseCache doc comment). Every OTHER candidate still uses the
//      cheap relaxed estimate, exactly as sa_heuristic.cpp always did.
//   2. Take SA's best x for this round and evaluate its TRUE expected
//      recourse cost Q(x) via ga_recourse::RecourseEstimator -- a single
//      forward, non-anticipative sweep of the real scenario tree, one GA
//      solve per node that actually needs a reallocation decision (see
//      ga_recourse.h for why this is per-NODE, not per-leaf-scenario).
//      Skipped (reusing the cached value) if this exact x was already
//      evaluated in an earlier round.
//   3. Record (x -> Q(x)) in the shared RecourseCache, so every future
//      SA round (this round's remainder and every subsequent round)
//      benefits from it. Update the best-known TRUE incumbent
//      (revenue - Q(x)) if this round's x improves on it.
//   4. Seed the next round's SA search from this round's x (so the
//      search doesn't restart from scratch) and repeat, until a stopping
//      criterion is met (max_outer_rounds, stop_on_repeated_x, or the
//      overall time_limit_seconds -- see below).
//
// This is NOT a proof of anything -- SA's own move acceptance during a
// round can still momentarily use the cheap relaxed estimate for x's it
// hasn't proven exactly, so its within-round trajectory is still only as
// good as that estimate; what accumulates round to round is a growing
// set of x's the search KNOWS the true cost of, which only ever makes
// future comparisons more accurate, never less.
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"
#include "../include/sa_heuristic.h"
#include "../include/ga_heuristic.h"
#include "../include/ga_mrgap.h"

#include <cstdint>
#include <string>
#include <vector>

struct HeuristicRunnerParams {
    // Passed through to every solve_sa_heuristic() call this round (its
    // own random_seed is advanced round to round internally -- see
    // heuristic_runner.cpp -- so consecutive rounds don't replay the
    // exact same search).
    SAHeuristicParams sa_params;

    // ga_recourse::RecourseEstimator::solve() settings, used once per
    // outer round (when the round's x isn't already in the cache) to
    // evaluate the TRUE recourse cost of that round's SA-chosen x.
    GAHeuristicParams ga_params;

    // GA settings for the INITIAL incumbent, used once at the very
    // start of run_heuristic() in place of the exact, CPLEX-based
    // solve_mrgap() (mrgap.h) -- see mrgap_ga.h for the model mapping
    // and its feasibility caveat relative to solve_mrgap().
    MrgapGAParams mrgap_ga_params;

    // Optional: when set, overrides BOTH sa_params.random_seed and
    // ga_params.ga_random_seed at the very start of run_heuristic() with
    // this single value -- lets a caller reproduce an entire run (the SA
    // search AND every GA recourse evaluation) from one seed instead of
    // having to keep two independent seeds in sync by hand. Unset
    // (default, std::nullopt) leaves sa_params.random_seed and
    // ga_params.ga_random_seed exactly as given, independently --
    // byte-for-byte the behavior from before this existed. The per-round
    // seed advancement in run_heuristic() (so consecutive rounds don't
    // replay the same search/GA trajectory) still applies on top of
    // whichever base seed ends up in effect.
    std::optional<std::uint64_t> global_seed = std::nullopt;

    // Outer-loop stopping criteria: whichever is hit first ends the run.
    //   - max_outer_rounds: hard cap on SA<->GA rounds.
    //   - stop_on_repeated_x: if true (default), the loop also stops the
    //     moment SA's best x for a round is IDENTICAL (same owner_of[])
    //     to the x fed INTO that round -- SA found nothing better given
    //     the current cache, so further rounds would just repeat the
    //     same evaluation for no benefit.
    int max_outer_rounds = 20;
    bool stop_on_repeated_x = true;

    bool verbose = false;
};

struct HeuristicRunnerResult {
    bool feasible = false;                        // true iff at least one round's x was GA-evaluated feasible
    std::vector<std::vector<double>> x;            // best TRUE-evaluated assignment found (dense, x[i][r])
    double revenue = 0.0;                          // sum a_ir x_ir at best x
    double recourse_cost = 0.0;                    // TRUE expected recourse cost Q(x) at best x (GA-evaluated, never the relaxed proxy)
    double objective_value = 0.0;                  // revenue - recourse_cost, the quantity this runner actually maximizes
    int outer_rounds_run = 0;
    int cache_size = 0;                            // distinct x's with an exact GA-evaluated recourse cost by the end
    double time_sec = 0.0;

    // MRGAP warm-start snapshot, for parity with RunResult::mrgap_x /
    // mrgap_time_sec (results_export.h) -- the SAME deterministic
    // initial assignment SA's very first round started from, captured
    // right after solve_mrgap() returns (BEFORE current_x gets
    // overwritten round to round by each round's SA result), plus the
    // wall-clock time that solve took. Populated only when the MRGAP
    // warm start itself succeeds -- see run_heuristic()'s early return
    // on MRGAP infeasibility, where these are left at their defaults.
    std::vector<std::vector<double>> mrgap_x;
    double mrgap_time_sec = 0.0;
};

int run_heuristic(const std::string& instance_name,
    const HeuristicRunnerParams& params = HeuristicRunnerParams(),
    double time_limit_seconds = 0.0,
    HeuristicRunnerResult* out_result = nullptr);
// sa_ga_runner.h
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
//      x this runner has already evaluated with the GA, SA uses that TRUE 
//      recourse cost instead of the proxy. Every OTHER candidate uses the 
//      GA-based proxy max(SAA proxy, GA relaxed all-ones bound); see 
//      saa_proxy.h and ga_scenario.h. RelaxedSubproblem (CPLEX) is no
//      longer used here.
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
#include "../include/sa_ga_results_export.h"
#include "../include/ga_scenario.h"

#include <cstdint>
#include <string>
#include <vector>

struct HeuristicRunnerParams {
    // Passed through to every solve_sa_heuristic() call (all randomness
    // comes from the shared rng -- see global_seed below).
    SAHeuristicParams sa_params;

    // ga_recourse::RecourseEstimator::solve() settings, used once per
    // outer round (when the round's x isn't already in the cache) to
    // evaluate the TRUE recourse cost of that round's SA-chosen x.
    GAHeuristicParams ga_params;

    // GA settings for the INITIAL incumbent, used once at the very
    // start of run_heuristic() in place of the exact, CPLEX-based 
    // solve_mrgap() (mrgap.h) -- see ga_mrgap.h for the model mapping
    // and its feasibility caveat relative to solve_mrgap().
    MrgapGAParams mrgap_ga_params;

    // Optional seed for the single std::mt19937_64 that run_heuristic()
    // creates and threads through EVERYTHING random: the MRGAP GA, every
    // SA round, and every GA recourse evaluation. Set it to reproduce an
    // entire run from one value. Unset (default, std::nullopt) seeds from
    // std::random_device, so runs are not reproducible. Because all
    // components share one engine, consecutive rounds naturally continue
    // the random stream instead of replaying the same trajectory.
    std::optional<std::uint64_t> global_seed = std::nullopt;

    // Outer-loop stopping criteria: whichever is hit first ends the run.
    //   - max_outer_rounds: hard cap on SA<->GA rounds.
    //   - stop_on_repeated_x: if true (default), the loop also stops when
    //     none of the candidates evaluated in a round (SA's best plus its
    //     elite set) improves the TRUE incumbent. -- SA found nothing
    //     better given the current cache, so further rounds would just 
    //     repeat the same evaluation for no benefit.
    int max_outer_rounds = 20;

    // SAA proxy used inside SA (see saa_proxy.h).
    int saa_scenarios = 30;
    // GA settings for every single-scenario solve (relaxed bound + SAA proxy).
    ga_scenario::Params scenario_ga_params;
    bool stop_on_repeated_x = true;

    bool verbose = false;
};

int run_heuristic(const std::string& instance_name,
    const HeuristicRunnerParams& params = HeuristicRunnerParams(),
    double time_limit_seconds = 0.0,
    HeuristicRunnerResult* out_result = nullptr);
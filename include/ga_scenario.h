// ga_scenario.h
// -----------------------------------------------------------------------
// CPLEX-free, GA-based solver for ONE full-information scenario of the
// recourse problem (fixed x, fixed gamma). Used for:
//   - the relaxed bound   : gamma = all ones, weighted by prod p_r;
//   - the SAA proxy       : weighted sum over sampled scenarios.
// Reuses ga_recourse::solve() (ga_heuristic.h) unchanged.
//
// MODEL (identical to RelaxedSubproblem for a single gamma):
//   each materialized job r owned by o either stays (cost 0) or moves to
//   a target a != o with t_a >= t_o (cost c[o][a][r]); EVERY agent's
//   capacity is enforced against the jobs finally sitting at it.
//
// NOTE: the GA returns an UPPER bound on each scenario's optimum, so
// results are heuristic (not valid lower bounds on Q(x)), and a
// "no feasible solution found" result (-inf) is not a proof of
// infeasibility. Retries reduce, but do not remove, that risk.
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace ga_scenario {

    struct Params {
        int population_size = 28;
        int generations = 10;
        double mutation_rate = 0.28;
        double decrease_rate = 0.06;
        int growth_period = 8;
        int max_m = 4;
        int max_k = 3;
        int stop_after_stagnation = 4;
        int threshold_for_worse = 2;
        std::size_t max_excluded = 15;
        int retries = 0;   // extra GA runs (new seed) if the first result is infeasible
    };

    struct Sample {
        std::vector<std::vector<int>> gamma;   // distinct scenarios, gamma[k][r] in {0,1}
        std::vector<double> weight;            // frequency / K, sums to 1
    };

    Sample draw_sample(const Instance& inst, int K, std::mt19937_64& rng);

    inline std::uint64_t mix_seed(std::uint64_t a, std::uint64_t b) {
        std::uint64_t x = a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2));
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    // Minimum reallocation cost (UNweighted) found for the scenario gamma
    // under the assignment owner_of[r]. Returns -infinity if no feasible
    // reallocation was found. Thread-safe (no shared state).
    double solve_scenario(const Instance& inst, const std::vector<int>& owner_of,
        const std::vector<int>& gamma, std::uint64_t seed, const Params& params = Params());

} // namespace ga_scenario
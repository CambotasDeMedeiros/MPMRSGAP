// sa_heuristic.h
// -----------------------------------------------------------------------
// Simulated Annealing over the master assignment x (owner_of[] form).
//
//   estimated objective(x) = f(x) - Q_hat(x),   f(x) = sum_r a[owner_of[r]][r]
//
// Q_hat is supplied through a RecourseProxy callable, so the SAME search
// can run on top of:
//   - SAARecourse::estimate (saa_recourse.h)  -- default, CPLEX-free, cheap;
// A RecourseCache of exactly (GA-)evaluated Q(x) values, if supplied,
// always takes precedence over the proxy (never written to here; see
// sa_ga_runner.h). A cached / proxy value of -infinity means "x is
// infeasible" and the move is rejected.
//
// DESIGN NOTES:
//   1. TEMPERATURE SCHEDULE. The old fixed T0 = 100, cooling 0.995 over
//      100 iterations ended at T ~ 60, i.e. close to a random walk for
//      objective deltas of order 10. Now:
//        - T0 is AUTO-CALIBRATED (initial_temperature <= 0) from the mean
//          |delta| of a few random moves at the starting x, so that an
//          average worsening move is accepted with probability
//          initial_accept_prob at the start;
//        - the geometric rate is DERIVED so that after max_iterations the
//          temperature is exactly T0 * final_temperature_ratio.
//      A positive initial_temperature disables calibration (T0 fixed),
//      the rate is still derived from final_temperature_ratio.
//   2. SWAP MOVES. With probability swap_move_probability a move
//      exchanges the owners of two jobs held by different agents, in
//      addition to the single-job reassignment. Swaps keep every agent's
//      job COUNT, which matters when the hard last-period capacity
//      rejects most single moves.
//   3. The proxy is a callable (see above); the hard capacity check is
//      generalized to moves that change up to two jobs.
//
// HARD CONSTRAINT: exactly as in MasterProblem::build(), the individual
// capacity of the last-period agent is enforced ONLY when exactly one
// agent has t_i == nT; every other agent's capacity is left to recourse.
//
// CAVEAT: SA optimizes a PROXY of the recourse cost; what accumulates in
// the cache is ground truth. Nothing here is a proof of optimality.
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"

#include <cstdint>
#include <functional>
#include <random>
#include <chrono>
#include <optional>
#include <unordered_map>
#include <vector>

struct SAHeuristicParams {
    // <= 0 : auto-calibrate T0 from random moves at the starting x.
    double initial_temperature = 0.0;
    // Auto-calibration target: probability of accepting an AVERAGE
    // worsening move at T0 (clamped to [0.01, 0.99]).
    double initial_accept_prob = 0.5;
    // T_end / T0; cooling rate = ratio^(1 / max_iterations).
    double final_temperature_ratio = 0.01;
    int calibration_samples = 30;
    // With a cheap proxy (SAA) thousands of iterations cost milliseconds;
    // with the RelaxedSubproblem proxy lower this (each call builds a CPLEX env).
    int max_iterations = 3000;
    // Probability that a move is a two-job swap instead of a single reassignment.
    double swap_move_probability = 0.3;
    // Per iteration, redraws of a move violating the hard last-period capacity.
    int max_infeasible_redraws = 50;
    bool verbose = true;   // progress every 500 iterations
    int elite_size = 5;    // best distinct proxy-evaluated x's reported for GA evaluation

    std::optional<std::chrono::steady_clock::time_point> deadline;
};

struct SAHeuristicResult {
    std::vector<std::vector<double>> x;   // best FEASIBLE assignment found (dense, x[i][r])
    double revenue = 0.0;
    double recourse_estimate = 0.0;       // proxy or cached true value used for best x
    double objective_value = 0.0;         // revenue - recourse_estimate
    bool recourse_estimate_is_true = false;
    int iterations_run = 0;
    int accepted_moves = 0;
    int improving_updates = 0;
    int cache_hits = 0;
    int skipped_by_threshold = 0;
    int skipped_by_lower_bound = 0;
    std::vector<std::vector<int>> elite_owner_of;   // best distinct proxy-evaluated x's, best first
    double initial_temperature_used = 0.0;
    double final_temperature = 0.0;
};

std::vector<int> owner_of_from_x(const Instance& instance, const std::vector<std::vector<double>>& x);
std::vector<std::vector<double>> dense_x_from_owner(const Instance& instance, const std::vector<int>& owner_of);

struct OwnerOfHash {
    std::size_t operator()(const std::vector<int>& v) const noexcept {
        std::size_t seed = v.size();
        for (int x : v) {
            seed ^= static_cast<std::size_t>(x) + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
        }
        return seed;
    }
};

// owner_of[] -> previously, EXACTLY evaluated Q(x); -infinity = proven infeasible.
using RecourseCache = std::unordered_map<std::vector<int>, double, OwnerOfHash>;

// owner_of[] -> estimated Q(x) (must be cheap and thread-agnostic here:
// called from the SA thread only). -infinity = infeasible.
using RecourseProxy = std::function<double(const std::vector<int>&)>;

// initial_x must satisfy the assignment constraint and the hard last-period
// capacity (throws std::invalid_argument otherwise). If initial_x is known
// infeasible (cache/proxy return -inf) SA does NOT throw any more: it starts
// from it with objective -inf, so the first feasible neighbour is accepted.
// lower_bound (optional): cheap proxy that is a valid LOWER bound on Q(x). 
// If lower_bound(x) exceeds the largest Q that could still be accepted at the
// current temperature, the move is rejected without calling the (expensive) proxy.
// Returns -infinity for a known-infeasible x.
SAHeuristicResult solve_sa_heuristic(const Instance& instance,
    const RecourseProxy& proxy,
    const std::vector<std::vector<double>>& initial_x,
    std::mt19937_64& rng,
    const SAHeuristicParams& params = SAHeuristicParams(),
    RecourseCache* recourse_cache = nullptr,
    const RecourseProxy* lower_bound = nullptr);
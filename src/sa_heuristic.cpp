// sa_heuristic.cpp
// -----------------------------------------------------------------------
// See sa_heuristic.h for the algorithm description and the optional
// RecourseCache protocol.
// -----------------------------------------------------------------------
#include "../include/sa_heuristic.h"
#include "../include/constants.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>

std::vector<int> owner_of_from_x(const Instance& instance, const std::vector<std::vector<double>>& x) {
    std::vector<int> owner_of(instance.nR, -1);
    for (int r = 0; r < instance.nR; ++r) {
        for (int i = 0; i < instance.nN; ++i) {
            if (x[i][r] > 0.5) {
                owner_of[r] = i;
                break;
            }
        }
    }
    return owner_of;
}

std::vector<std::vector<double>> dense_x_from_owner(const Instance& instance, const std::vector<int>& owner_of) {
    std::vector<std::vector<double>> x(instance.nN, std::vector<double>(instance.nR, 0.0));
    for (int r = 0; r < instance.nR; ++r) {
        x[owner_of[r]][r] = 1.0;
    }
    return x;
}

namespace {

    double compute_revenue(const Instance& inst, const std::vector<int>& owner_of) {
        double revenue = 0.0;
        for (int r = 0; r < inst.nR; ++r) {
            revenue += inst.a[owner_of[r]][r];
        }
        return revenue;
    }

    // Agents whose LAST-PERIOD capacity is enforced here as a HARD, individual
    // constraint -- mirrors MasterProblem::build()'s own conditional exactly:
    // added only when EXACTLY ONE agent has t_i == nT. When more than one agent
    // shares the last period, MasterProblem does NOT hard-constrain them
    // individually either -- they can trade jobs among themselves (Subproblem's
    // bidirectional same-period eligibility / RelaxedSubproblem's period-based
    // eligibility, both already generalized), so a hard per-agent cap here would
    // wrongly reject moves that are only infeasible in isolation and perfectly
    // fine once trading is accounted for. relaxed.solve() (called on every
    // candidate move regardless) already evaluates that correctly, so returning
    // an empty list here simply defers those agents to it, exactly like every
    // other non-hard-constrained agent.
    std::vector<int> identify_hard_capacity_agents(const Instance& inst) {
        std::vector<int> agents;
        for (int i = 0; i < inst.nN; ++i) {
            if (inst.t[i] == inst.nT) {
                agents.push_back(i);
            }
        }
        if (agents.size() != 1) {
            return {};
        }
        return agents;
    }

    std::vector<int> identify_last_period_agents(const Instance& inst) {
        std::vector<int> agents;
        for (int i = 0; i < inst.nN; ++i) {
            if (inst.t[i] == inst.nT) {
                agents.push_back(i);
            }
        }
        return agents;
    }

    // usage[i][h], for i in hard_capacity_agents only -- see identify_hard_capacity_agents().
    std::unordered_map<int, std::vector<double>> compute_last_period_usage(
        const Instance& inst, const std::vector<int>& owner_of, const std::vector<int>& hard_capacity_agents) {
        std::unordered_map<int, std::vector<double>> usage;
        for (int i : hard_capacity_agents) {
            usage[i] = std::vector<double>(inst.nH, 0.0);
        }
        for (int r = 0; r < inst.nR; ++r) {
            const int i = owner_of[r];
            auto it = usage.find(i);
            if (it != usage.end()) {
                for (int h = 0; h < inst.nH; ++h) {
                    it->second[h] += inst.q[i][h][r];
                }
            }
        }
        return usage;
    }

    bool fits_capacity(const Instance& inst, int agent, const std::vector<double>& usage_after) {
        for (int h = 0; h < inst.nH; ++h) {
            if (usage_after[h] > inst.Q[agent][h] + EPS) {
                return false;
            }
        }
        return true;
    }

    // Looks up owner_of in recourse_cache (if supplied). Returns true
    // and sets *out_value on a hit; leaves *out_value untouched on a
    // miss (caller falls back to RelaxedSubproblem::solve()).
    bool try_cache_lookup(const RecourseCache* recourse_cache, const std::vector<int>& owner_of, double* out_value) {
        if (!recourse_cache) {
            return false;
        }
        auto it = recourse_cache->find(owner_of);
        if (it == recourse_cache->end()) {
            return false;
        }
        *out_value = it->second;
        return true;
    }

} // namespace

SAHeuristicResult solve_sa_heuristic(const Instance& instance,
    RelaxedSubproblem& relaxed,
    const std::vector<std::vector<double>>& initial_x,
    std::mt19937_64& rng,
    const SAHeuristicParams& params,
    RecourseCache* recourse_cache) {

    const int nN = instance.nN;
    const int nR = instance.nR;
    const int nH = instance.nH;

    // --- Validate initial_x and derive owner_of[] -------------------------
    // (owner_of[] is the search's own compact state -- see class comment
    // in sa_heuristic.h for why this representation keeps the
    // assignment constraint satisfied by construction.)
    std::vector<int> owner_of(nR, -1);
    for (int r = 0; r < nR; ++r) {
        int owners_found = 0;
        for (int i = 0; i < nN; ++i) {
            if (initial_x[i][r] > 0.5) {
                owner_of[r] = i;
                ++owners_found;
            }
        }
        if (owners_found != 1) {
            throw std::invalid_argument("solve_sa_heuristic: initial_x violates the assignment "
                "constraint for job " + std::to_string(r) + " (expected exactly one owner, found "
                + std::to_string(owners_found) + ").");
        }
    }
    const std::vector<int> last_period_agents = identify_hard_capacity_agents(instance);
    std::unordered_map<int, std::vector<double>> usage =
        compute_last_period_usage(instance, owner_of, last_period_agents);
    for (int i : last_period_agents) {
        if (!fits_capacity(instance, i, usage.at(i))) {
            throw std::invalid_argument("solve_sa_heuristic: initial_x violates agent "
                + std::to_string(i) + "'s last-period capacity constraint.");
        }
    }

    // --- RNG -----------------------------------------------------------------
    std::uniform_int_distribution<int> job_dist(0, nR - 1);
    std::uniform_int_distribution<int> agent_dist(0, nN - 1);
    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);

    SAHeuristicResult result;

    // --- Initial evaluation ----------------------------------------------------
    // Prefer a cached TRUE recourse cost for initial_x if one exists;
    // only fall back to the cheap RelaxedSubproblem estimate otherwise
    // (see sa_heuristic.h's "OPTIONAL RECOURSE CACHE" section).
    double current_revenue = compute_revenue(instance, owner_of);

    double initial_q_hat;
    bool initial_is_true = try_cache_lookup(recourse_cache, owner_of, &initial_q_hat);
    if (!initial_is_true) {
        initial_q_hat = relaxed.solve(dense_x_from_owner(instance, owner_of));
    }
    if (initial_q_hat == -std::numeric_limits<double>::infinity()) {
        throw std::runtime_error("solve_sa_heuristic: initial_x is reported infeasible "
            "(checked against the recourse cache, then the aggregated 'everything materializes' "
            "relaxation) -- cannot start SA from it.");
    }
    double current_objective = current_revenue - initial_q_hat;

    std::vector<int> best_owner_of = owner_of;
    double best_revenue = current_revenue;
    double best_recourse = initial_q_hat;
    double best_objective = current_objective;
    bool best_is_true = initial_is_true;

    double temperature = params.initial_temperature;

    for (int iter = 0; iter < params.max_iterations; ++iter) {
        result.iterations_run = iter + 1;

        // --- Draw a feasible candidate move -----------------------------------
        int r = -1;
        int old_agent = -1;
        int new_agent = -1;
        bool found_feasible_move = false;

        for (int attempt = 0; attempt < params.max_infeasible_redraws; ++attempt) {
            r = job_dist(rng);
            old_agent = owner_of[r];
            new_agent = agent_dist(rng);
            if (new_agent == old_agent) {
                continue;
            }

            // Hard feasibility check: only matters if new_agent is a
            // last-period agent (the only agent(s) with a capacity
            // constraint in MasterProblem itself -- see build()).
            auto usage_it = usage.find(new_agent);
            if (usage_it != usage.end()) {
                std::vector<double> after = usage_it->second;
                for (int h = 0; h < nH; ++h) {
                    after[h] += instance.q[new_agent][h][r];
                }
                if (!fits_capacity(instance, new_agent, after)) {
                    continue;   // redraw -- this move would blow new_agent's hard capacity
                }
            }

            found_feasible_move = true;
            break;
        }

        if (!found_feasible_move) {
            // No move satisfying the hard capacity constraint was found
            // in max_infeasible_redraws tries this iteration -- skip it
            // (still counts toward iterations_run/cooling).
            temperature *= params.cooling_rate;
            if (params.verbose && (iter % 50 == 0)) {
                std::cout << "  [SA] iter " << iter << ": no feasible move found, T = " << temperature << "\n";
            }
            continue;
        }

        // --- Evaluate the candidate ---------------------------------------------
        owner_of[r] = new_agent;   // tentatively apply

        double candidate_q_hat;
        const bool candidate_is_true = try_cache_lookup(recourse_cache, owner_of, &candidate_q_hat);
        if (candidate_is_true) {
            ++result.cache_hits;
        }
        else {
            candidate_q_hat = relaxed.solve(dense_x_from_owner(instance, owner_of));
        }

        bool candidate_feasible;
        double candidate_revenue = current_revenue;
        double candidate_objective;
        if (candidate_q_hat == -std::numeric_limits<double>::infinity()) {
            // Infeasible -- whether that came from the cache (proven
            // infeasible under the TRUE recourse model) or the relaxed
            // model (a valid NECESSARY condition for the real tree too
            // -- see relaxed_subproblem.h) -- never accept.
            candidate_feasible = false;
            candidate_objective = -std::numeric_limits<double>::infinity();
        }
        else {
            candidate_feasible = true;
            candidate_revenue = current_revenue - instance.a[old_agent][r] + instance.a[new_agent][r];
            candidate_objective = candidate_revenue - candidate_q_hat;
        }

        const double delta = candidate_objective - current_objective;
        bool accept;
        if (!candidate_feasible) {
            accept = false;
        }
        else if (delta >= 0.0) {
            accept = true;
        }
        else {
            const double accept_prob = std::exp(delta / std::max(temperature, 1e-12));
            accept = unit_dist(rng) < accept_prob;
        }

        if (accept) {
            // Commit the move: update usage, revenue, current_objective.
            auto old_usage_it = usage.find(old_agent);
            if (old_usage_it != usage.end()) {
                for (int h = 0; h < nH; ++h) {
                    old_usage_it->second[h] -= instance.q[old_agent][h][r];
                }
            }
            auto new_usage_it = usage.find(new_agent);
            if (new_usage_it != usage.end()) {
                for (int h = 0; h < nH; ++h) {
                    new_usage_it->second[h] += instance.q[new_agent][h][r];
                }
            }

            current_revenue = candidate_revenue;
            current_objective = candidate_objective;
            ++result.accepted_moves;

            if (current_objective > best_objective) {
                best_objective = current_objective;
                best_revenue = current_revenue;
                best_recourse = candidate_q_hat;
                best_owner_of = owner_of;
                best_is_true = candidate_is_true;
                ++result.improving_updates;
            }
        }
        else {
            owner_of[r] = old_agent;   // revert the tentative move
        }

        temperature *= params.cooling_rate;

        if (params.verbose && (iter % 50 == 0)) {
            std::cout << "  [SA] iter " << iter << ": current = " << current_objective
                << ", best = " << best_objective << ", T = " << temperature << "\n";
        }
    }

    result.x = dense_x_from_owner(instance, best_owner_of);
    result.revenue = best_revenue;
    result.recourse_estimate = best_recourse;
    result.objective_value = best_objective;
    result.recourse_estimate_is_true = best_is_true;

    if (params.verbose) {
        std::cout << "\n[SA] Finished after " << result.iterations_run << " iterations.\n"
            << "  Best objective       = " << result.objective_value
            << (result.recourse_estimate_is_true ? "  (TRUE recourse, from cache)" : "  (relaxed recourse estimate)") << "\n"
            << "  Revenue f(x*)        = " << result.revenue << "\n"
            << "  Recourse used        = " << result.recourse_estimate << "\n"
            << "  Accepted moves       = " << result.accepted_moves << "\n"
            << "  Improving updates    = " << result.improving_updates << "\n"
            << "  Cache hits           = " << result.cache_hits << "\n";
    }

    return result;
}

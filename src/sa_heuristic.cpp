// sa_heuristic.cpp
// -----------------------------------------------------------------------
// See sa_heuristic.h for the algorithm, the calibrated schedule and the
// swap move.
// -----------------------------------------------------------------------
#include "../include/sa_heuristic.h"
#include "../include/constants.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <chrono>
#include <string>
#include <unordered_map>

std::vector<int> owner_of_from_x(const Instance& instance, const std::vector<std::vector<double>>& x) {
    std::vector<int> owner_of(instance.nR, -1);
    for (int r = 0; r < instance.nR; ++r) {
        for (int i = 0; i < instance.nN; ++i) {
            if (x[i][r] > 0.5) { owner_of[r] = i; break; }
        }
    }
    return owner_of;
}

std::vector<std::vector<double>> dense_x_from_owner(const Instance& instance, const std::vector<int>& owner_of) {
    std::vector<std::vector<double>> x(instance.nN, std::vector<double>(instance.nR, 0.0));
    for (int r = 0; r < instance.nR; ++r) x[owner_of[r]][r] = 1.0;
    return x;
}

namespace {

    struct Change { int job; int from; int to; };

    double compute_revenue(const Instance& inst, const std::vector<int>& owner_of) {
        double revenue = 0.0;
        for (int r = 0; r < inst.nR; ++r) {
            revenue += inst.a[owner_of[r]][r];
            if (bool_penalty_for_no_materialization) {
                revenue -= value_penalty_for_no_materialization * inst.a[owner_of[r]][r] * (1 - inst.p[r]);
            }
        }
        return revenue;
    }

    // Mirrors MasterProblem::build(): the individual last-period capacity is a
    // hard constraint only when EXACTLY ONE agent has t_i == nT.
    std::vector<int> identify_hard_capacity_agents(const Instance& inst) {
        std::vector<int> agents;
        for (int i = 0; i < inst.nN; ++i) if (inst.t[i] == inst.nT) agents.push_back(i);
        if (agents.size() != 1) return {};
        return agents;
    }

    std::unordered_map<int, std::vector<double>> compute_usage(
        const Instance& inst, const std::vector<int>& owner_of, const std::vector<int>& hard_agents) {
        std::unordered_map<int, std::vector<double>> usage;
        for (int i : hard_agents) usage[i] = std::vector<double>(inst.nH, 0.0);
        for (int r = 0; r < inst.nR; ++r) {
            auto it = usage.find(owner_of[r]);
            if (it != usage.end())
                for (int h = 0; h < inst.nH; ++h) it->second[h] += inst.q[owner_of[r]][h][r];
        }
        return usage;
    }

    bool fits_capacity(const Instance& inst, int agent, const std::vector<double>& usage_after) {
        for (int h = 0; h < inst.nH; ++h)
            if (usage_after[h] > inst.Q[agent][h] + EPS) return false;
        return true;
    }

    bool try_cache_lookup(const RecourseCache* cache, const std::vector<int>& owner_of, double* out) {
        if (!cache) return false;
        auto it = cache->find(owner_of);
        if (it == cache->end()) return false;
        *out = it->second;
        return true;
    }

} // namespace

SAHeuristicResult solve_sa_heuristic(const Instance& instance,
    const RecourseProxy& proxy,
    const std::vector<std::vector<double>>& initial_x,
    std::mt19937_64& rng,
    const SAHeuristicParams& params,
    RecourseCache* recourse_cache,
    const RecourseProxy* lower_bound) {

    const int nN = instance.nN;
    const int nR = instance.nR;
    const int nH = instance.nH;
    const double inf = std::numeric_limits<double>::infinity();

    // --- Validate initial_x, derive owner_of[] ---------------------------
    std::vector<int> owner_of(nR, -1);
    for (int r = 0; r < nR; ++r) {
        int found = 0;
        for (int i = 0; i < nN; ++i) {
            if (initial_x[i][r] > 0.5) { owner_of[r] = i; ++found; }
        }
        if (found != 1) {
            throw std::invalid_argument("solve_sa_heuristic: initial_x violates the assignment "
                "constraint for job " + std::to_string(r) + " (found " + std::to_string(found) + " owners).");
        }
    }
    const std::vector<int> hard_agents = identify_hard_capacity_agents(instance);
    std::unordered_map<int, std::vector<double>> usage = compute_usage(instance, owner_of, hard_agents);
    for (int i : hard_agents) {
        if (!fits_capacity(instance, i, usage.at(i))) {
            throw std::invalid_argument("solve_sa_heuristic: initial_x violates agent "
                + std::to_string(i) + "'s last-period capacity constraint.");
        }
    }

    std::uniform_int_distribution<int> job_dist(0, nR - 1);
    std::uniform_int_distribution<int> agent_dist(0, nN - 1);
    std::uniform_real_distribution<double> unit(0.0, 1.0);

    SAHeuristicResult result;

    // Cache first (ground truth), proxy otherwise.
    auto evaluate = [&](const std::vector<int>& owner, bool& is_true) {
        double q;
        is_true = try_cache_lookup(recourse_cache, owner, &q);
        if (!is_true) q = proxy(owner);
        return q;
        };

    // --- Hard-capacity check for a (1- or 2-job) move ---------------------
    auto hard_ok = [&](const std::array<Change, 2>& ch, int n) {
        if (usage.empty()) return true;
        std::unordered_map<int, std::vector<double>> tmp;
        for (int k = 0; k < n; ++k) {
            for (int agent : { ch[k].from, ch[k].to }) {
                auto it = usage.find(agent);
                if (it != usage.end() && !tmp.count(agent)) tmp[agent] = it->second;
            }
        }
        for (int k = 0; k < n; ++k) {
            auto f = tmp.find(ch[k].from);
            if (f != tmp.end())
                for (int h = 0; h < nH; ++h) f->second[h] -= instance.q[ch[k].from][h][ch[k].job];
            auto t = tmp.find(ch[k].to);
            if (t != tmp.end())
                for (int h = 0; h < nH; ++h) t->second[h] += instance.q[ch[k].to][h][ch[k].job];
        }
        for (const auto& [agent, u] : tmp) if (!fits_capacity(instance, agent, u)) return false;
        return true;
        };

    // --- Move generator: single reassignment or two-job swap --------------
    auto draw_move = [&](std::array<Change, 2>& ch, int& n) -> bool {
        for (int attempt = 0; attempt < params.max_infeasible_redraws; ++attempt) {
            if (nR >= 2 && nN >= 2 && unit(rng) < params.swap_move_probability) {
                const int r1 = job_dist(rng);
                const int r2 = job_dist(rng);
                if (r1 == r2 || owner_of[r1] == owner_of[r2]) continue;
                ch[0] = { r1, owner_of[r1], owner_of[r2] };
                ch[1] = { r2, owner_of[r2], owner_of[r1] };
                n = 2;
            }
            else {
                const int r = job_dist(rng);
                const int to = agent_dist(rng);
                if (to == owner_of[r]) continue;
                ch[0] = { r, owner_of[r], to };
                n = 1;
            }
            if (hard_ok(ch, n)) return true;
        }
        return false;
        };

    auto revenue_delta = [&](const std::array<Change, 2>& ch, int n) {
        double d = 0.0;
        for (int k = 0; k < n; ++k) d += instance.a[ch[k].to][ch[k].job] - instance.a[ch[k].from][ch[k].job];
        return d;
        };
    auto apply = [&](const std::array<Change, 2>& ch, int n) { for (int k = 0; k < n; ++k) owner_of[ch[k].job] = ch[k].to; };
    auto revert = [&](const std::array<Change, 2>& ch, int n) { for (int k = 0; k < n; ++k) owner_of[ch[k].job] = ch[k].from; };

    // --- Initial evaluation ------------------------------------------------
    double current_revenue = compute_revenue(instance, owner_of);
    bool initial_is_true = false;
    const double initial_q = evaluate(owner_of, initial_is_true);
    const bool initial_feasible = (initial_q != -inf);
    // Known-infeasible start is allowed: objective -inf => any feasible neighbour is accepted.
    double current_objective = initial_feasible ? (current_revenue - initial_q) : -inf;

    std::vector<int> best_owner_of = owner_of;
    double best_revenue = current_revenue;
    double best_recourse = initial_feasible ? initial_q : 0.0;
    double best_objective = current_objective;
    bool best_is_true = initial_is_true;

    // --- Temperature schedule ---------------------------------------------
    double T0 = params.initial_temperature;
    if (T0 <= 0.0) {
        double sum_abs = 0.0;
        int count = 0;
        if (initial_feasible) {
            for (int s = 0; s < params.calibration_samples; ++s) {
                std::array<Change, 2> ch; int n = 0;
                if (!draw_move(ch, n)) continue;
                apply(ch, n);
                bool t;
                const double q = evaluate(owner_of, t);
                revert(ch, n);
                if (q == -inf) continue;
                const double obj = current_revenue + revenue_delta(ch, n) - q;
                sum_abs += std::abs(obj - current_objective);
                ++count;
            }
        }
        const double p0 = std::min(0.99, std::max(0.01, params.initial_accept_prob));
        T0 = (count > 0 && sum_abs > 1e-9) ? (sum_abs / count) / std::log(1.0 / p0) : 10.0;
    }
    const double ratio = std::min(1.0, std::max(1e-9, params.final_temperature_ratio));
    const double cooling = std::pow(ratio, 1.0 / static_cast<double>(std::max(1, params.max_iterations)));
    double temperature = T0;
    result.initial_temperature_used = T0;

    std::unordered_map<std::vector<int>, double, OwnerOfHash> seen;   // owner -> best proxy objective

    for (int iter = 0; iter < params.max_iterations; ++iter) {

        if (params.deadline && std::chrono::steady_clock::now() >= *params.deadline) {
            break;
        }

        result.iterations_run = iter + 1;

        std::array<Change, 2> ch; int n = 0;
        if (!draw_move(ch, n)) {
            temperature *= cooling;
            continue;
        }

        apply(ch, n);   // tentative

        const double cand_revenue = current_revenue + revenue_delta(ch, n);
        const double u = std::max(unit(rng), 1e-300);
        // accept  <=>  cand_revenue - Q >= current_objective + T*ln(u)
        const double thr = current_objective + std::max(temperature, 1e-12) * std::log(u);
        const double Q_max = cand_revenue - thr;   // +inf if current is infeasible

        bool cand_true = false;
        double q = 0.0;

        if (try_cache_lookup(recourse_cache, owner_of, &q)) {
            cand_true = true;
            ++result.cache_hits;
        }
        else if (Q_max < 0.0) {   // recourse cost is never negative
            ++result.skipped_by_threshold;
            revert(ch, n);
            temperature *= cooling;
            continue;
        }
        else if (lower_bound && (*lower_bound)(owner_of) > Q_max) {   // also catches -inf
            ++result.skipped_by_lower_bound;
            revert(ch, n);
            temperature *= cooling;
            continue;
        }
        else {
            q = proxy(owner_of);
        }

        const bool cand_feasible = (q != -inf);
        double cand_objective = -inf;
        bool accept = false;
        if (cand_feasible) {
            cand_objective = cand_revenue - q;
            accept = cand_objective >= thr;
            if (!cand_true) {
                auto [it, ins] = seen.try_emplace(owner_of, cand_objective);
                if (!ins) it->second = std::max(it->second, cand_objective);
            }
        }

        if (accept) {
            for (int k = 0; k < n; ++k) {
                auto f = usage.find(ch[k].from);
                if (f != usage.end())
                    for (int h = 0; h < nH; ++h) f->second[h] -= instance.q[ch[k].from][h][ch[k].job];
                auto t = usage.find(ch[k].to);
                if (t != usage.end())
                    for (int h = 0; h < nH; ++h) t->second[h] += instance.q[ch[k].to][h][ch[k].job];
            }
            current_revenue = cand_revenue;
            current_objective = cand_objective;
            ++result.accepted_moves;

            if (current_objective > best_objective) {
                best_objective = current_objective;
                best_revenue = current_revenue;
                best_recourse = q;
                best_owner_of = owner_of;
                best_is_true = cand_true;
                ++result.improving_updates;
            }
        }
        else {
            revert(ch, n);
        }

        temperature *= cooling;

        if (params.verbose && iter % 500 == 0) {
            std::cout << "  [SA] iter " << iter << ": current = " << current_objective
                << ", best = " << best_objective << ", T = " << temperature << "\n";
        }
    }

    result.final_temperature = temperature;
    {
        std::vector<std::pair<double, std::vector<int>>> v;
        v.reserve(seen.size());
        for (auto& [o, val] : seen) v.emplace_back(val, o);
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int k = 0; k < static_cast<int>(v.size()) && k < params.elite_size; ++k)
            result.elite_owner_of.push_back(v[k].second);
    }
    result.x = dense_x_from_owner(instance, best_owner_of);
    result.revenue = best_revenue;
    result.recourse_estimate = best_recourse;
    result.objective_value = best_objective;
    result.recourse_estimate_is_true = best_is_true;

    if (params.verbose) {
        std::cout << "\n[SA] " << result.iterations_run << " iterations, T0 = " << T0
            << " -> T = " << temperature << "\n"
            << "  Best objective = " << result.objective_value
            << (best_is_true ? " (TRUE recourse, from cache)" : " (proxy recourse)") << "\n"
            << "  Revenue = " << result.revenue << ", recourse used = " << result.recourse_estimate << "\n"
            << "  Accepted = " << result.accepted_moves << ", improving = " << result.improving_updates
            << ", cache hits = " << result.cache_hits << "\n";
    }
    return result;
}

//SAHeuristicResult solve_sa_heuristic(const Instance& instance,
//    RelaxedSubproblem& relaxed,
//    const std::vector<std::vector<double>>& initial_x,
//    std::mt19937_64& rng,
//    const SAHeuristicParams& params,
//    RecourseCache* recourse_cache) {
//    RecourseProxy proxy = [&](const std::vector<int>& owner) {
//        return relaxed.solve(dense_x_from_owner(instance, owner));
//        };
//    return solve_sa_heuristic(instance, proxy, initial_x, rng, params, recourse_cache);
//}
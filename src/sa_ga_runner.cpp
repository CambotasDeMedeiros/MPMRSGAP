// sa_ga_runner.cpp
// -----------------------------------------------------------------------
// See sa_ga_runner.h for the round-by-round protocol.
// -----------------------------------------------------------------------
#include "../include/sa_ga_runner.h"

#include "../include/read_instance.h"
#include "../include/sa_heuristic.h"
#include "../include/ga_mrgap.h"
#include "../include/scenario_tree.h"
#include "../include/ga_heuristic.h"
#include "../include/sa_ga_results_export.h"
#include "../include/saa_proxy.h"
#include "../include/ga_scenario.h"
#include <filesystem>

#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>

int run_heuristic(const std::string& instance_name, const HeuristicRunnerParams& params,
    double time_limit_seconds, HeuristicRunnerResult* out_result) {

    std::filesystem::create_directories("output");

    HeuristicRunnerParams effective_params = params;
    std::mt19937_64 rng(effective_params.global_seed.value_or(std::random_device{}()));

    Instance inst = read_instance(instance_name);

    const auto run_start_time = std::chrono::steady_clock::now();
    auto elapsed_seconds = [&run_start_time]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start_time).count();
        };
    auto time_limit_exceeded = [&]() {
        return time_limit_seconds > 0.0 && elapsed_seconds() >= time_limit_seconds;
        };

    HeuristicRunnerResult result;
    MRGAPHeuristicResult mrgap_result;
    std::vector<std::vector<double>> current_x;

    // Solve the MRGAP
    try {
        const auto mrgap_start = std::chrono::steady_clock::now();
        mrgap_result = solve_mrgap_ga(inst, rng, effective_params.mrgap_ga_params);
        result.mrgap_time_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - mrgap_start).count();
        current_x = mrgap_result.x;
        result.x = mrgap_result.x;
        result.mrgap_x = mrgap_result.x;
        result.revenue = mrgap_result.objective_value;
        result.objective_value = mrgap_result.objective_value;
        result.recourse_cost = 0.0;
        if (effective_params.verbose) {
            std::cout << "  [heuristic_runner] MRGAP GA warm-start objective = "
                << mrgap_result.objective_value << " | time = " << result.mrgap_time_sec << "s\n";
        }
    }
    catch (const std::exception& e) {
        std::cerr << "MRGAP Infeasible: " << e.what() << "\n";
        std::cout << "The overall problem is infeasible because the MRGAP problem is infeasible.\n\n";
        if (out_result) *out_result = result;
        return 1;
    }

    // ---- GA-based replacement for RelaxedSubproblem and the SAA MIP ----
    const std::uint64_t scenario_base_seed = rng();
    double rho_all = 1.0;
    for (int r = 0; r < inst.nR; ++r) rho_all *= inst.p[r];
    const std::vector<int> all_ones(inst.nR, 1);

    std::unordered_map<std::vector<int>, double, OwnerOfHash> proxy_cache;
    RecourseProxy relaxed_lb = [&](const std::vector<int>& owner) {
        auto [it, inserted] = proxy_cache.try_emplace(owner, 0.0);
        if (inserted) {
            const double c = ga_scenario::solve_scenario(inst, owner, all_ones,
                ga_scenario::mix_seed(scenario_base_seed, OwnerOfHash{}(owner)),
                effective_params.scenario_ga_params);
            it->second = (c == -std::numeric_limits<double>::infinity())
                ? c : rho_all * c;
        }
        return it->second;
        };

    SAAProxy saa_proxy(inst, effective_params.saa_scenarios, rng, effective_params.scenario_ga_params);

    RecourseProxy proxy = [&](const std::vector<int>& owner) {
        const double inf = std::numeric_limits<double>::infinity();
        const double lb = relaxed_lb(owner);
        if (lb == -inf) return lb;                 // GA found no feasible all-ones reallocation
        const double q = saa_proxy(owner);
        if (q == -inf) return q;                   // some sampled scenario infeasible
        return std::max(q, lb);
        };

    RecourseCache recourse_cache;
    recourse_cache[owner_of_from_x(inst, current_x)] = 0.0;

    // TRUE (GA-estimated, non-anticipative) recourse of a candidate, cached.
    // x must outlive the call (ScenarioTree keeps a reference to it).
    auto evaluate_true = [&](const std::vector<std::vector<double>>& x, const std::vector<int>& owner_of,
        const GAHeuristicParams& gp, bool& timed_out) -> double {
            timed_out = false;
            auto it = recourse_cache.find(owner_of);
            if (it != recourse_cache.end()) return it->second;

            ScenarioTree tree(inst, x);
            tree.build_levels();
            ga_recourse::RecourseEstimator estimator(inst, tree);
            if (time_limit_seconds > 0.0) {
                estimator.set_deadline(run_start_time +
                    std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::duration<double>(time_limit_seconds)));
            }
            const double q = estimator.solve(rng, gp, effective_params.verbose);
            timed_out = estimator.timed_out();
            if (!timed_out) recourse_cache[owner_of] = q;   // never cache a timeout as infeasible
            return q;
        };

    GAHeuristicParams strong_ga = effective_params.ga_params;
    strong_ga.ga_population_size *= 2;
    strong_ga.ga_generations *= 2;
    strong_ga.ga_max_total_backtracks *= 2;

    bool have_best = true;

    result.recourse_cost = 0;

    std::vector<int> previous_owner_of;
    bool have_previous_owner_of = false;

    int round = 0;
    while (round < effective_params.max_outer_rounds && !time_limit_exceeded()) {
        ++round;
        const std::vector<int> input_owner_of = owner_of_from_x(inst, current_x);
        if (effective_params.verbose) std::cout << "\n========== Heuristic round " << round << " ==========\n";

        SAHeuristicParams sa_params = effective_params.sa_params;
        sa_params.verbose = effective_params.verbose;
        if (time_limit_seconds > 0.0) {
            sa_params.deadline = run_start_time +
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(time_limit_seconds));
        }

        SAHeuristicResult sa_result = solve_sa_heuristic(inst, proxy, current_x, rng, sa_params,
            &recourse_cache, &relaxed_lb);
        const std::vector<int> owner_of = owner_of_from_x(inst, sa_result.x);

        if (effective_params.verbose) {
            std::cout << "  [round " << round << "] SA best objective = " << sa_result.objective_value
                << (sa_result.recourse_estimate_is_true ? " (TRUE, from cache)" : " (proxy)")
                << " | cache hits: " << sa_result.cache_hits << "\n";
        }

        std::vector<std::vector<int>> to_evaluate = { owner_of };   // SA's best first
        for (const auto& e : sa_result.elite_owner_of)
            if (e != owner_of) to_evaluate.push_back(e);

        bool recourse_timed_out = false;
        bool improved = false;
        for (const auto& cand_owner : to_evaluate) {
            if (time_limit_exceeded()) { recourse_timed_out = true; break; }
            const std::vector<std::vector<double>> cand_x = dense_x_from_owner(inst, cand_owner);
            bool to = false;
            const double qtrue = evaluate_true(cand_x, cand_owner, strong_ga, to);
            if (to) { recourse_timed_out = true; break; }
            if (qtrue == -std::numeric_limits<double>::infinity()) continue;

            double rev = 0.0;
            for (int r = 0; r < inst.nR; ++r) rev += inst.a[cand_owner[r]][r];
            const double obj = rev - qtrue;
            if (effective_params.verbose)
                std::cout << "  [round " << round << "] candidate TRUE objective = " << obj
                << " (revenue = " << rev << ", true recourse = " << qtrue << ")\n";

            if (obj > result.objective_value) {
                have_best = true;
                result.objective_value = obj;
                result.x = cand_x;
                result.revenue = rev;
                result.recourse_cost = qtrue;
                current_x = cand_x;   // next round restarts from the best TRUE incumbent
                improved = true;
            }
        }

        if (recourse_timed_out) {
            if (effective_params.verbose)
                std::cout << "  [round " << round << "] time limit reached during TRUE evaluation -- stopping.\n";
            result.outer_rounds_run = round;
            break;
        }

        result.outer_rounds_run = round;

        if (effective_params.stop_on_repeated_x && !improved) {
            if (effective_params.verbose)
                std::cout << "  [round " << round << "] no candidate improved the incumbent; stopping.\n";
            break;
        }
    }

    result.feasible = have_best;
    result.cache_size = static_cast<int>(recourse_cache.size());
    result.time_sec = elapsed_seconds();

    if (effective_params.verbose) {
        std::cout << "\n[heuristic_runner] Finished after " << result.outer_rounds_run << " round(s), "
            << result.time_sec << "s elapsed. Cached exact evaluations: " << result.cache_size << "\n";
    }

    std::cout << "[heuristic_runner]  Best objective: " << result.objective_value << std::endl;
    std::cout << "\t[sa_heuristic]  Best revenue: " << result.revenue << std::endl;
    std::cout << "\t[ga_heuristic]  Best recourse cost: " << result.recourse_cost << std::endl;

    write_heuristic_results_json(inst, instance_name, result);
    if (out_result) *out_result = result;
    return 0;
}
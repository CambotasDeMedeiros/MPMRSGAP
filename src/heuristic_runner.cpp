// heuristic_runner.cpp
// -----------------------------------------------------------------------
// See heuristic_runner.h for the round-by-round protocol.
// -----------------------------------------------------------------------
#include "../include/heuristic_runner.h"

#include "../include/read_instance.h"
#include "../include/sa_heuristic.h"
#include "../include/ga_mrgap.h"
#include "../include/scenario_tree.h"
#include "../include/ga_heuristic.h"
#include "../include/heuristic_results_export.h"
#include <filesystem>

#include <unordered_map>
#include <chrono>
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

    RelaxedSubproblem relaxed(inst);

    std::unordered_map<std::vector<int>, double, OwnerOfHash> proxy_cache;
    RecourseProxy proxy = [&](const std::vector<int>& owner) {
        auto [it, inserted] = proxy_cache.try_emplace(owner, 0.0);
        if (inserted) it->second = relaxed.solve(dense_x_from_owner(inst, owner));
        return it->second;
        };
 

    RecourseCache recourse_cache;
    recourse_cache[owner_of_from_x(inst, current_x)] = 0.0;

    // TRUE (GA-estimated, non-anticipative) recourse of a candidate, cached.
    // x must outlive the call (ScenarioTree keeps a reference to it).
    auto evaluate_true = [&](const std::vector<std::vector<double>>& x, const std::vector<int>& owner_of,
        bool& timed_out) -> double {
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
            const double q = estimator.solve(rng, effective_params.ga_params, effective_params.verbose);
            timed_out = estimator.timed_out();
            if (!timed_out) recourse_cache[owner_of] = q;   // never cache a timeout as infeasible
            return q;
        };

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

        SAHeuristicResult sa_result = solve_sa_heuristic(inst, proxy, current_x, rng, sa_params, &recourse_cache);
        const std::vector<int> owner_of = owner_of_from_x(inst, sa_result.x);

        if (effective_params.verbose) {
            std::cout << "  [round " << round << "] SA best objective = " << sa_result.objective_value
                << (sa_result.recourse_estimate_is_true ? " (TRUE, from cache)" : " (proxy)")
                << " | cache hits: " << sa_result.cache_hits << "\n";
        }

        bool recourse_timed_out = false;
        const double true_recourse = evaluate_true(sa_result.x, owner_of, recourse_timed_out);

        if (recourse_timed_out) {
            if (effective_params.verbose)
                std::cout << "  [round " << round << "] time limit reached during TRUE evaluation -- stopping.\n";
            result.outer_rounds_run = round;
            break;
        }

        if (true_recourse == -std::numeric_limits<double>::infinity()) {
            if (effective_params.verbose)
                std::cout << "  [round " << round << "] x infeasible under the TRUE recourse model -- discarded.\n";
        }
        else {
            const double true_objective = sa_result.revenue - true_recourse;
            if (effective_params.verbose)
                std::cout << "  [round " << round << "] TRUE objective = " << true_objective
                << " (revenue = " << sa_result.revenue << ", true recourse = " << true_recourse << ")\n";

            if (true_objective > result.objective_value) {
                have_best = true;
                result.objective_value = true_objective;
                result.x = sa_result.x;
                result.revenue = sa_result.revenue;
                result.recourse_cost = true_recourse;
                result.objective_value = true_objective;
                current_x = sa_result.x;   // next round restarts from the best TRUE incumbent
            }
        }

        result.outer_rounds_run = round;

        if (effective_params.stop_on_repeated_x && owner_of == input_owner_of) {
            if (effective_params.verbose)
                std::cout << "  [round " << round << "] SA re-converged to the same x as last round; stopping.\n";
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
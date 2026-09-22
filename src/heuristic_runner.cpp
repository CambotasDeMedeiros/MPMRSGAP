// heuristic_runner.cpp
// -----------------------------------------------------------------------
// See heuristic_runner.h for the full round-by-round protocol.
// -----------------------------------------------------------------------
#include "../include/heuristic_runner.h"

#include "../include/read_instance.h"
#include "../include/sa_heuristic.h"
#include "../include/ga_mrgap.h"
#include "../include/scenario_tree.h"
#include "../include/ga_heuristic.h"
#include "../include/heuristic_results_export.h"
#include <filesystem>

#include <chrono>
#include <iostream>
#include <limits>

int run_heuristic(const std::string& instance_name, const HeuristicRunnerParams& params,
    double time_limit_seconds, HeuristicRunnerResult* out_result) {

    std::filesystem::create_directories("output");

    // --- Local, possibly-adjusted copy of params: if global_seed is
    // set, it overrides BOTH sa_params.random_seed and
    // ga_params.ga_random_seed here, once, up front -- so every later
    // read of either seed in this function (including the per-round
    // advancement below) already sees a single, consistent base seed.
    // See HeuristicRunnerParams::global_seed's own doc comment. ---
    HeuristicRunnerParams effective_params = params;
    std::mt19937_64 rng(effective_params.global_seed.value_or(std::random_device{}()));

    Instance inst = read_instance(instance_name);

    // --- Wall-clock budget for the whole run (covers the initial MRGAP
    // solve, every SA round, and every GA recourse evaluation). See
    // solver_runner.cpp for the identical pattern. ---
    const auto run_start_time = std::chrono::steady_clock::now();
    auto elapsed_seconds = [&run_start_time]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start_time).count();
        };
    auto time_limit_exceeded = [&]() {
        return time_limit_seconds > 0.0 && elapsed_seconds() >= time_limit_seconds;
        };

    HeuristicRunnerResult result;
	MRGAPHeuristicResult mrgap_result;

    // --- Initial incumbent: GA-based MRGAP solve (mrgap_ga.h) in place
   // of the exact CPLEX-based solve_mrgap() -- see mrgap_ga.h's own
   // feasibility caveat. Timed and snapshotted into
   // result.mrgap_x/mrgap_time_sec HERE, right after it's computed --
   // current_x itself gets overwritten round to round by each round's
   // SA result below. ---
	std::vector<std::vector<double>> current_x;
    try {
        const auto mrgap_start = std::chrono::steady_clock::now();
        mrgap_result = solve_mrgap_ga(inst, rng, effective_params.mrgap_ga_params);
        const auto mrgap_end = std::chrono::steady_clock::now();
        result.mrgap_time_sec = std::chrono::duration<double>(mrgap_end - mrgap_start).count();
		current_x = mrgap_result.x;
        result.mrgap_x = mrgap_result.x;
        result.revenue = mrgap_result.objective_value;
        result.recourse_cost = 0.0;
        result.objective_value = mrgap_result.objective_value;
        if (effective_params.verbose) {
			std::cout << "  [heuristic_runner] MRGAP GA warm-start objective = " << mrgap_result.objective_value << " | time = " << result.mrgap_time_sec << "s\n";
        };
    }
    catch (const std::exception& e) {
        std::cerr << "MRGAP Infeasible: " << e.what() << "\n";
        std::cout << "The overall problem is infeasible because the MRGAP problem is infeasible.\n\n";
        if (out_result) *out_result = result;
        return 1;
    }

    RelaxedSubproblem relaxed(inst);

    // Shared across every round: x (owner_of[]) -> TRUE expected
    // recourse cost Q(x), as evaluated by ga_recourse::RecourseEstimator.
    // Consulted (read-only) by solve_sa_heuristic() every round; only
    // THIS function ever writes to it, once per round, right after a GA
    // evaluation -- see heuristic_runner.h's class comment.
    RecourseCache recourse_cache;

    bool have_best = true;
    double best_objective = mrgap_result.objective_value;

    std::vector<int> previous_owner_of;   // owner_of[] fed INTO the round just run, for stop_on_repeated_x
    bool have_previous_owner_of = false;

    int round = 0;
    while (round < effective_params.max_outer_rounds && !time_limit_exceeded()) {
        ++round;

        if (effective_params.verbose) {
            std::cout << "\n========== Heuristic round " << round << " ==========\n";
        }

        // --- Step 1: SA over the master assignment, consulting the
        // cache accumulated so far. Seeded from a round-varying random
        // seed (based off effective_params.sa_params.random_seed, which
        // is already the global_seed override if one was given) so
        // consecutive rounds don't just replay the same search
        // trajectory. ---
        SAHeuristicParams sa_params = effective_params.sa_params;
        sa_params.verbose = effective_params.verbose;

        SAHeuristicResult sa_result = solve_sa_heuristic(inst, relaxed, current_x, rng, sa_params, &recourse_cache);

        const std::vector<int> owner_of = owner_of_from_x(inst, sa_result.x);

        if (effective_params.verbose) {
            std::cout << "  [round " << round << "] SA best objective = " << sa_result.objective_value
                << (sa_result.recourse_estimate_is_true ? " (already TRUE, from cache)" : " (relaxed estimate)")
                << " | cache hits during search: " << sa_result.cache_hits << "\n";
        }

        // --- Step 2: evaluate the TRUE expected recourse cost of this
        // round's x, unless it's already in the cache (e.g. SA converged
        // right back to an x from an earlier round -- no need to pay for
        // another GA sweep). ---
        double true_recourse;
        bool recourse_timed_out = false;
        auto cache_it = recourse_cache.find(owner_of);
        const bool already_cached = (cache_it != recourse_cache.end());
        if (already_cached) {
            true_recourse = cache_it->second;
        }
        else {
            ScenarioTree tree(inst, sa_result.x);
            tree.build_levels();

            ga_recourse::RecourseEstimator estimator(inst, tree);
            estimator.set_aggregate_trivial_paths(effective_params.ga_params.ga_aggregate_trivial_paths);

            // Same run-wide budget solve_sa_heuristic() and the outer loop
            // already share -- a single slow GA sweep here can no longer run
            // the whole heuristic past time_limit_seconds.
            if (time_limit_seconds > 0.0) {
                estimator.set_deadline(run_start_time +
                    std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::duration<double>(time_limit_seconds)));
            }

            true_recourse = estimator.solve(rng, effective_params.ga_params.ga_population_size,
                effective_params.ga_params.ga_generations,
                effective_params.verbose);

            recourse_timed_out = estimator.timed_out();

            // Cache it for every future round -- UNLESS the deadline is why
            // solve() returned -infinity: that's not a proven infeasibility,
            // just an unresolved evaluation, and caching -infinity here would
            // wrongly rule x out forever.
            if (!recourse_timed_out) {
                recourse_cache[owner_of] = true_recourse;
            }
        }

        if (recourse_timed_out) {
            if (effective_params.verbose) {
                std::cout << "  [round " << round << "] time limit reached while evaluating the TRUE "
                    "recourse cost for this round's x -- stopping without using or caching this result.\n";
            }
            result.outer_rounds_run = round;
            break;
        }


        if (true_recourse == -std::numeric_limits<double>::infinity()) {
            if (effective_params.verbose) {
                std::cout << "  [round " << round << "] x is structurally infeasible under the TRUE "
                    "(non-anticipative) recourse model -- discarding this round's incumbent.\n";
				std::cout << "    (revenue = " << sa_result.revenue << ", TRUE recourse = " << true_recourse << ")\n";
            }
        }
        else {
            const double true_objective = sa_result.revenue - true_recourse;
            if (effective_params.verbose) {
                std::cout << "  [round " << round << "] TRUE objective = " << true_objective
                    << " (revenue = " << sa_result.revenue << ", true recourse = " << true_recourse << ")\n";
            }

            if (true_objective > best_objective) {
                have_best = true;
                best_objective = true_objective;
                result.x = sa_result.x;
                result.revenue = sa_result.revenue;
                result.recourse_cost = true_recourse;
                result.objective_value = true_objective;
                current_x = sa_result.x;
            }
        }

        result.outer_rounds_run = round;

        // --- Stopping criterion: SA converged back to the exact x it
        // started this round from -- nothing left for another round to
        // discover given the current cache. ---
        if (effective_params.stop_on_repeated_x && have_previous_owner_of && owner_of == previous_owner_of) {
            if (effective_params.verbose) {
                std::cout << "  [round " << round << "] SA re-converged to the same x as last round; stopping.\n";
            }
            break;
        }
        previous_owner_of = owner_of;
        have_previous_owner_of = true;

        // Seed the next round from this round's x.
        //current_x = 
    }

    result.feasible = have_best;
    result.cache_size = static_cast<int>(recourse_cache.size());
    result.time_sec = elapsed_seconds();

    if (effective_params.verbose) {
        std::cout << "\n[heuristic_runner] Finished after " << result.outer_rounds_run << " round(s), "
            << result.time_sec << "s elapsed.\n";
        if (result.feasible) {
            std::cout << "  Best TRUE objective = " << result.objective_value
                << " (revenue = " << result.revenue << ", true recourse = " << result.recourse_cost << ")\n";
        }
        else {
            std::cout << "  No round ever produced a feasible x under the TRUE recourse model.\n";
        }
        std::cout << "  Distinct x's with an exact recourse cost cached: " << result.cache_size << "\n";
    }

	std::cout << "[heuristic_runner]  Best objective: " << result.objective_value << std::endl;
	std::cout << "\t[sa_heuristic]  Best revenue: " << result.revenue << std::endl;
	std::cout << "\t[ga_heuristic]  Best recourse cost: " << result.recourse_cost << std::endl;

    write_heuristic_results_json(inst, instance_name, result);
    if (out_result) *out_result = result;
    return 0;
}

// saa_runner.cpp
// -----------------------------------------------------------------------
// See saa_runner.h to see why this exists.
// -----------------------------------------------------------------------
#include "../include/saa_runner.h"
#include "../include/saa_recourse.h"
#include "../include/read_instance.h"
#include "../include/master_problem.h"
#include "../include/relaxed_subproblem.h"

#include <filesystem>

#include <chrono>
#include <random>
#include <iostream>
#include <limits>
#include <utility>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

    // Standard "no-good" cut: sum_{S1} (1 - x_ir) >= 1, i.e. force at
    // least one currently-assigned (agent, job) pair to change.
    //
    // SIMPLIFICATION (thanks to the assignment constraint sum_i x_ir=1,
    // enforced unconditionally by MasterProblem): the textbook form also
    // carries a sum_{S0} x_ir term (S0 = {(i,r): x_ir=0}), but at any
    // feasible x that term equals nR - sum_{S1} x_ir already, so
    // including it changes nothing about which x satisfy the cut -- it
    // only adds nN*nR - nR redundant nonzeros. Dropped here:
    //   sum_{S1} (-x_ir)  >=  1 - n1   <=>   sum_{S1} x_ir <= n1 - 1
    std::pair<std::vector<CutMasterTerm>, int> build_no_good_terms(
        const Instance& inst, const std::vector<std::vector<double>>& x) {
        std::vector<CutMasterTerm> terms;
        terms.reserve(static_cast<std::size_t>(inst.nR));
        int num_ones = 0;
        for (int i = 0; i < inst.nN; ++i) {
            for (int r = 0; r < inst.nR; ++r) {
                if (x[i][r] > 0.5) {
                    terms.push_back({ i, r, -1.0 });
                    ++num_ones;
                }
            }
        }
        return { std::move(terms), num_ones };
    }

    // Cheap, sound pre-check for the case master.last_period_agents()
    // has more than one member -- i.e. the master no longer enforces
    // ANY hard per-agent capacity constraint on them (see
    // MasterProblem::build()'s own doc comment for why), so an x* that
    // is hopeless for this group needs to be caught here instead,
    // before paying for relaxed.solve() or a full tree sweep.
    //
    // SOUNDNESS: "every last-period agent individually over capacity,
    // each possibly in a DIFFERENT resource" would NOT be a sound proof
    // of infeasibility -- e.g. agent A over in resource 1 and agent B
    // over in resource 2 could still both be fixed by trading (A ships
    // out a resource-1-heavy job, B ships out a resource-2-heavy job).
    // The rigorous, still-cheap version fixes ONE resource h at a time:
    // if EVERY last-period agent's own baseline demand (x_ir, gamma=1,
    // no exchange) for that SAME h already exceeds its own capacity for
    // h, then summing those individual inequalities directly proves the
    // group's TOTAL demand for h exceeds their TOTAL capacity for h --
    // and no internal reallocation among them can ever fix that
    // (trading only moves jobs around within the group, it never
    // creates capacity, and there is nowhere later to send the excess).
    bool last_period_group_structurally_infeasible(const Instance& inst,
        const std::vector<int>& last_period_agents,
        const std::vector<std::vector<double>>& x) {
        for (int h = 0; h < inst.nH; ++h) {
            bool every_agent_over_in_h = true;
            for (int i : last_period_agents) {
                double demand = 0.0;
                for (int r = 0; r < inst.nR; ++r) {
                    if (x[i][r] > 0.5) {
                        demand += inst.q[i][h][r];
                    }
                }
                if (demand <= inst.Q[i][h] + EPS) {
                    every_agent_over_in_h = false;
                    break;
                }
            }
            if (every_agent_over_in_h) {
                return true;
            }
        }
        return false;
    }

    std::vector<int> random_binary_vector(const std::vector<double>& p)
    {
        std::random_device rd;
        std::mt19937 gen(rd());

        std::vector<int> x;
        x.reserve(p.size());

        for (double prob : p) {
            std::bernoulli_distribution dist(prob);
            x.push_back(dist(gen));
        }

        return x;
    }
}

int run_SAA(const std::string& instance_name, const double time_limit_seconds,
    const int number_scenarios, const bool export_model_flag, SAAResults* out_result) {

    std::filesystem::create_directories("output");
    Instance inst = read_instance(instance_name);

    const auto start_time = std::chrono::steady_clock::now();
    auto elapsed_seconds = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
        };
    auto time_limit_exceeded = [&]() {
        return time_limit_seconds > 0.0 && elapsed_seconds() >= time_limit_seconds;
        };

    SAAResults result;
    int iteration = 0;
    std::vector<std::vector<double>> best_x;
    double best_recourse_cost = 0.0;
    std::vector<ScenarioSolution> best_scenarios;
    bool time_limit_hit = false;

    // ONE sample, reused for every x* (common random numbers). The seed is stored for reproducibility.
    std::random_device rd;
    const std::uint64_t seed = (static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd());
    std::mt19937_64 rng(seed);
    const SAASample sample = draw_saa_sample(inst, number_scenarios, rng);
    result.seed = seed;
    result.requested_scenarios = number_scenarios;
    result.distinct_scenarios = static_cast<int>(sample.gamma.size());

    MasterProblem master(inst);
    master.build();
    RelaxedSubproblem relaxed(inst);

    while (true) {
        if (time_limit_exceeded()) { time_limit_hit = true; break; }

        iteration++;
        bool ok = master.solve();
        if (!ok) { std::cerr << "Master problem infeasible at round " << iteration << "\n"; break; }

        const MasterSolution* sol = &master.get_solution();
        master.UB = std::min(master.UB, sol->objective_value);
        master.converged = (master.UB - master.LB <= gap_tolerance);
        std::cout << "\n[saa] Iteration " << iteration << " | LB = " << master.LB << ", UB = " << master.UB
            << (master.converged ? "  (converged)" : "") << "\n";
        if (master.converged) break;
        master.update_objective_bounds(master.LB, master.UB);

        if (master.last_period_agents().size() > 1 &&
            last_period_group_structurally_infeasible(inst, master.last_period_agents(), sol->x)) {
            auto [terms, n1] = build_no_good_terms(inst, sol->x);
            master.add_feasibility_cut(terms, 1.0 - n1, CutSense::GreaterEq);
            continue;
        }

        // ---- Relaxed-subproblem pruning (as in NLBBD) ----
        while (true) {
            if (time_limit_exceeded()) { time_limit_hit = true; break; }
            const double Q_hat = relaxed.solve(sol->x);
            const bool relaxed_infeasible = (Q_hat == -std::numeric_limits<double>::infinity());
            const double fx = first_stage_revenue(inst, sol->x);   // f(x), NOT the master objective (which has -sum theta)
            const double x_ub = relaxed_infeasible ? -std::numeric_limits<double>::infinity() : (fx - Q_hat);
            const bool dominated = !relaxed_infeasible && (x_ub < master.LB - gap_tolerance);
            if (!relaxed_infeasible && !dominated) break;

            auto [terms, n1] = build_no_good_terms(inst, sol->x);
            master.add_feasibility_cut(terms, 1.0 - n1, CutSense::GreaterEq);
            iteration++;
            ok = master.solve();
            if (!ok) { sol = nullptr; break; }
            sol = &master.get_solution();
            master.UB = std::min(master.UB, sol->objective_value);
            master.converged = (master.UB - master.LB <= gap_tolerance);
            if (master.converged) break;
            master.update_objective_bounds(master.LB, master.UB);
        }
        if (sol == nullptr || time_limit_hit) break;
        if (master.converged) break;
        if (time_limit_exceeded()) { time_limit_hit = true; break; }

        // ---- SAA evaluation of x*: joint MIP WITH non-anticipativity ----
        SAARecourse saa(inst, sol->x, sample);
        saa.build();
        if (time_limit_seconds > 0.0) {
            const double remaining = time_limit_seconds - elapsed_seconds();
            if (remaining <= 0.0) { time_limit_hit = true; break; }
            saa.set_time_limit(remaining);
        }
        const bool saa_ok = saa.solve();
        const SAARecourseSolution& ss = saa.get_solution();
        if (export_model_flag) saa.export_model("output/saa_round_" + std::to_string(iteration) + ".lp");

        if (!saa_ok) {
            if (ss.time_limit_reached) { time_limit_hit = true; break; }
            // Infeasible even on the sample (with NA) => x* infeasible in the true problem.
            auto [terms, n1] = build_no_good_terms(inst, sol->x);
            master.add_feasibility_cut(terms, 1.0 - n1, CutSense::GreaterEq);
            continue;
        }

        const double recourse_approx = ss.recourse_cost;   // already the weighted mean
        const double candidate_lb = first_stage_revenue(inst, sol->x) - recourse_approx;
        if (candidate_lb > master.LB) {
            master.LB = candidate_lb;
            best_x = sol->x;
            best_recourse_cost = recourse_approx;
            best_scenarios = ss.scenarios;
        }
        master.update_objective_bounds(master.LB, master.UB);
        master.add_optimality_cut(0, recourse_approx, sol->x);
    }

    // ---- Fill the results ----
    result.time = elapsed_seconds();
    result.iterations = iteration;
    result.time_limit_hit = time_limit_hit;
    result.feasible = !best_x.empty();
    result.lb = master.LB;   // sample-based: an estimate, not a proven bound
    result.ub = master.UB;
    result.gap = (std::isfinite(master.LB) && std::isfinite(master.UB) && std::abs(master.LB) > EPS)
        ? (master.UB - master.LB) / std::abs(master.LB) : 0.0;

    if (result.feasible) {
        result.objective = first_stage_revenue(inst, best_x) - best_recourse_cost;
        result.x = best_x;
        result.scenarios = best_scenarios;
    }

    if (time_limit_hit) {
        std::cout << "\n*** [saa] Stopped early: time limit reached after " << result.time << "s. ***\n";
    }
    std::cout << "\n[saa] Finished '" << instance_name << "'. Feasible = " << (result.feasible ? "yes" : "no")
        << ", objective estimate = " << result.objective
        << ", iterations = " << result.iterations
        << ", time = " << result.time << "s\n";

    write_saa_results_json(inst, instance_name, result);
    if (out_result) *out_result = result;
    return result.feasible ? 0 : 1;
}
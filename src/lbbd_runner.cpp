// lbbd_runner.cpp
// -----------------------------------------------------------------------
// See lbbd_runner.h for the entry point description. Body moved
// verbatim out of the old main() -- see that function's own former
// comments (preserved below) for the algorithm's design rationale.
// -----------------------------------------------------------------------
#include "../include/lbbd_runner.h"

#include "../include/read_instance.h"
#include "../include/master_problem.h"
#include "../include/scenario_tree.h"
#include "../include/solution_printer.h"
#include "../include/relaxed_subproblem.h"
#include "../include/mrgap.h"
#include "../include/classic_lbbd_solver.h"
#include "../include/classic_lbbd_results_export.h"
#include "../include/decomposition_stats.h"
#include "../include/decomposition_stats_export.h"
#include "../include/lagrangian.h"
#include <filesystem>

#include <chrono>
#include <cmath>
#include <random>
#include <iostream>
#include <algorithm>
#include <cctype>
#include <string>
#include <limits>
#include <utility>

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
    //bool last_period_group_structurally_infeasible(const Instance& inst,
    //    const std::vector<int>& last_period_agents,
    //    const std::vector<std::vector<double>>& x) {
    //    for (int h = 0; h < inst.nH; ++h) {
    //        bool every_agent_over_in_h = true;
    //        for (int i : last_period_agents) {
    //            double demand = 0.0;
    //            for (int r = 0; r < inst.nR; ++r) {
    //                if (x[i][r] > 0.5) {
    //                    demand += inst.q[i][h][r];
    //                }
    //            }
    //            if (demand <= inst.Q[i][h] + EPS) {
    //                every_agent_over_in_h = false;
    //                break;
    //            }
    //        }
    //        if (every_agent_over_in_h) {
    //            return true;
    //        }
    //    }
    //    return false;
    //}

    // Expands the compact leaf records of every branch into dense per-scenario tensors.
    std::vector<ScenarioSolution> to_scenarios(const Instance& inst, const ClassicLBBDResult& res) {
        std::vector<ScenarioSolution> out;
        for (const ClassicLBBDBranchResult& br : res.branches) {
            for (const ClassicLeafRecord& rec : br.leaves) {
                ScenarioSolution s;
                s.w.assign(inst.nN, std::vector<std::vector<double>>(inst.nN, std::vector<double>(inst.nR, 0.0)));
                for (const auto& mv : rec.moves) s.w[mv[0]][mv[1]][mv[2]] = 1.0;
                s.probability = rec.probability;
                s.gamma.assign(rec.gamma.begin(), rec.gamma.end());
                out.push_back(std::move(s));
            }
        }
        return out;
    }
}


// -----------------------------------------------------------------------
// See classic_lbbd_runner.h. Deliberately mirrors run_nested_lbbd()
// (lbbd_runner.cpp) wherever the algorithm doesn't differ, so the two
// are an apples-to-apples benchmarking pair: same MRGAP warm start, same
// RelaxedSubproblem pruning loop, same last-period-group pre-check, same
// feasibility/optimality cut conventions, same time-limit checkpoints.
// The ONLY difference is how a surviving x*'s TRUE recourse cost Q(x*)
// gets computed: TreeSolver's nested, level-by-level Benders sweep is
// replaced by ClassicLBBDSolver's parallel, per-level-0-branch monolithic
// MIP solves (see classic_lbbd_solver.h / classic_lbbd_subproblem.h).
// -----------------------------------------------------------------------
int run_classic_lbbd(const std::string& instance_name, const double time_limit_seconds,
    const bool active_pruning_condition, const bool active_warm_start, const bool active_lagrangian_cuts,
    const bool export_models, RunResult* out_result) {

    std::filesystem::create_directories("output");
    Instance inst = read_instance(instance_name);

    const auto start_time = std::chrono::steady_clock::now();
    auto elapsed_seconds = [&start_time]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
        };
    auto time_limit_exceeded = [&]() {
        return time_limit_seconds > 0.0 && elapsed_seconds() >= time_limit_seconds;
        };

    RunResult result;
    result.solver_name = make_short_name("classic_lbbd", active_pruning_condition, active_warm_start, active_lagrangian_cuts);
    int iteration = 0;

    // --- Optional effort statistics (switch: collect_decomposition_stats, set in main.cpp).
    DecompositionStats stats;
    stats.is_classic = true;
    DecompositionStats* stats_ptr = collect_decomposition_stats ? &stats : nullptr;
    const std::string config_tag = make_short_name("", active_pruning_condition, active_warm_start, active_lagrangian_cuts).substr(1);

    std::vector<std::vector<double>> best_x;
    double best_recourse_cost = 0.0;
    std::vector<ScenarioSolution> best_scenarios;
    bool have_best = false;
    bool time_limit_hit = false;

    MasterProblem master(inst);
    master.build();

    RelaxedSubproblem relaxed(inst);
    struct PooledCut { std::vector<LagrangianEvent> events; bool in_master = false; };
    std::vector<PooledCut> pool;

    auto timed_master_solve = [&]() -> bool {
        decomp::ScopedTime t(stats_ptr ? &stats.master.wall_ns : nullptr, stats_ptr ? &stats.master.cpu_ns : nullptr, decomp::CpuScope::Process);
        if (stats_ptr) stats.master.solves.add();
        const bool ok = master.solve();
        if (ok && active_lagrangian_cuts) master.purge_lagrangian_cuts();
        if (ok && overassignment_cuts) master.purge_overassign_cuts();
        return ok;
        };
    auto timed_relaxed_solve = [&](const std::vector<std::vector<double>>& x) -> double {
        decomp::ScopedTime t(stats_ptr ? &stats.pruning.wall_ns : nullptr, stats_ptr ? &stats.pruning.cpu_ns : nullptr, decomp::CpuScope::Process);
        if (stats_ptr) stats.pruning.relaxed_solves.add();
        return relaxed.solve(x);
        };
    // Lagrangian cut for the master from the relaxed (all-ones) problem at x.
    // The cut goes into the master's pool; it enters the CPLEX model only if the
    // current master solution `cur` violates it (see MasterProblem::separate_lagrangian_cuts).
    // Valid for every x, so it is purely additive: a pruned x* still gets its no-good cut as before.
    double lagr_bound_at_x = 0.0;   // bound on Q(x*) from the cut just computed (for validation only)
    auto add_lagrangian_cut_to_master = [&](const std::vector<std::vector<double>>& x,
        const MasterSolution& cur) {
            if (!active_lagrangian_cuts) return;
            decomp::ScopedTime t(stats_ptr ? &stats.pruning.wall_ns : nullptr,
                stats_ptr ? &stats.pruning.cpu_ns : nullptr, decomp::CpuScope::Process);

            lagr_bound_at_x = 0.0;
            LagrangianMasterCut cut;
            if (!relaxed.compute_lagrangian_cut(x, cut)) return;

            // Validation value, computed from the RAW cut (before the pool normalizes it).
            lagr_bound_at_x = cut.intercept;
            for (int i = 0; i < inst.nN; ++i)
                for (int r = 0; r < inst.nR; ++r)
                    if (x[i][r] > 0.5) lagr_bound_at_x += cut.slope[i][r];

            // 1) Store in the pool (normalized, sparse). Nothing is added to the CPLEX model yet.
            master.add_lagrangian_cut(cut.slope, cut.intercept);

            // 2) Add to the model only the pool cuts violated by the current master solution.
            double sum_theta = 0.0;
            for (const auto& [k, v] : cur.theta) sum_theta += v;
            const int added = master.separate_lagrangian_cuts(x, sum_theta);
            if (stats_ptr && added > 0) stats.master.lagrangian_cuts.add(added);
        };

    // Over-assignment cuts for the master (see MasterProblem::add_overassignment_cuts). Returns true iff x* was
    // cut off by an infeasibility cut, in which case the master must be re-solved before x* is evaluated.
    //auto master_overassignment_cut_off = [&](const std::vector<std::vector<double>>& x) -> bool {
    //    if (!overassignment_cuts) return false;
    //    decomp::ScopedTime t(stats_ptr ? &stats.pruning.wall_ns : nullptr,
    //        stats_ptr ? &stats.pruning.cpu_ns : nullptr, decomp::CpuScope::Process);
    //    return master.add_overassignment_cuts(x);
    //    };
    int overassign_resolves = 0;   // penalty-driven master re-solves since the last tree evaluation
    double overassign_lb = 0.0;    // B(x*) for the x* of the latest call
    auto master_overassignment_cut_off = [&](const std::vector<std::vector<double>>& x) -> bool {
        overassign_lb = 0.0;
        if (!overassignment_cuts) return false;
        decomp::ScopedTime t(stats_ptr ? &stats.pruning.wall_ns : nullptr,
            stats_ptr ? &stats.pruning.cpu_ns : nullptr, decomp::CpuScope::Process);
        const MasterProblem::OverassignResult res = master.add_overassignment_cuts(x);
        overassign_lb = res.lower_bound;
        if (res.infeasibility_cut) return true;   // x* is excluded: always re-solve
        if (res.penalty_added && overassign_resolves < maximum_over_assignment_cuts) {
            ++overassign_resolves;
            return true;
        }
        return false;
        };

    if (active_warm_start) {
        // LB
        try {
            const auto mrgap_start = std::chrono::steady_clock::now();
            const std::vector<std::vector<double>> x_mrgap = solve_mrgap(inst);
            const auto mrgap_end = std::chrono::steady_clock::now();
            result.mrgap_time_sec = std::chrono::duration<double>(mrgap_end - mrgap_start).count();
            result.mrgap_feasible = true;
            master.add_mip_start(x_mrgap);

            double mrgap_obj = 0.0;
            for (int i = 0; i < inst.nN; ++i) {
                for (int r = 0; r < inst.nR; ++r) {
                    if (x_mrgap[i][r] > 0.5) {
                        double coefficient = inst.a[i][r];

                        if (bool_penalty_for_no_materialization) {
                            coefficient *= (1 - value_penalty_for_no_materialization
                                * (1 - inst.p[r]));
                        }
                        mrgap_obj += coefficient;
                    }
                }
            }

            result.mrgap_objective = mrgap_obj;
            result.mrgap_x = x_mrgap;

            have_best = true;
            result.mpmrsgap_x = x_mrgap;
            result.nlbbd_objective = mrgap_obj;

            master.LB = mrgap_obj;
            best_x = x_mrgap;

            master.update_objective_bounds(master.LB, master.UB);
        }
        catch (const std::exception& e) {
            std::cerr << "[classic_lbbd] MRGAP Infeasible: " << e.what() << "\n";
            std::cout << "[classic_lbbd] The overall problem is infeasible because the MRGAP problem is infeasible.\n\n";
            result.mrgap_feasible = false;
            result.nlbbd_feasible = false;
            write_classic_lbbd_results_json(inst, instance_name, result);
            if (out_result) *out_result = result;
            return 1;
        }
    }

    while (true) {

        if (time_limit_exceeded()) {
            std::cout << "\n[classic_lbbd] Time limit of " << time_limit_seconds << "s reached ("
                << elapsed_seconds() << "s elapsed) before round " << (iteration + 1)
                << " could start; stopping.\n";
            time_limit_hit = true;
            break;
        }

        iteration++;
        bool ok = timed_master_solve();
        if (!ok) {
            std::cerr << "[classic_lbbd] Master problem infeasible at round " << iteration << "\n";
            break;
        }

        const MasterSolution* sol = &master.get_solution();

        master.UB = std::min(master.UB, sol->objective_value);
        master.converged = (master.UB - master.LB <= gap_tolerance) || sol->x == best_x;

        std::cout
            << "\n[classic_lbbd] Iteration " << iteration
            << " | LB = " << master.LB
            << ", UB = " << master.UB
            << " | Gap = "
            << (master.LB > -std::numeric_limits<double>::infinity()
                ? (master.UB - master.LB) / std::abs(master.LB) * 100.0
                : std::numeric_limits<double>::infinity())
            << "% "
            << (master.converged ? "  (converged)" : "")
            << " | Elapsed = " << elapsed_seconds() << "s"
            << "\n\n";

        if (master.converged) {
            have_best = true;
            break;
        }

        master.update_objective_bounds(master.LB, master.UB);

        //if (master.last_period_agents().size() > 1 &&
        //    last_period_group_structurally_infeasible(inst, master.last_period_agents(), sol->x)) {
        //    if (stats_ptr) stats.pruning.pruned_group_check.add();
        //    auto [terms, num_ones] = build_no_good_terms(inst, sol->x);
        //    master.add_feasibility_cut(terms, 1.0 - static_cast<double>(num_ones), CutSense::GreaterEq);
        //    continue;
        //}

        // --- Same cheap RelaxedSubproblem pruning loop as run_nested_lbbd,
        // shared verbatim (both pipelines lean on the same, already
        // validated bound) -- see solver_runner.cpp for the full
        // reasoning. ---
        // Over-assignment cuts on the master. With pruning on, this is done inside the pruning loop instead.
        if (!active_pruning_condition && master_overassignment_cut_off(sol->x)) continue;

        int prune_iter = 0;
        while (active_pruning_condition && !relaxed_in_master) {
            if (time_limit_exceeded()) {
                time_limit_hit = true;
                break;
            }

            if (master_overassignment_cut_off(sol->x)) {
                // x* cut off by an over-assignment infeasibility cut: re-solve the master, no relaxed solve needed.
                ++prune_iter;
                iteration++;
                ok = timed_master_solve();
                if (!ok) {
                    sol = nullptr;
                    break;
                }
                sol = &master.get_solution();
                master.UB = std::min(master.UB, sol->objective_value);
                master.converged = (master.UB - master.LB <= gap_tolerance) || sol->x == best_x;
                std::cout
                    << "\n[nlbbd] Iteration " << iteration
                    << "| LB = " << master.LB
                    << ", UB = " << master.UB
                    << " | Gap = "
                    << (master.LB > -std::numeric_limits<double>::infinity()
                        ? (master.UB - master.LB) / std::abs(master.LB) * 100.0
                        : std::numeric_limits<double>::infinity())
                    << "% "
                    << (master.converged ? "  (converged)" : "")
                    << " | Elapsed = " << elapsed_seconds() << "s"
                    << "\n\n";
                if (master.converged) {
                    have_best = true;
                    break;
                }
                master.update_objective_bounds(master.LB, master.UB);
                continue;
            }
            const double fx = first_stage_revenue(inst, sol->x);
            // B(x*) is a valid lower bound on Q(x*): if it already dominates x*, skip the relaxed MIP.
            const bool dominated_by_overassign =
                overassignment_cuts && (fx - overassign_lb < master.LB - gap_tolerance);
            const double Q_hat = dominated_by_overassign ? 0.0 : timed_relaxed_solve(sol->x);
            const bool relaxed_infeasible =
                !dominated_by_overassign && (Q_hat == -std::numeric_limits<double>::infinity());
            const double x_upper_bound = relaxed_infeasible
                ? -std::numeric_limits<double>::infinity()
                : (dominated_by_overassign ? fx - overassign_lb : fx - Q_hat);
            const bool dominated = !relaxed_infeasible && (x_upper_bound < master.LB - gap_tolerance);
            if (!relaxed_infeasible && !dominated_by_overassign) add_lagrangian_cut_to_master(sol->x, *sol);
            if (export_models) {
                relaxed.export_model("output/relaxed_subproblem_round_" + std::to_string(iteration)
                    + "_prune" + std::to_string(prune_iter) + ".lp");
            }

            if (!relaxed_infeasible && !dominated) {
                break;   // worth a full classic-LBBD evaluation
            }

            auto [terms, num_ones] = build_no_good_terms(inst, sol->x);
            master.add_feasibility_cut(terms, 1.0 - static_cast<double>(num_ones), CutSense::GreaterEq);
            ++prune_iter;
            if (stats_ptr) {
                if (relaxed_infeasible) stats.pruning.pruned_relaxed_infeasible.add();
                else stats.pruning.pruned_relaxed_dominated.add();
            }

            iteration++;
            ok = timed_master_solve();
            if (!ok) {
                sol = nullptr;
                break;
            }

            sol = &master.get_solution();
            master.UB = std::min(master.UB, sol->objective_value);
            master.converged = (master.UB - master.LB <= gap_tolerance) || sol->x == best_x;
            std::cout
                << "\n[classic_lbbd] Iteration " << iteration
                << " | LB = " << master.LB
                << ", UB = " << master.UB
                << " | Gap = "
                << (master.LB > -std::numeric_limits<double>::infinity()
                    ? (master.UB - master.LB) / std::abs(master.LB) * 100.0
                    : std::numeric_limits<double>::infinity())
                << "% "
                << (master.converged ? "  (converged)" : "")
                << " | Elapsed = " << elapsed_seconds() << "s"
                << "\n\n";

            if (master.converged) {
                have_best = true;
                break;
            }

            master.update_objective_bounds(master.LB, master.UB);
        }

        if (time_limit_hit) break;
        if (sol == nullptr) break;

        if (export_models) {
            master.export_model("output/classic_lbbd_master_round_" + std::to_string(iteration) + ".lp");
        }
        if (master.converged) {
            have_best = true;
            break;
        }

        if (time_limit_exceeded()) {
            time_limit_hit = true;
            break;
        }

        overassign_resolves = 0;

        // With pruning on, the Lagrangian cut was already added in the pruning loop.
        if (!active_pruning_condition || !relaxed_in_master) add_lagrangian_cut_to_master(sol->x, *sol);

        // --- Evaluate the master's current x* via the CLASSIC LBBD: one
        // monolithic, independent subproblem per level-0 branch, solved
        // in parallel, instead of TreeSolver's nested sweep. ---
        ScenarioTree tree(inst, sol->x);
        tree.build_levels();
        const std::vector<int> level0_nodes = tree.expand_level(0, { -1 });
        const int num_level0_branches = static_cast<int>(level0_nodes.size());

        ClassicLBBDSolver classic_solver(inst);
        classic_solver.set_aggregate_trivial_paths(true);
        classic_solver.set_stats(stats_ptr);
        classic_solver.set_collect_scenarios(inst.nR <= max_jobs_for_scenario_export);
        if (time_limit_seconds > 0.0) {
            classic_solver.set_deadline(start_time +
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(time_limit_seconds)));
        }
        // Sweep rule: f(x*) - sum(optimal branch objectives so far) < master.LB  ->  abort the remaining branches.
        classic_solver.set_sweep_pruning(first_stage_revenue(inst, sol->x), master.LB);
        ClassicLBBDResult cl_result;
        {
            decomp::ScopedTime tree_time(stats_ptr ? &stats.tree_wall_ns : nullptr, nullptr);
            cl_result = classic_solver.solve(sol->x, num_level0_branches);
        }
        if (stats_ptr) {
            stats.tree_evaluations.add();
            if (cl_result.status == ClassicLBBDStatus::PrunedByLB) stats.tree_pruned_early.add();
        }

        if (cl_result.status == ClassicLBBDStatus::TimeLimit) {
            time_limit_hit = true;
            break;   // this x* was never fully evaluated -- no cut, no incumbent update
        }

        // INFEASIBLE branch or dominated x*: no-good cut; the stored branch results are discarded.
        // Only when ALL branches were solved to optimality do we reach the LB update / multicut below.
        if (cl_result.any_infeasible || cl_result.status == ClassicLBBDStatus::PrunedByLB) {
            auto [terms, num_ones] = build_no_good_terms(inst, sol->x);
            master.add_feasibility_cut(terms, 1.0 - static_cast<double>(num_ones), CutSense::GreaterEq);
            continue;
        }

        const double recourse_cost = cl_result.recourse_cost;
        if (active_lagrangian_cuts && !cl_result.any_infeasible && lagr_bound_at_x > recourse_cost + 1e-6)
            std::cerr << "LAGRANGIAN CUT INVALID: " << lagr_bound_at_x << " > Q = " << recourse_cost << "\n";

        // --- DEBUG: validate the master Lagrangian cut against the exact Q(x*)
        //if (active_lagrangian_cuts) {
        //    std::vector<LagrangianEvent> vevents;
        //    if (relaxed.compute_lagrangian_event_cuts(sol->x, {}, std::vector<int>(inst.nR, 0), vevents)) {
        //        double bound = 0.0;   // sum_e prob_e * max(0, bound_e(x*)) must not exceed Q(x*)
        //        for (const LagrangianEvent& ev : vevents) {
        //            double v = ev.intercept;
        //            for (int i = 0; i < inst.nN; ++i)
        //                for (int r = 0; r < inst.nR; ++r)
        //                    if (sol->x[i][r] > 0.5) v += ev.slope[i][r];
        //            bound += ev.prob * std::max(0.0, v);
        //        }
        //        if (bound > recourse_cost + 1e-6)
        //            std::cerr << "LAGRANGIAN CUT INVALID: " << bound << " > Q = " << recourse_cost << "\n";
        //    }
        //}

        const double fx = first_stage_revenue(inst, sol->x);
        const double candidate_lb = fx - recourse_cost;
        if (candidate_lb > master.LB) {
            master.LB = candidate_lb;
            best_x = sol->x;
            best_recourse_cost = recourse_cost;
            best_scenarios = to_scenarios(inst, cl_result);
            have_best = true;
        }

        master.update_objective_bounds(master.LB, master.UB);

        // MULTICUT: one optimality cut per level-0 branch -- mirrors
        // solver_runner.cpp's own multicut section exactly, k = the
        // branch's own s0-1 position within this round's level 0.
        for (const ClassicLBBDBranchResult& br : cl_result.branches) {
            master.add_optimality_cut(br.s0 - 1, br.objective_value, sol->x);
        }

        // Lagrangian master cuts derived from the scenario subproblems: for each level-0 branch with
        // positive cost, level-0 gamma known and deeper jobs unknown -> one cut per over-assigned realization.
        //if (active_lagrangian_cuts) {
        //    const LevelInfo& l0 = tree.levels()[0];
        //    std::vector<int> costly;   // level-0 nodes whose branch has positive cost
        //    for (const ClassicLBBDBranchResult& br : cl_result.branches)
        //        if (br.objective_value > EPS) costly.push_back(level0_nodes[br.s0 - 1]);
        //    std::vector<LagrangianEvent> node_events;   // all level-0 nodes: disjoint events, one link row
        //    for (int node : costly) {
        //
        //        const ScenarioNode& nd = tree.nodes()[node];
        //        std::vector<int> known_gamma(inst.nR, 0);
        //        for (std::size_t k = 0; k < l0.jobs.size(); ++k) known_gamma[l0.jobs[k]] = nd.gamma[k];
        //        // level-0 gamma known, deeper jobs unknown: events of those that lead to reassignment cost
        //        std::vector<LagrangianEvent> evs;
        //        if (relaxed.compute_lagrangian_event_cuts(sol->x, l0.jobs, known_gamma, evs))
        //            for (LagrangianEvent& e : evs) node_events.push_back(std::move(e));
        //    }
        //    master.add_lagrangian_event_cuts(node_events);
        //    if (stats_ptr) stats.master.lagrangian_cuts.add(static_cast<long long>(node_events.size()));
        //}
    }

    const auto end_time = std::chrono::steady_clock::now();
    result.nlbbd_time_sec = std::chrono::duration<double>(end_time - start_time).count();
    result.iterations = iteration;
    result.lb = master.LB;
    result.ub = master.UB;
    result.gap = (std::isfinite(master.LB) && std::isfinite(master.UB) && std::abs(master.LB) > EPS)
        ? (master.UB - master.LB) / std::abs(master.LB) : 0.0;
    result.nlbbd_feasible = have_best;

    if (stats_ptr) {
        for (const CutMasterInfo& ci : master.cut_info()) {
            if (ci.type == CutType::Feasibility) stats.master.feasibility_cuts.add();
            else stats.master.optimality_cuts.add();
        }
        stats.master.overassign_cuts.add(master.num_overassign_cuts());
        write_decomposition_stats_json(inst, instance_name, result.solver_name, config_tag, result.nlbbd_time_sec, stats);
    }

    if (time_limit_hit) {
        std::cout << "\n*** [classic_lbbd] Stopped early: time limit reached after "
            << elapsed_seconds() << "s (limit = " << time_limit_seconds << "s). "
            << "Reporting the best incumbent proven feasible so far, if any. "
            << "No optimality (or even convergence) guarantee applies to this result. ***\n";
    }

    if (have_best) {
        double revenue = 0.0;
        for (int i = 0; i < inst.nN; ++i) {
            for (int r = 0; r < inst.nR; ++r) {
                if (best_x[i][r] > 0.5) {
                    double coefficient = inst.a[i][r];

                    if (bool_penalty_for_no_materialization) {
                        coefficient *= (1 - value_penalty_for_no_materialization
                            * (1 - inst.p[r]));
                    }
                    revenue += coefficient;
                }
            }
        }
        result.nlbbd_objective = revenue - best_recourse_cost;
        result.mpmrsgap_x = best_x;
        result.scenarios = best_scenarios;
    }

    write_classic_lbbd_results_json(inst, instance_name, result);
    if (out_result) *out_result = result;

    std::cout << "\n[classic_lbbd] Finished '" << instance_name << "'. Feasible = " << (have_best ? "yes" : "no")
        << ", objective = " << result.nlbbd_objective
        << ", iterations = " << result.iterations
        << ", time = " << result.nlbbd_time_sec << "s\n";

    return 0;
}
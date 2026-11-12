// nlbbd_runner.cpp
// -----------------------------------------------------------------------
// See nlbbd_runner.h for the entry point description. Body moved
// verbatim out of the old main() -- see that function's own former
// comments (preserved below) for the algorithm's design rationale.
//
// CHANGE (chunked TreeSolver): TreeSolver now solves the scenario tree one
// level-0 branch at a time and frees each branch before the next, so there is
// no whole-tree solver.subproblems() / level_nodes() to scan any more. The
// round's results come from solver.branch_results() (one entry per level-0
// branch, in the same order the old level_nodes()[0] had) and from
// TreeSolverResult::any_infeasible.
// -----------------------------------------------------------------------
#include "../include/nlbbd_runner.h"

#include "../include/read_instance.h"
#include "../include/master_problem.h"
#include "../include/scenario_tree.h"
#include "../include/tree_solver.h"
#include "../include/solution_printer.h"
#include "../include/relaxed_subproblem.h"
#include "../include/mrgap.h"
#include "../include/decomposition_stats.h"
#include "../include/decomposition_stats_export.h"
#include "../include/constants.h"
#include "../include/lagrangian.h"
#include <filesystem>

#include <chrono>
#include <cmath>
#include <algorithm>
#include <cctype>
#include <string>
#include <random>
#include <iostream>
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
}

int run_nested_lbbd(const std::string& instance_name, const double time_limit_seconds, const bool active_pruning_condition, const bool active_warm_start, const bool active_lagrangian_cuts, const bool export_models, RunResult* out_result) {

    std::filesystem::create_directories("output");

    Instance inst = read_instance(instance_name);
    // print_summary(inst);

    // --- Wall-clock budget for the whole run (starts ticking here, so
    // it also covers the initial MRGAP solve below). time_limit_seconds
    // <= 0.0 means unlimited -- time_limit_exceeded() is then always
    // false and costs one comparison per call, nothing more.
    const auto nlbbd_start_time = std::chrono::steady_clock::now();
    auto elapsed_seconds = [&nlbbd_start_time]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - nlbbd_start_time).count();
        };
    auto time_limit_exceeded = [&]() {
        return time_limit_seconds > 0.0 && elapsed_seconds() >= time_limit_seconds;
        };

    RunResult result;
    result.solver_name = make_short_name("NLBBD", active_pruning_condition, active_warm_start, active_lagrangian_cuts);
    int iteration = 0;

    // --- Optional effort statistics (switch: collect_decomposition_stats, set in main.cpp).
    // stats_ptr == nullptr means every timer/counter below is skipped.
    DecompositionStats stats;
    stats.is_classic = false;
    DecompositionStats* stats_ptr = collect_decomposition_stats ? &stats : nullptr;
    const std::string config_tag = make_short_name("", active_pruning_condition, active_warm_start, active_lagrangian_cuts).substr(1);

    std::vector<std::vector<double>> best_x;
    double best_recourse_cost = 0.0;
    std::vector<ScenarioSolution> best_scenarios;   // snapshot, captured while the round's TreeSolver is alive -- see below
    bool have_best = false;
    bool time_limit_hit = false;   // set true the moment any checkpoint below catches the deadline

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

    // --- Initial incumbent: solve the deterministic MRGAP (every job
    // treated as materializing with certainty, every agent's own
    // capacity enforced directly -- see mrgap.h) to get a good starting
    // assignment fast, then hand it to CPLEX as a MIP start for the
    // master. This doesn't skip any Benders rounds by itself (the loop
    // below still runs exactly as before, and this x still needs to be
    // evaluated against the real subproblems like any other x*) -- it
    // just gives the master's own branch-and-bound a decent incumbent to
    // start from on round 0 instead of searching from scratch.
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
        //LB
        try {
            const auto mrgap_start = std::chrono::steady_clock::now();
            const std::vector<std::vector<double>> x_mrgap = solve_mrgap(inst);
            const auto mrgap_end = std::chrono::steady_clock::now();
            result.mrgap_time_sec = std::chrono::duration<double>(mrgap_end - mrgap_start).count();
            result.mrgap_feasible = true;
            master.add_mip_start(x_mrgap);

            // Compute MRGAP first-stage objective value: sum_ir (a_ir * x_ir)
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

            // Update LB directly using MRGAP solution (since recourse cost = 0)
            master.LB = mrgap_obj;
            best_x = x_mrgap;

            master.update_objective_bounds(master.LB, master.UB);

            //std::cout << "MRGAP solved; initial assignment handed to master as a MIP start.\n\n";
            //std::cout << "Initial LB updated to MRGAP objective: " << master.LB << "\n\n";

        }
        catch (const std::exception& e) {
            std::cerr << "[nlbbd] MRGAP Infeasible: " << e.what() << "\n";
            std::cout << "[nlbbd] The overall problem is infeasible because the MRGAP problem is infeasible.\n\n";
            result.mrgap_feasible = false;
            result.nlbbd_feasible = false;
            write_results_json(inst, instance_name, result);
            if (out_result) *out_result = result;
            return 1;
        }
    }

    while (true) {

        // --- Time-limit checkpoint #1: before starting a new round at
        // all (covers the case where the previous round finished just
        // as/after the deadline passed). ---
        if (time_limit_exceeded()) {
            std::cout << "\nTime limit of " << time_limit_seconds << "s reached ("
                << elapsed_seconds() << "s elapsed) before round " << (iteration + 1)
                << " could start; stopping.\n";
            time_limit_hit = true;
            break;
        }

        iteration++;
        bool ok = timed_master_solve();
        if (!ok) {
            std::cerr << "Master problem infeasible at round " << iteration << "\n";
            break;
        }

        const MasterSolution* sol = &master.get_solution();
        //std::cout << "\n\nIteration " << iteration
        //    << " | master objective = " << sol->objective_value
        //    << " | cuts so far = " << master.num_cuts() << "\n";

        // --- UB: master's own relaxed objective is always a valid upper
        // bound on the true optimum, since theta is only ever
        // under-estimated by the cuts accumulated so far. Naturally
        // non-increasing round to round; take a running min anyway to
        // guard against numerical noise.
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
            have_best = true;   // the incumbent best_x is still valid, no need to re-evaluate it
            break;
        }

        master.update_objective_bounds(master.LB, master.UB);

        // ------------------------------------------------------------------
        // CHEAP PRE-CHECK, before even the relaxed-subproblem pruning
        // loop: only relevant when more than one agent shares the last
        // period, since that is exactly the case MasterProblem::build()
        // no longer bakes a hard per-agent capacity constraint for (see
        // that class's own doc comment). If this group's raw, no-trade
        // demand already structurally exceeds their combined capacity
        // in some single resource, no amount of trading among them (nor
        // anything else in the model) can ever fix it -- rule x* out
        // immediately with a no-good cut and re-solve the master,
        // without paying for relaxed.solve() or a full tree sweep for
        // this x*. See last_period_group_structurally_infeasible()'s own
        // comment for why the check must be done per-resource, not
        // per-agent-in-any-resource, to remain sound.
        // ------------------------------------------------------------------
        //if (master.last_period_agents().size() > 1 &&
        //    last_period_group_structurally_infeasible(inst, master.last_period_agents(), sol->x)) {
        //    if (stats_ptr) stats.pruning.pruned_group_check.add();
        //    auto [terms, num_ones] = build_no_good_terms(inst, sol->x);
        //    const double rhs = 1.0 - static_cast<double>(num_ones);
        //    master.add_feasibility_cut(terms, rhs, CutSense::GreaterEq);
        //    continue;
        //}

        // ------------------------------------------------------------------
        // PRUNING LOOP, before ever building the real scenario tree.
        //
        // relaxed.solve(x) is a strictly more flexible (full-information,
        // aggregated) relaxation of the real, sequential scenario-tree
        // subproblems, so its optimum Q_hat(x) is a valid LOWER bound on
        // the tree's true expected recourse cost Q(x), and it returns
        // -infinity exactly when the real tree must be infeasible too
        // (the real feasible region is a subset of this relaxed one).
        //
        // => f(x) - Q_hat(x) is a valid UPPER bound on the true objective
        //    achievable at this x*.
        //
        // Whenever that upper bound can no longer beat master.LB (the
        // best fully-evaluated incumbent so far), or the relaxed model is
        // itself infeasible, x* is discarded right here with a no-good
        // feasibility cut and the (cheap) master is re-solved -- no
        // TreeSolver sweep is paid for.
        //
        // Termination: each cut permanently removes at least the current
        // x* from the master's finite feasible region, so this loop is
        // guaranteed to end -- either with a surviving x* (break below),
        // with master.converged, with the master running out of
        // candidates (ok == false), or with the time limit being hit.
        // ------------------------------------------------------------------
        // Over-assignment cuts on the master. With pruning on, this is done inside the pruning loop instead.
        if (!active_pruning_condition && master_overassignment_cut_off(sol->x)) continue;

        int prune_iter = 0;
        while (active_pruning_condition) {
            // --- Time-limit checkpoint #2: before each pruning
            // iteration. This loop is otherwise unbounded (driven by how
            // many candidates the master has left), so it needs its own
            // check rather than relying solely on the outer loop's.
            if (time_limit_exceeded()) {
                std::cout << "  Time limit of " << time_limit_seconds << "s reached ("
                    << elapsed_seconds() << "s elapsed) during pruning at round "
                    << iteration << "; stopping.\n";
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
                break;   // worth a full tree solve
            }

            auto [terms, num_ones] = build_no_good_terms(inst, sol->x);
            const double rhs = 1.0 - static_cast<double>(num_ones);
            master.add_feasibility_cut(terms, rhs, CutSense::GreaterEq);
            ++prune_iter;
            if (stats_ptr) {
                if (relaxed_infeasible) stats.pruning.pruned_relaxed_infeasible.add();
                else stats.pruning.pruned_relaxed_dominated.add();
            }

            iteration++;
            ok = timed_master_solve();
            if (!ok) {
                std::cerr << "Master problem became infeasible at round " << iteration
                    << " while pruning (every remaining x* is dominated or infeasible).\n";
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
        }

        if (sol == nullptr) {
            // Every candidate x* this round was dominated or infeasible,
            // and the master itself ran out of alternatives.
            break;
        }
        if (export_models) {
            // Debug export: master model as of this round (includes every
            // cut added up to and including the previous round).
            master.export_model("output/master_round_" + std::to_string(iteration) + ".lp");
        }
        if (master.converged) {
            have_best = true;   // the incumbent best_x is still valid, no need to re-evaluate it
            break;
        }
        if (time_limit_hit) {
            // Caught inside the pruning loop -- bail out of the outer
            // loop too instead of proceeding to a tree sweep.
            break;
        }


        // --- Time-limit checkpoint #3: right before this round's
        // ScenarioTree/TreeSolver sweep -- typically the most expensive
        // single step in a round, so worth its own check rather than
        // only catching the overrun at the top of the next round. ---
        if (time_limit_exceeded()) {
            time_limit_hit = true;
            break;
        }

        overassign_resolves = 0;

        // With pruning on, the Lagrangian cut was already added in the pruning loop.
        if (!active_pruning_condition && !relaxed_in_master) add_lagrangian_cut_to_master(sol->x, *sol);

        // --- Evaluate the master's current x* against the real subproblems ---
        // `tree` is only the level-structure / x template now: TreeSolver
        // builds a private tree per level-0 branch and frees it when that
        // branch has converged (see tree_solver.h).
        ScenarioTree tree(inst, sol->x);
        tree.build_levels();

        TreeSolver solver(inst, tree);
        solver.set_aggregate_trivial_paths(true);
        solver.set_stats(stats_ptr);
        solver.set_lagrangian_cuts(active_lagrangian_cuts);
        // Leaf records cost memory proportional to the number of leaves: only keep them
        // when the scenarios will be exported.
        solver.set_collect_scenarios(inst.nR <= max_jobs_for_scenario_export);
        if (export_models) {
            // One .lp per subproblem, written right before its branch is freed.
            solver.set_export("output", "round" + std::to_string(iteration) + "_");
        }
        if (time_limit_seconds > 0.0) {
            solver.set_deadline(nlbbd_start_time +
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(time_limit_seconds)));
        }
        TreeSolverResult tree_result;
        {
            decomp::ScopedTime tree_time(stats_ptr ? &stats.tree_wall_ns : nullptr, nullptr);
            tree_result = solver.solve(master, /*verbose=*/false);
        }
        if (stats_ptr) {
            stats.tree_evaluations.add();
            if (tree_result.status == TreeSolverStatus::PrunedByLB || tree_result.status == TreeSolverStatus::PrunedByUB) stats.tree_pruned_early.add();
        }

        if (tree_result.status == TreeSolverStatus::TimeLimit) {
            std::cout << "  Time limit of " << time_limit_seconds << "s reached ("
                << elapsed_seconds() << "s elapsed) during the tree sweep at round "
                << iteration << "; stopping.\n";
            time_limit_hit = true;
            break;   // no cut, no incumbent update: this x* was never fully evaluated
        }

        if (tree_result.status != TreeSolverStatus::Converged) {
            // Aborted before convergence: the level-0 LB bounds accumulated
            // so far already prove this x* can never beat the master's
            // current bounds (see TreeSolver's "EARLY PRUNING" comment).
            // Same remedy as an infeasible x* -- a no-good cut ruling it
            // out -- since there is no (partial, untrustworthy) recourse
            // cost to build an optimality cut from here.
            auto [terms, num_ones] = build_no_good_terms(inst, sol->x);
            const double rhs = 1.0 - static_cast<double>(num_ones);
            master.add_feasibility_cut(terms, rhs, CutSense::GreaterEq);
            continue;
        }

        const double recourse_cost = tree_result.recourse_cost;

        // If any subproblem came back infeasible, this x* isn't
        // implementable under some scenario in the tree -- rule it out
        // with a feasibility ("no-good") cut instead of trying to bound
        // theta_0 with a cost, and skip the LB update (Q(x*) isn't a
        // real number in that case).
        const bool any_infeasible = tree_result.any_infeasible;
        const std::vector<TreeBranchResult>& branches = solver.branch_results();
        if (active_lagrangian_cuts && !any_infeasible && lagr_bound_at_x > recourse_cost + 1e-6)
            std::cerr << "LAGRANGIAN CUT INVALID: " << lagr_bound_at_x << " > Q = " << recourse_cost << "\n";

        if (!any_infeasible) {

            //if (active_lagrangian_cuts) {
            //    const LevelInfo& l0 = tree.levels()[0];
            //    std::vector<LagrangianEvent> node_events;   // all level-0 branches: disjoint events, one link row
            //    for (const TreeBranchResult& br : branches) {
            //        if (br.aggregated) continue;  // zero cost, nothing to gain
            //        std::vector<int> known_gamma(inst.nR, 0);
            //        for (std::size_t k = 0; k < l0.jobs.size(); ++k) known_gamma[l0.jobs[k]] = br.gamma[k];
            //        // level-0 gamma known, deeper jobs unknown: events of those that lead to reassignment cost
            //        std::vector<LagrangianEvent> evs;
            //        if (relaxed.compute_lagrangian_event_cuts(sol->x, l0.jobs, known_gamma, evs))
            //            for (LagrangianEvent& e : evs) node_events.push_back(std::move(e));
            //    }
            //    master.add_lagrangian_event_cuts(node_events);
            //    if (stats_ptr) stats.master.lagrangian_cuts.add(static_cast<long long>(node_events.size()));
            //}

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
            // --- LB: best known feasible value f(x*) - Q(x*), where
            const double fx = first_stage_revenue(inst, sol->x);
            const double candidate_lb = fx - recourse_cost;
            if (candidate_lb > master.LB) {
                master.LB = candidate_lb;
                best_x = sol->x;
                best_recourse_cost = recourse_cost;
                // Plain data, expanded from the compact per-leaf records the
                // solver kept (see ScenarioSolution in tree_solver.h): no
                // CPLEX object is needed -- every branch's models are already
                // freed. This is what lets us print the final solution later
                // WITHOUT re-solving best_x's tree from scratch.
                best_scenarios = solver.per_scenario_solutions();   // only when it's the new incumbent
                have_best = true;
            }
        }

        // Tighten the master's own feasible region using the best bounds
        // known so far. Valid regardless of this round's feasibility
        // outcome: UB always just updated above, and LB (if unchanged
        // this round) is still the best value proven so far.
        master.update_objective_bounds(master.LB, master.UB);

        if (any_infeasible) {
            auto [terms, num_ones] = build_no_good_terms(inst, sol->x);
            const double rhs = 1.0 - static_cast<double>(num_ones);
            master.add_feasibility_cut(terms, rhs, CutSense::GreaterEq);
            continue;
        }

        // --- MULTICUT: one optimality cut per level-0 branch of the
        // scenario tree, instead of a single aggregated theta_0 cut for
        // the whole tree. Each branch's objective already equals rho *
        // (total recourse cost from that node onward) -- see tree_solver.h
        // -- so summing them reproduces recourse_cost exactly (as used in
        // the LB update above); cutting them individually just gives the
        // master its own, tighter theta_k per branch instead of one shared
        // theta_0.
        //
        // k is the branch's own position within THIS round's level 0 (the
        // index into branch_results(), the same order the old
        // level_nodes()[0] had) -- reused across rounds even though the
        // tree's own branching can differ round to round (jobs owned by
        // period-1 agents change with x*). Harmless: an optimality cut is
        // only ever tight at the exact x* it was derived from (see
        // add_optimality_cut's big-M form) and is non-binding (theta_k
        // defaults to its own 0 lower bound) at any other x.
        //
        // A branch already proven a fully-trivial (zero-cost) subtree by
        // TreeSolver's own aggregation needs no cut: theta_k's own 0
        // lower bound already matches the truth for it.
        for (std::size_t k = 0; k < branches.size(); ++k) {
            const TreeBranchResult& br = branches[k];
            if (br.aggregated) {
                continue;
            }
            if (br.evaluated && br.feasible) {
                master.add_optimality_cut(static_cast<int>(k), br.objective_value, sol->x);
            }
        }
    }

    // --- NLBBD summary fields: filled in HERE, right after the loop
    // ends, regardless of WHY it ended (converged, master ran out of
    // candidates, or the time limit was hit) -- these previously never
    // got set for a successful run, silently leaving nlbbd_feasible,
    // nlbbd_time_sec, iterations, lb, ub, and gap at their RunResult
    // defaults (false / 0.0) in the exported JSON. ---
    const auto nlbbd_end_time = std::chrono::steady_clock::now();
    result.nlbbd_time_sec = std::chrono::duration<double>(nlbbd_end_time - nlbbd_start_time).count();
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
        std::cout << "\n*** Stopped early: time limit reached after "
            << elapsed_seconds() << "s (limit = " << time_limit_seconds << "s). "
            << "Reporting the best incumbent proven feasible so far, if any. "
            << "No optimality (or even convergence) guarantee applies to this result. ***\n";
    }

    if (have_best) {
        double revenue = 0.0;
        for (int i = 0; i < inst.nN; ++i)
            for (int r = 0; r < inst.nR; ++r)
                if (best_x[i][r] > 0.5) {
                    double coefficient = inst.a[i][r];

                    if (bool_penalty_for_no_materialization) {
                        coefficient *= (1 - value_penalty_for_no_materialization
                            * (1 - inst.p[r]));
                    }
                    revenue += coefficient;
                }
        result.nlbbd_objective = revenue - best_recourse_cost;
        result.mpmrsgap_x = best_x;
        result.scenarios = best_scenarios;
    }

    write_results_json(inst, instance_name, result);
    if (out_result) *out_result = result;


    // NOTE: previously this re-built and re-solved best_x's ENTIRE
    // scenario tree from scratch just to print it (a full extra round of
    // CPLEX work duplicating what the loop above already computed for
    // this exact x*). best_scenarios/best_recourse_cost were captured
    // above, inside the loop, at the moment best_x was last updated --
    // so printing now needs no re-solve at all.
    if (have_best) {
        std::cout << "\nSkipping printing the final solution.\n";
        //print_final_solution(inst, best_x, best_recourse_cost, best_scenarios);
    }
    else {
        std::cout << "\nNo feasible x* was ever evaluated against the real subproblems -- nothing to print.\n";
    }

    return 0;
}
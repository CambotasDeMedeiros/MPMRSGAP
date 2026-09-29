// solver_runner.cpp
// -----------------------------------------------------------------------
// See solver_runner.h for the entry point description. Body moved
// verbatim out of the old main() -- see that function's own former
// comments (preserved below) for the algorithm's design rationale.
// -----------------------------------------------------------------------
#include "../include/solver_runner.h"

#include "../include/read_instance.h"
#include "../include/master_problem.h"
#include "../include/scenario_tree.h"
#include "../include/tree_solver.h"
#include "../include/solution_printer.h"
#include "../include/relaxed_subproblem.h"
#include "../include/deterministic_equivalent.h"
#include "../include/deterministic_equivalent_results_export.h"
#include "../include/mrgap.h"
#include "../include/classic_lbbd_solver.h"
#include "../include/classic_lbbd_results_export.h"
#include "../include/other_runners.h"
#include "../include/saa_recourse.h"
#include <filesystem>

#include <chrono>
#include <cmath>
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

int run_nested_lbbd(const std::string& instance_name, const double time_limit_seconds, const bool active_pruning_condition, const bool active_warm_start, const bool export_models, RunResult* out_result) {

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
    int iteration = 0;

    std::vector<std::vector<double>> best_x;
    double best_recourse_cost = 0.0;
    std::vector<ScenarioSolution> best_scenarios;   // snapshot, captured while the round's TreeSolver is alive -- see below
    bool have_best = false;
    bool time_limit_hit = false;   // set true the moment any checkpoint below catches the deadline

    MasterProblem master(inst);
    master.build();

    RelaxedSubproblem relaxed(inst);

    // --- Initial incumbent: solve the deterministic MRGAP (every job
    // treated as materializing with certainty, every agent's own
    // capacity enforced directly -- see mrgap.h) to get a good starting
    // assignment fast, then hand it to CPLEX as a MIP start for the
    // master. This doesn't skip any Benders rounds by itself (the loop
    // below still runs exactly as before, and this x still needs to be
    // evaluated against the real subproblems like any other x*) -- it
    // just gives the master's own branch-and-bound a decent incumbent to
    // start from on round 0 instead of searching from scratch.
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
                        mrgap_obj += inst.a[i][r];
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
        // UB
        try {
            double rho_all = 1.0;
            for (double p : inst.p) rho_all *= p;
            const bool compute_ub_all = rho_all >= std::pow(0.5, inst.nR);

            if (compute_ub_all) {

                std::vector<int> gamma_all(inst.nR, 1);

                IndividualWaitAndSee upperbound(inst, gamma_all);
                upperbound.build();
                const bool ok = upperbound.solve();
                if (ok) { //infeasible relaxation => problem infeasible
                    master.UB = std::min(upperbound.get_solution().objective_value, master.UB);
                }
            }
            else {
                std::cout << "[nlbbd] The computation of an UB was skipped.\n\n";
            }
        }
        catch (const std::exception& e) {
            std::cerr << "[nlbbd] UB problem Infeasible: " << e.what() << "\n";
            std::cout << "[nlbbd] The overall problem is infeasible because the UB problem is infeasible.\n\n";
            return 1;
        }
    }

    // DESIGN NOTE: the master uses a single recourse variable, k = 0,
    // representing the WHOLE scenario tree's total expected reassignment
    // cost -- not one k per node/scenario. This is sound because
    // TreeSolver::solve() already aggregates the entire tree (bottom-up,
    // probability-weighted) into one number per master solution x*, so a
    // single theta_0 tied to that one number is the right granularity;
    // introducing separate k's per node would only make sense if the
    // master wanted independent bounds on parts of the tree, which it
    // doesn't here.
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
        bool ok = master.solve();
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
        master.converged = (master.UB - master.LB <= gap_tolerance);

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
            << "\n\n";

        if (master.converged) {
            have_best = true;   // the incumbent best_x is still valid, no need to re-evaluate it
            break;
        }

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
        if (master.last_period_agents().size() > 1 &&
            last_period_group_structurally_infeasible(inst, master.last_period_agents(), sol->x)) {
            //std::cout << "  Last-period agent group structurally infeasible in some resource "
            //    "(no amount of same-period trading can fix it) -> pruning without building "
            //    "the real scenario tree.\n";
            auto [terms, num_ones] = build_no_good_terms(inst, sol->x);
            const double rhs = 1.0 - static_cast<double>(num_ones);
            master.add_feasibility_cut(terms, rhs, CutSense::GreaterEq);
            continue;
        }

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

            const double Q_hat = relaxed.solve(sol->x);
            const bool relaxed_infeasible = (Q_hat == -std::numeric_limits<double>::infinity());
            const double x_upper_bound = relaxed_infeasible
                ? -std::numeric_limits<double>::infinity()
                : (sol->objective_value - Q_hat);
            const bool dominated = !relaxed_infeasible && (x_upper_bound < master.LB - gap_tolerance);

            if (export_models) {
                relaxed.export_model("output/relaxed_subproblem_round_" + std::to_string(iteration)
                    + "_prune" + std::to_string(prune_iter) + ".lp");
            }

            if (!relaxed_infeasible && !dominated) {
                //std::cout << "  Relaxed-subproblem recourse LB = " << Q_hat
                //    << "  ->  upper bound on true objective = " << x_upper_bound
                //    << "  (survives pruning)\n";
                break;   // worth a full tree solve
            }

            if (relaxed_infeasible) {
                //std::cout << "  Relaxed subproblem infeasible under this x* "
                //    "-> pruning without building the real scenario tree.\n";
            }
            else {
                //std::cout << "  f(x*) - Q_hat(x*) = " << x_upper_bound
                //    << " cannot beat current LB = " << master.LB
                //    << " -> pruning without building the real scenario tree.\n";
            }

            auto [terms, num_ones] = build_no_good_terms(inst, sol->x);
            const double rhs = 1.0 - static_cast<double>(num_ones);
            master.add_feasibility_cut(terms, rhs, CutSense::GreaterEq);
            ++prune_iter;

            iteration++;
            ok = master.solve();
            //if (iteration >= 151) {
            //    master.export_model("output/master_round_" + std::to_string(iteration) + ".lp");
            //}
            if (!ok) {
                std::cerr << "Master problem became infeasible at round " << iteration
                    << " while pruning (every remaining x* is dominated or infeasible).\n";
                sol = nullptr;
                break;
            }

            sol = &master.get_solution();
            master.UB = std::min(master.UB, sol->objective_value);
            master.converged = (master.UB - master.LB <= gap_tolerance);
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
                << "\n\n";

            /*std::cout << "  -> re-solved master after pruning cut #" << prune_iter
                << " | objective = " << sol->objective_value
                << " | cuts so far = " << master.num_cuts() << "\n";
            std::cout << "  Master: LB = " << master.LB << ", UB = " << master.UB
                << (master.converged ? "  (converged)" : "") << "\n";*/

            if (master.converged) {
                have_best = true;
                break;
            }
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
            //std::cout << "Prunned Iterations: " << prune_iter << "\n";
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

        // --- Evaluate the master's current x* against the real subproblems ---
        ScenarioTree tree(inst, sol->x);
        tree.build_levels();

        TreeSolver solver(inst, tree);
        solver.set_aggregate_trivial_paths(true);
        if (time_limit_seconds > 0.0) {
            solver.set_deadline(nlbbd_start_time +
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(time_limit_seconds)));
        }
        const TreeSolverResult tree_result = solver.solve(master, /*verbose=*/false); //Setting to true prints more informaiton in the console

        //if (tree_result.status == TreeSolverStatus::TimeLimit) {
        //    std::cout << "  Time limit of " << time_limit_seconds << "s reached ("
        //        << elapsed_seconds() << "s elapsed) during the tree sweep at round "
        //        << iteration << "; stopping.\n";
        //    time_limit_hit = true;
        //    break;   // no cut, no incumbent update: this x* was never fully evaluated
        //}

        if (tree_result.status != TreeSolverStatus::Converged) {
            // Aborted before convergence: the level-0 LB/UB bounds
            // accumulated so far already prove this x* can never beat
            // the master's current bounds (see TreeSolver's "EARLY
            // PRUNING DURING THE SWEEP" class comment). Same remedy as
            // an infeasible x* -- a no-good cut ruling it out -- since
            // there is no (partial, untrustworthy) recourse cost to
            // build an optimality cut from here.
            //std::cout << "  Tree sweep pruned early ("
            //    << (tree_result.status == TreeSolverStatus::PrunedByLB ? "LB" : "UB")
            //    << " dominance) -> adding a no-good cut without finishing the tree.\n";

            auto [terms, num_ones] = build_no_good_terms(inst, sol->x);
            const double rhs = 1.0 - static_cast<double>(num_ones);
            master.add_feasibility_cut(terms, rhs, CutSense::GreaterEq);
            continue;
        }

        const double recourse_cost = tree_result.recourse_cost;

        if (export_models) {
            // Debug export: every subproblem built/solved this round.
            solver.export_all_subproblems("output", "round" + std::to_string(iteration) + "_");
        }

        // If any subproblem came back infeasible, this x* isn't
        // implementable under some scenario in the tree -- rule it out
        // with a feasibility ("no-good") cut instead of trying to bound
        // theta_0 with a cost, and skip the LB update (Q(x*) isn't a
        // real number in that case).
        bool any_infeasible = false;
        for (const auto& [node_index, sp] : solver.subproblems()) {
            if (!sp->get_solution().feasible) {
                any_infeasible = true;
                break;
            }
        }

        if (!any_infeasible) {
            // --- LB: best known feasible value f(x*) - Q(x*), where
            const double candidate_lb = sol->objective_value - recourse_cost;
            if (candidate_lb > master.LB) {
                master.LB = candidate_lb;
                best_x = sol->x;
                best_recourse_cost = recourse_cost;
                // Extracted HERE, while `solver` (and every Subproblem/CPLEX
                // environment underneath it) is still alive for this round.
                // This is a plain-data snapshot (see ScenarioSolution in
                // tree_solver.h) -- it does not keep `solver`/`tree` or any
                // CPLEX object resident, only the small per-scenario w
                // tensors and probabilities. This is what lets us print the
                // final solution later WITHOUT re-solving best_x's tree from
                // scratch.
                best_scenarios = solver.per_scenario_solutions();   // only when it's the new incumbent
                have_best = true;
            }
        }

        // Nothing further is needed from the CPLEX side: recourse_cost and best_scenarios
        // are plain data. export_all_subproblems (above) and the any_infeasible scan (above)
        // have already run.
        solver.release_all_environments();
        //master.converged = (master.UB - master.LB <= gap_tolerance);

        // Tighten the master's own feasible region using the best bounds
        // known so far. Valid regardless of this round's feasibility
        // outcome: UB always just updated above, and LB (if unchanged
        // this round) is still the best value proven so far.
        master.update_objective_bounds(master.LB, master.UB);

        //std::cout << "  -> UB = " << master.UB << ", LB = " << master.LB
        //    << (master.converged ? "  (converged)" : "") << "\n";

        //if (master.converged) {
        //    break;
        //}

        // Shared "no-good" term (sum_{S0} x_ir - sum_{S1} x_ir), used by
        // both the feasibility cut and (if not infeasible) as the
        // provenance solution recorded alongside the optimality cut.
        //std::vector<CutMasterTerm> terms;
        //terms.reserve(static_cast<std::size_t>(inst.nN) * inst.nR);
        //int num_ones = 0;
        //for (int i = 0; i < inst.nN; ++i) {
        //    for (int r = 0; r < inst.nR; ++r) {
        //        if (sol->x[i][r] > 0.5) {
        //            terms.push_back({ i, r, -1.0 });
        //            ++num_ones;
        //        }
        //        else {
        //            terms.push_back({ i, r, 1.0 });
        //        }
        //    }
        //}

        if (any_infeasible) {
            //std::cout << "  -> at least one subproblem infeasible for this x*; adding feasibility cut.\n";
            auto [terms, num_ones] = build_no_good_terms(inst, sol->x);
            const double rhs = 1.0 - static_cast<double>(num_ones);
            master.add_feasibility_cut(terms, rhs, CutSense::GreaterEq);
            continue;
        }

        //if (any_infeasible) {
        //    //std::cout << "  -> at least one subproblem infeasible for this x*; adding feasibility cut.\n";
        //    auto [terms, num_ones] = build_no_good_terms(inst, sol->x);
        //    const double rhs = 1.0 - static_cast<double>(num_ones);
        //    master.add_feasibility_cut(terms, rhs, CutSense::GreaterEq);
        //    continue;
        //}

        // --- MULTICUT: one optimality cut per level-0 branch of the
        // scenario tree, instead of a single aggregated theta_0 cut for
        // the whole tree. Each level-0 Subproblem's own objective already
        // equals rho * (total recourse cost from that node onward) --
        // see tree_solver.h's "WHY THE OBJECTIVE = rho *
        // total_recourse_cost" derivation -- so summing them reproduces
        // recourse_cost exactly (as used in the LB update above); cutting
        // them individually just gives the master its own, tighter
        // theta_k per branch instead of one shared theta_0.
        //
        // k is the branch's own position within THIS round's level 0
        // (solver.level_nodes()[0]) -- reused across rounds even though
        // the tree's own branching can differ round to round (jobs owned
        // by period-1 agents change with x*). Harmless: an optimality
        // cut is only ever tight at the exact x* it was derived from
        // (see add_optimality_cut's big-M form) and is non-binding
        // (theta_k defaults to its own 0 lower bound) at any other x,
        // including a later round's x* that happens to reuse the same k
        // for an unrelated branch.
        //
        // A branch already proven a fully-trivial (zero-cost) subtree by
        // TreeSolver's own aggregation needs no cut: theta_k's own 0
        // lower bound already matches the truth for it.
        const std::vector<int>& level0_nodes = solver.level_nodes()[0];
        const auto& level0_subproblems = solver.subproblems();
        for (std::size_t k = 0; k < level0_nodes.size(); ++k) {
            const int node_index = level0_nodes[k];
            if (solver.aggregated_leaves().count(node_index)) {
                continue;
            }
            auto it = level0_subproblems.find(node_index);
            if (it != level0_subproblems.end() && it->second->get_solution().feasible) {
                master.add_optimality_cut(static_cast<int>(k), it->second->get_objective_value(), sol->x);
            }
        }

        //std::cout << "  -> total expected recourse cost from the tree = " << recourse_cost << "\n";
        //master.add_optimality_cut(0, recourse_cost, sol->x);
    }

    // Inspect the provenance of every cut added, e.g. for logging.
    //for (std::size_t k = 0; k < master.cut_info().size(); ++k) {
    //    const CutMasterInfo& info = master.cut_info()[k];
    //    if (info.type == CutType::Feasibility) {
    //        std::cout << "Cut " << k << ": feasibility cut\n";
    //    }
    //    else {
    //        std::cout << "Cut " << k << ": optimality cut, objective = "
    //            << info.objective_value << "\n";
    //    }
    //}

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
                if (best_x[i][r] > 0.5) revenue += inst.a[i][r];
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

int run_deterministic_equivalent(const std::string& instance_name, const double time_limit_seconds, RunResult* out_result) {

    std::filesystem::create_directories("output");

    Instance inst = read_instance(instance_name);

    // --- Wall-clock budget for the whole run (starts ticking here, so
    // it also covers the initial MRGAP solve below). time_limit_seconds
    // <= 0.0 means unlimited -- time_limit_exceeded() is then always
    // false and costs one comparison per call, nothing more.
    const auto deterministic_equivalent_start_time = std::chrono::steady_clock::now();
    auto elapsed_seconds = [&deterministic_equivalent_start_time]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - deterministic_equivalent_start_time).count();
        };

    RunResult result;   // reused as a convenient field bag -- NOT written via write_results_json,
    // since that would emit an "mrgap" block this pipeline has no use for;
    // see deterministic_equivalent_results_export.h.

    // NOTE: DeterministicEquivalent's own multi-last-period handling is
    // deferred (it needs its own new decision variable for that case --
    // see subproblem.h's generalization notes); this function is
    // unchanged.
    if (inst.nR > 20) {
        std::cerr << "Refusing to build the deterministic equivalent for '" << instance_name
            << "': nR = " << inst.nR << " would need on the order of 2^" << inst.nR
            << " scenarios plus a comparable multiple of non-anticipativity constraints -- "
            "far beyond what this validation-only formulation is meant for. Use a smaller "
            "instance instead.\n";
        result.nlbbd_feasible = false;
        write_deterministic_equivalent_results_json(inst, instance_name, result);
        if (out_result) *out_result = result;
        return 1;
    }

    DeterministicEquivalent deterministic_equivalent(inst);

    deterministic_equivalent.build();

    // Set the limit AFTER build(): building 2^nR scenarios can itself take a
    // while, and CPLEX's TimeLimit only counts the solve. Pass only the time
    // that is actually left.
    bool skip_solve = false;
    if (time_limit_seconds > 0.0) {
        const double remaining = time_limit_seconds - elapsed_seconds();
        if (remaining <= 0.0) {
            skip_solve = true;   // budget exhausted by the build itself
        }
        else {
            deterministic_equivalent.set_time_limit(remaining);
        }
    }

    std::cout << "\n[deterministic_equivalent] '" << instance_name << "': built with "
        << deterministic_equivalent.num_scenarios() << " scenarios; solving...\n";

    const bool ok = skip_solve ? false : deterministic_equivalent.solve();
    const double elapsed = elapsed_seconds();

    result.nlbbd_feasible = ok;
    result.nlbbd_time_sec = elapsed;
    result.iterations = 1;   // one monolithic CPLEX solve, no outer Benders loop
    result.time_limit_hit = skip_solve;

    if (ok) {
        const DeterministicEquivalentSolution& sol = deterministic_equivalent.get_solution();

        // LB = incumbent, UB = CPLEX best bound (maximization). If optimal, they coincide.
        result.nlbbd_objective = sol.objective_value;
        result.lb = sol.objective_value;
        result.ub = sol.best_bound;
        result.gap = (std::abs(result.lb) > EPS && std::isfinite(result.ub))
            ? (result.ub - result.lb) / std::abs(result.lb) : 0.0;
        result.proven_optimal = sol.optimal;
        result.time_limit_hit = sol.time_limit_reached;
        result.mpmrsgap_x = sol.x;
        result.scenarios = sol.scenarios;

        std::cout << "[deterministic_equivalent] '" << instance_name << "': objective = "
            << sol.objective_value << ", UB = " << sol.best_bound
            << ", gap = " << result.gap * 100.0 << "%"
            << (sol.optimal ? " (optimal)" : " (time limit: best feasible solution, NOT proven optimal)")
            << "  (solved in " << elapsed << "s)\n";
    }
    else {
        if (!skip_solve) {
            const DeterministicEquivalentSolution& sol = deterministic_equivalent.get_solution();
            result.time_limit_hit = sol.time_limit_reached;
            result.ub = sol.best_bound;   // may still be finite even without an incumbent
        }
        std::cout << "[deterministic_equivalent] '" << instance_name << "': "
            << (result.time_limit_hit ? "time limit reached with NO feasible solution found"
                : "INFEASIBLE")
            << " after " << elapsed << "s.\n";
    }

    write_deterministic_equivalent_results_json(inst, instance_name, result);
    if (out_result) *out_result = result;

    return ok ? 0 : 1;
}


// -----------------------------------------------------------------------
// See classic_lbbd_runner.h. Deliberately mirrors run_nested_lbbd()
// (solver_runner.cpp) wherever the algorithm doesn't differ, so the two
// are an apples-to-apples benchmarking pair: same MRGAP warm start, same
// RelaxedSubproblem pruning loop, same last-period-group pre-check, same
// feasibility/optimality cut conventions, same time-limit checkpoints.
// The ONLY difference is how a surviving x*'s TRUE recourse cost Q(x*)
// gets computed: TreeSolver's nested, level-by-level Benders sweep is
// replaced by ClassicLBBDSolver's parallel, per-level-0-branch monolithic
// MIP solves (see classic_lbbd_solver.h / classic_lbbd_subproblem.h).
// -----------------------------------------------------------------------
int run_classic_lbbd(const std::string& instance_name, const double time_limit_seconds,
    const bool active_pruning_condition, const bool active_warm_start,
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
    int iteration = 0;

    std::vector<std::vector<double>> best_x;
    double best_recourse_cost = 0.0;
    bool have_best = false;
    bool time_limit_hit = false;

    MasterProblem master(inst);
    master.build();

    RelaxedSubproblem relaxed(inst);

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
                    if (x_mrgap[i][r] > 0.5) mrgap_obj += inst.a[i][r];
                }
            }

            result.mrgap_objective = mrgap_obj;
            result.mrgap_x = x_mrgap;

            have_best = true;
            result.mpmrsgap_x = x_mrgap;
            result.nlbbd_objective = mrgap_obj;

            master.LB = mrgap_obj;
            best_x = x_mrgap;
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
        // UB
        try {
            std::vector<int> gamma_all(inst.nR, 1), gamma_mode(inst.nR);
            for (int r = 0; r < inst.nR; ++r) gamma_mode[r] = inst.p[r] >= 0.5 ? 1 : 0;

            IndividualWaitAndSee upperbound(inst, gamma_mode);
            upperbound.build();
            const bool ok = upperbound.solve();
            if (ok) { //infeasible relaxation => problem infeasible
                master.UB = std::min(upperbound.get_solution().objective_value, master.UB);
            }
        }
        catch (const std::exception& e) {
            std::cerr << "[classic_lbbd] UB problem Infeasible: " << e.what() << "\n";
            std::cout << "[classic_lbbd] The overall problem is infeasible because the UB problem is infeasible.\n\n";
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
        bool ok = master.solve();
        if (!ok) {
            std::cerr << "[classic_lbbd] Master problem infeasible at round " << iteration << "\n";
            break;
        }

        const MasterSolution* sol = &master.get_solution();

        master.UB = std::min(master.UB, sol->objective_value);
        master.converged = (master.UB - master.LB <= gap_tolerance);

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
            << "\n\n";

        if (master.converged) {
            have_best = true;
            break;
        }

        if (master.last_period_agents().size() > 1 &&
            last_period_group_structurally_infeasible(inst, master.last_period_agents(), sol->x)) {
            auto [terms, num_ones] = build_no_good_terms(inst, sol->x);
            master.add_feasibility_cut(terms, 1.0 - static_cast<double>(num_ones), CutSense::GreaterEq);
            continue;
        }

        // --- Same cheap RelaxedSubproblem pruning loop as run_nested_lbbd,
        // shared verbatim (both pipelines lean on the same, already
        // validated bound) -- see solver_runner.cpp for the full
        // reasoning. ---
        int prune_iter = 0;
        while (active_pruning_condition) {
            if (time_limit_exceeded()) {
                time_limit_hit = true;
                break;
            }

            const double Q_hat = relaxed.solve(sol->x);
            const bool relaxed_infeasible = (Q_hat == -std::numeric_limits<double>::infinity());
            const double x_upper_bound = relaxed_infeasible
                ? -std::numeric_limits<double>::infinity()
                : (sol->objective_value - Q_hat);
            const bool dominated = !relaxed_infeasible && (x_upper_bound < master.LB - gap_tolerance);

            if (export_models) {
                relaxed.export_model("output/classic_lbbd_relaxed_round_" + std::to_string(iteration)
                    + "_prune" + std::to_string(prune_iter) + ".lp");
            }

            if (!relaxed_infeasible && !dominated) {
                break;   // worth a full classic-LBBD evaluation
            }

            auto [terms, num_ones] = build_no_good_terms(inst, sol->x);
            master.add_feasibility_cut(terms, 1.0 - static_cast<double>(num_ones), CutSense::GreaterEq);
            ++prune_iter;

            iteration++;
            ok = master.solve();
            if (!ok) {
                sol = nullptr;
                break;
            }

            sol = &master.get_solution();
            master.UB = std::min(master.UB, sol->objective_value);
            master.converged = (master.UB - master.LB <= gap_tolerance);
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
                << "\n\n";

            if (master.converged) {
                have_best = true;
                break;
            }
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

        // --- Evaluate the master's current x* via the CLASSIC LBBD: one
        // monolithic, independent subproblem per level-0 branch, solved
        // in parallel, instead of TreeSolver's nested sweep. ---
        ScenarioTree tree(inst, sol->x);
        tree.build_levels();
        const std::vector<int> level0_nodes = tree.expand_level(0, { -1 });
        const int num_level0_branches = static_cast<int>(level0_nodes.size());

        ClassicLBBDSolver classic_solver(inst);
        classic_solver.set_aggregate_trivial_paths(true);
        if (time_limit_seconds > 0.0) {
            classic_solver.set_deadline(start_time +
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(time_limit_seconds)));
        }
        const ClassicLBBDResult cl_result = classic_solver.solve(sol->x, num_level0_branches);

        if (cl_result.status == ClassicLBBDStatus::TimeLimit) {
            time_limit_hit = true;
            break;   // this x* was never fully evaluated -- no cut, no incumbent update
        }

        if (cl_result.any_infeasible) {
            auto [terms, num_ones] = build_no_good_terms(inst, sol->x);
            master.add_feasibility_cut(terms, 1.0 - static_cast<double>(num_ones), CutSense::GreaterEq);
            continue;
        }

        const double recourse_cost = cl_result.recourse_cost;

        const double candidate_lb = sol->objective_value - recourse_cost;
        if (candidate_lb > master.LB) {
            master.LB = candidate_lb;
            best_x = sol->x;
            best_recourse_cost = recourse_cost;
            have_best = true;
        }

        master.update_objective_bounds(master.LB, master.UB);

        // MULTICUT: one optimality cut per level-0 branch -- mirrors
        // solver_runner.cpp's own multicut section exactly, k = the
        // branch's own s0-1 position within this round's level 0.
        for (const ClassicLBBDBranchResult& br : cl_result.branches) {
            master.add_optimality_cut(br.s0 - 1, br.objective_value, sol->x);
        }
        // Aggregate cut for the whole tree, same convention as
        // run_nested_lbbd (also on theta_0 -- harmless redundancy with
        // the k=0 branch cut above, both are valid lower bounds).
        //master.add_optimality_cut(0, recourse_cost, sol->x);
    }

    const auto end_time = std::chrono::steady_clock::now();
    result.nlbbd_time_sec = std::chrono::duration<double>(end_time - start_time).count();
    result.iterations = iteration;
    result.lb = master.LB;
    result.ub = master.UB;
    result.gap = (std::isfinite(master.LB) && std::isfinite(master.UB) && std::abs(master.LB) > EPS)
        ? (master.UB - master.LB) / std::abs(master.LB) : 0.0;
    result.nlbbd_feasible = have_best;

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
                if (best_x[i][r] > 0.5) revenue += inst.a[i][r];
            }
        }
        result.nlbbd_objective = revenue - best_recourse_cost;
        result.mpmrsgap_x = best_x;
    }

    write_classic_lbbd_results_json(inst, instance_name, result);
    if (out_result) *out_result = result;

    std::cout << "\n[classic_lbbd] Finished '" << instance_name << "'. Feasible = " << (have_best ? "yes" : "no")
        << ", objective = " << result.nlbbd_objective
        << ", iterations = " << result.iterations
        << ", time = " << result.nlbbd_time_sec << "s\n";

    return 0;
}

int run_mrgap(const std::string& instance_name) {

    std::filesystem::create_directories("output");
    Instance inst = read_instance(instance_name);

    try {
        const std::vector<std::vector<double>> x_mrgap = solve_mrgap(inst);  
    }
    catch (const std::exception& e) {
        std::cerr << "[mrgap] MRGAP Infeasible: " << e.what() << "\n";
        return 1;
    }
    
    return 0;
}

int run_SAA(const std::string& instance_name, const double time_limit_seconds,
    const int number_scenarios, const bool export_model_flag, RunResult* out_result) {

    std::filesystem::create_directories("output");
    Instance inst = read_instance(instance_name);

    const auto start_time = std::chrono::steady_clock::now();
    auto elapsed_seconds = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
        };
    auto time_limit_exceeded = [&]() {
        return time_limit_seconds > 0.0 && elapsed_seconds() >= time_limit_seconds;
        };

    RunResult result;
    int iteration = 0;
    std::vector<std::vector<double>> best_x;
    double best_recourse_cost = 0.0;
    std::vector<ScenarioSolution> best_scenarios;
    bool have_best = false;
    bool time_limit_hit = false;

    // ONE sample, reused for every x* (common random numbers).
    std::mt19937_64 rng(std::random_device{}());
    const SAASample sample = draw_saa_sample(inst, number_scenarios, rng);

    MasterProblem master(inst);
    master.build();
    RelaxedSubproblem relaxed(inst);

    // ---- LB: MRGAP warm start ----
    try {
        const auto t0 = std::chrono::steady_clock::now();
        const auto x_mrgap = solve_mrgap(inst);
        result.mrgap_time_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        result.mrgap_feasible = true;
        master.add_mip_start(x_mrgap);

        double mrgap_obj = 0.0;
        for (int i = 0; i < inst.nN; ++i)
            for (int r = 0; r < inst.nR; ++r)
                if (x_mrgap[i][r] > 0.5) mrgap_obj += inst.a[i][r];

        result.mrgap_objective = mrgap_obj;
        result.mrgap_x = x_mrgap;
        have_best = true;
        result.mpmrsgap_x = x_mrgap;
        result.nlbbd_objective = mrgap_obj;
        master.LB = mrgap_obj;
        best_x = x_mrgap;
    }
    catch (const std::exception& e) {
        std::cerr << "[saa] MRGAP Infeasible: " << e.what() << "\n";
        result.mrgap_feasible = false;
        result.nlbbd_feasible = false;
        write_results_json(inst, instance_name, result);
        if (out_result) *out_result = result;
        return 1;
    }

    // ---- UB ----
    try {
        double rho_all = 1.0;
        for (double p : inst.p) rho_all *= p;
        if (rho_all >= std::pow(0.5, inst.nR)) {
            std::vector<int> gamma_all(inst.nR, 1);
            IndividualWaitAndSee ub(inst, gamma_all);
            ub.build();
            if (ub.solve()) master.UB = std::min(ub.get_solution().objective_value, master.UB);
        }
    }
    catch (const std::exception& e) {
        std::cerr << "[saa] UB problem infeasible: " << e.what() << "\n";
        return 1;
    }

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
        if (master.converged) { have_best = true; break; }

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
            const double x_ub = relaxed_infeasible ? -std::numeric_limits<double>::infinity()
                : (sol->objective_value - Q_hat);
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
            if (master.converged) { have_best = true; break; }
        }
        if (sol == nullptr || time_limit_hit) break;
        if (master.converged) { have_best = true; break; }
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
        const double candidate_lb = sol->objective_value - recourse_approx;
        if (candidate_lb > master.LB) {
            master.LB = candidate_lb;
            best_x = sol->x;
            best_recourse_cost = recourse_approx;
            best_scenarios = ss.scenarios;
            have_best = true;
        }
        master.update_objective_bounds(master.LB, master.UB);
        master.add_optimality_cut(0, recourse_approx, sol->x);
    }

    result.nlbbd_time_sec = elapsed_seconds();
    result.iterations = iteration;
    result.lb = master.LB;
    result.ub = master.UB;
    result.gap = (std::isfinite(master.LB) && std::isfinite(master.UB) && std::abs(master.LB) > EPS)
        ? (master.UB - master.LB) / std::abs(master.LB) : 0.0;
    result.nlbbd_feasible = have_best;

    if (have_best) {
        double revenue = 0.0;
        for (int i = 0; i < inst.nN; ++i)
            for (int r = 0; r < inst.nR; ++r)
                if (best_x[i][r] > 0.5) revenue += inst.a[i][r];
        result.nlbbd_objective = revenue - best_recourse_cost;
        result.mpmrsgap_x = best_x;
        result.scenarios = best_scenarios;
    }

    write_results_json(inst, instance_name, result);
    if (out_result) *out_result = result;
    return 0;
}
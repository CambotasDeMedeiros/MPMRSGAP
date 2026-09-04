// Nested_Logic-Based_Benders_Decomposition.cpp : This file contains the 'main' function. Program execution begins and ends there.
#include "../include/read_instance.h"
#include "../include/master_problem.h"
#include "../include/scenario_tree.h"
#include "../include/tree_solver.h"
#include "../include/solution_printer.h"
#include "../include/mrgap.h"
#include <filesystem> 

#include <cmath>
#include <iostream>

int main() {

    // TO DO:
    //  - If in a subproblem an agent the capacity is not violated, then the correspoding w can be fixed to zero;
    //  - If in a subproblem every agent does not have the capcity violated, we may not solve the problem, because the we can fix the variables to zero;
    //  - We can aggregate scenarios where the realization of gamma leads to never violated capacities.
    //  - Add cuts.

    // DEBBUG:
	//  - Guarantee that we are not solving uncessessary problems, that is if the porblem is infeasible, we should not solve its children.

    std::string instance_name = "mpmrsgap_01";

	bool export_models = false;

    std::filesystem::create_directories("output");

    Instance inst = read_instance(instance_name);
    // print_summary(inst);

   

    const int num_rounds = 1000;

    std::vector<std::vector<double>> best_x;
    double best_recourse_cost = 0.0;
    std::vector<ScenarioSolution> best_scenarios;   // snapshot, captured while the round's TreeSolver is alive -- see below
    bool have_best = false;

    MasterProblem master(inst);
    master.build();

    // --- Initial incumbent: solve the deterministic MRGAP (every job
    // treated as materializing with certainty, every agent's own
    // capacity enforced directly -- see mrgap.h) to get a good starting
    // assignment fast, then hand it to CPLEX as a MIP start for the
    // master. This doesn't skip any Benders rounds by itself (the loop
    // below still runs exactly as before, and this x still needs to be
    // evaluated against the real subproblems like any other x*) -- it
    // just gives the master's own branch-and-bound a decent incumbent to
    // start from on round 0 instead of searching from scratch.
    //try {
    //    const std::vector<std::vector<double>> x_mrgap = solve_mrgap(inst);
    //    master.add_mip_start(x_mrgap);
    //
    //    // Compute MRGAP first-stage objective value: sum_ir (a_ir * x_ir)
    //    double mrgap_obj = 0.0;
    //    for (int i = 0; i < inst.nN; ++i) {
    //        for (int r = 0; r < inst.nR; ++r) {
    //            if (x_mrgap[i][r] > 0.5) {
    //                mrgap_obj += inst.a[i][r];
    //            }
    //        }
    //    }
    //
    //    // Update LB directly using MRGAP solution (since recourse cost = 0)
    //    master.LB = mrgap_obj;
    //    best_x = x_mrgap;
    //
    //    std::cout << "MRGAP solved; initial assignment handed to master as a MIP start.\n\n";
    //    std::cout << "Initial LB updated to MRGAP objective: " << master.LB << "\n\n";
    //}
    //catch (const std::exception& e) {
    //    std::cerr << "MRGAP Infeasible: " << e.what() << "\n";
    //    std::cout << "The overall problem is infeasible because the MRGAP problem is infeasible.\n\n";
    //    return 1; // Terminate execution immediately
    //}

    // DESIGN NOTE: the master uses a single recourse variable, k = 0,
    // representing the WHOLE scenario tree's total expected reassignment
    // cost -- not one k per node/scenario. This is sound because
    // TreeSolver::solve() already aggregates the entire tree (bottom-up,
    // probability-weighted) into one number per master solution x*, so a
    // single theta_0 tied to that one number is the right granularity;
    // introducing separate k's per node would only make sense if the
    // master wanted independent bounds on parts of the tree, which it
    // doesn't here.
    for (int round = 0; round < num_rounds; ++round) {
        bool ok = master.solve();
        if (!ok) {
            std::cerr << "Master problem infeasible at round " << round << "\n";
            break;
        }

        if (export_models) {
            // Debug export: master model as of this round (includes every
            // cut added up to and including the previous round).
            master.export_model("output/master_round_" + std::to_string(round) + ".lp");
        }

        const MasterSolution& sol = master.get_solution();
        std::cout << "\n\nRound " << round
            << " | master objective = " << sol.objective_value
            << " | cuts so far = " << master.num_cuts() << "\n";

        // --- UB: master's own relaxed objective is always a valid upper
        // bound on the true optimum, since theta is only ever
        // under-estimated by the cuts accumulated so far. Naturally
        // non-increasing round to round; take a running min anyway to
        // guard against numerical noise.
        master.UB = std::min(master.UB, sol.objective_value);
        master.converged = (master.UB - master.LB <= gap_tolerance);

		std::cout << "Master: LB = " << master.LB << ", UB = " << master.UB
			<< (master.converged ? "  (converged)" : "") << "\n\n";

        if (master.converged) {
            break;
        }


        // --- Evaluate the master's current x* against the real subproblems ---
        ScenarioTree tree(inst, sol.x);
        tree.build_levels();

        TreeSolver solver(inst, tree);
        const double recourse_cost = solver.solve(/*verbose=*/true); //Setting to true prints more informaiton in the console

        if (export_models) {
            // Debug export: every subproblem built/solved this round.
            solver.export_all_subproblems("output", "round" + std::to_string(round) + "_");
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
            const double candidate_lb = sol.objective_value - recourse_cost;
            master.LB = std::max(master.LB, candidate_lb);

            if (master.LB == candidate_lb) {
                best_x = sol.x;   // owned copy -- see the comment above best_x's declaration
                best_recourse_cost = recourse_cost;
            }
            // Extracted HERE, while `solver` (and every Subproblem/CPLEX
            // environment underneath it) is still alive for this round.
            // This is a plain-data snapshot (see ScenarioSolution in
            // tree_solver.h) -- it does not keep `solver`/`tree` or any
            // CPLEX object resident, only the small per-scenario w
            // tensors and probabilities. This is what lets us print the
            // final solution later WITHOUT re-solving best_x's tree from
            // scratch.
            best_scenarios = solver.per_scenario_solutions();
            have_best = true;
        }

        //master.converged = (master.UB - master.LB <= gap_tolerance);

        // Tighten the master's own feasible region using the best bounds
        // known so far. Valid regardless of this round's feasibility
        // outcome: UB always just updated above, and LB (if unchanged
        // this round) is still the best value proven so far.
        master.update_objective_bounds(master.LB, master.UB);

        std::cout << "  -> UB = " << master.UB << ", LB = " << master.LB
            << (master.converged ? "  (converged)" : "") << "\n";

        //if (master.converged) {
        //    break;
        //}

        // Shared "no-good" term (sum_{S0} x_ir - sum_{S1} x_ir), used by
        // both the feasibility cut and (if not infeasible) as the
        // provenance solution recorded alongside the optimality cut.
        std::vector<CutMasterTerm> terms;
        terms.reserve(static_cast<std::size_t>(inst.nN) * inst.nR);
        int num_ones = 0;
        for (int i = 0; i < inst.nN; ++i) {
            for (int r = 0; r < inst.nR; ++r) {
                if (sol.x[i][r] > 0.5) {
                    terms.push_back({ i, r, -1.0 });
                    ++num_ones;
                }
                else {
                    terms.push_back({ i, r, 1.0 });
                }
            }
        }

        if (any_infeasible) {
            std::cout << "  -> at least one subproblem infeasible for this x*; adding feasibility cut.\n";
            const double rhs = 1.0 - static_cast<double>(num_ones);
            master.add_feasibility_cut(terms, rhs, CutSense::GreaterEq);
            continue;
        }

        std::cout << "  -> total expected recourse cost from the tree = " << recourse_cost << "\n";
        master.add_optimality_cut(0, recourse_cost, sol.x);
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

    // NOTE: previously this re-built and re-solved best_x's ENTIRE
    // scenario tree from scratch just to print it (a full extra round of
    // CPLEX work duplicating what the loop above already computed for
    // this exact x*). best_scenarios/best_recourse_cost were captured
    // above, inside the loop, at the moment best_x was last updated --
    // so printing now needs no re-solve at all.
    if (have_best) {
        print_final_solution(inst, best_x, best_recourse_cost, best_scenarios);
    }
    else {
        std::cout << "\nNo feasible x* was ever evaluated against the real subproblems -- nothing to print.\n";
    }

    return 0;
}
// deterministic_equivalent.cpp
// -----------------------------------------------------------------------
// See deterministic_equivalent.h for the model and design rationale.
// -----------------------------------------------------------------------
#include "../include/deterministic_equivalent.h"
#include "../include/constants.h"

#include <ilcplex/ilocplex.h>
#include <chrono>
#include <stdexcept>
#include <string>
#include <unordered_map>

ILOSTLBEGIN

namespace {

    // Per-level, precomputed once: the single active agent (or -1 if
    // none) and every agent active at a strictly later level -- shared by
    // every node at that level, exactly like Subproblem's own
    // current_agents_/later_agents_, just computed for the whole tree up
    // front instead of per-Subproblem.
    struct LevelPlan {
        int agent = -1;
        std::vector<int> later_agents;
    };

    std::vector<LevelPlan> build_level_plans(const ScenarioTree& tree) {
        const std::vector<LevelInfo>& levels = tree.levels();
        const int num_levels = static_cast<int>(levels.size());
        std::vector<LevelPlan> plans(num_levels);

        for (int L = 0; L < num_levels; ++L) {
            if (levels[L].agents.size() > 1) {
                throw std::logic_error("solve_deterministic_equivalent: level " + std::to_string(L)
                    + " (period " + std::to_string(levels[L].period) + ") has more than one active "
                    "agent -- this model, like Subproblem/MasterProblem/RelaxedSubproblem, assumes "
                    "exactly one agent per period.");
            }
            if (!levels[L].agents.empty()) {
                plans[L].agent = levels[L].agents[0];
            }
        }
        for (int L = 0; L < num_levels; ++L) {
            if (plans[L].agent == -1) continue;
            for (int M = L + 1; M < num_levels; ++M) {
                if (plans[M].agent != -1) {
                    plans[L].later_agents.push_back(plans[M].agent);
                }
            }
        }
        return plans;
    }

} // namespace

DeterministicEquivalentResult solve_deterministic_equivalent(
    const Instance& instance, const std::vector<std::vector<double>>& x,
    bool verbose, const std::string& export_lp_filename) {

    DeterministicEquivalentResult result;

    // --- revenue: plain sum a_ir x_ir, independent of CPLEX -------------
    for (int i = 0; i < instance.nN; ++i) {
        for (int r = 0; r < instance.nR; ++r) {
            if (x[i][r] > 0.5) {
                result.revenue += instance.a[i][r];
            }
        }
    }

    // --- Build the FULL scenario tree for this x ------------------------
    ScenarioTree tree(instance, x);
    tree.build_levels();
    tree.generate_all_scenarios();   // full enumeration -- see header's SCALE WARNING

    const std::vector<LevelPlan> plans = build_level_plans(tree);
    const std::vector<ScenarioNode>& nodes = tree.nodes();
    const std::vector<LevelInfo>& levels = tree.levels();
    const int nH = instance.nH;
    const int num_nodes = static_cast<int>(nodes.size());
    result.num_nodes = num_nodes;

    IloEnv env;
    try {
        IloModel model(env);

        // w[node_index][target_agent][job]
        std::unordered_map<int, std::unordered_map<int, std::unordered_map<int, IloBoolVar>>> w;

        bool structurally_infeasible = false;
        int num_vars = 0;

        // --- Variables + eligibility, per node ---------------------------
        for (int n = 0; n < num_nodes; ++n) {
            const ScenarioNode& node = nodes[n];
            const LevelPlan& plan = plans[node.level_index];
            if (plan.agent == -1) continue;   // no active agent at this level -- nothing to decide

            const std::vector<int>& node_jobs = levels[node.level_index].jobs;
            if (node_jobs.empty() || plan.later_agents.empty()) {
                continue;   // no w variables possible here -- capacity still checked below
            }

            for (int j : plan.later_agents) {
                for (int r : node_jobs) {
                    IloBoolVar var(env, (std::string("w_n") + std::to_string(n) + "_"
                        + std::to_string(j) + "_" + std::to_string(r)).c_str());
                    w[n][j][r] = var;
                    ++num_vars;
                }
            }

            // eligibility: sum_j w_n[j][r] <= gamma_r (node.gamma is
            // positionally aligned with node_jobs)
            for (std::size_t k = 0; k < node_jobs.size(); ++k) {
                const int r = node_jobs[k];
                IloExpr expr(env);
                for (int j : plan.later_agents) {
                    expr += w[n][j][r];
                }
                model.add(expr <= node.gamma[k]);
                expr.end();
            }
        }
        result.num_variables = num_vars;

        // --- Capacity, per node, per resource ----------------------------
        for (int n = 0; n < num_nodes; ++n) {
            const ScenarioNode& node = nodes[n];
            const LevelPlan& plan = plans[node.level_index];
            if (plan.agent == -1) continue;

            const int i = plan.agent;
            const std::vector<int>& node_jobs = levels[node.level_index].jobs;
            const std::vector<double>& xi_i = node.xi.at(i);

            for (int h = 0; h < nH; ++h) {
                const double baseline = instance.Q[i][h] - xi_i[h];

                IloExpr expr(env);
                bool has_terms = false;

                // outbound: this node's own w pushing jobs OUT of i
                if (!node_jobs.empty() && !plan.later_agents.empty()) {
                    for (int j : plan.later_agents) {
                        for (int r : node_jobs) {
                            expr -= instance.q[i][h][r] * w.at(n).at(j).at(r);
                            has_terms = true;
                        }
                    }
                }

                // inbound: every ancestor node's own w pushing jobs INTO i.
                // i is guaranteed to be among that ancestor's later_agents
                // (its level always precedes n's), so a variable exists for
                // every one of the ancestor's own jobs whenever that
                // ancestor's own job list is non-empty.
                int current = node.parent;
                while (current != -1) {
                    const ScenarioNode& ancestor = nodes[current];
                    const std::vector<int>& ancestor_jobs = levels[ancestor.level_index].jobs;
                    if (!ancestor_jobs.empty()) {
                        for (int r : ancestor_jobs) {
                            expr += instance.q[i][h][r] * w.at(current).at(i).at(r);
                            has_terms = true;
                        }
                    }
                    current = ancestor.parent;
                }

                if (has_terms) {
                    model.add(expr <= baseline);
                }
                else if (baseline < -EPS) {
                    // No w-term could ever appear in this row (no outbound
                    // possible, no ancestor could ever push into i) -- a
                    // plain numeric fact, not a variable-less row for
                    // CPLEX. Mirrors Subproblem's/RelaxedSubproblem's own
                    // degenerate-row handling.
                    structurally_infeasible = true;
                }
                expr.end();
            }
        }

        // --- Objective: sum_n rho_n * sum_{j,r} c[i][j][r] * w_n[j][r] ----
        IloExpr obj(env);
        for (int n = 0; n < num_nodes; ++n) {
            const ScenarioNode& node = nodes[n];
            const LevelPlan& plan = plans[node.level_index];
            if (plan.agent == -1) continue;

            const int i = plan.agent;
            const std::vector<int>& node_jobs = levels[node.level_index].jobs;
            if (node_jobs.empty() || plan.later_agents.empty()) continue;

            const double rho_n = tree.path_probability(n);
            for (int j : plan.later_agents) {
                for (int r : node_jobs) {
                    obj += rho_n * instance.c[i][j][r] * w.at(n).at(j).at(r);
                }
            }
        }
        IloObjective objective = IloMinimize(env, obj);
        model.add(objective);
        obj.end();

        if (structurally_infeasible) {
            result.feasible = false;
        }
        else if (num_vars == 0) {
            // Nothing for CPLEX to decide: every node either has no jobs
            // of its own or nowhere later to push them, and no degenerate
            // row was ever violated. Trivially feasible at zero recourse.
            result.feasible = true;
            result.recourse_cost = 0.0;
            result.objective_value = result.revenue;
        }
        else {
            IloCplex cplex(model);
            if (!verbose) {
                cplex.setOut(env.getNullStream());
            }
            if (!export_lp_filename.empty()) {
                cplex.exportModel(export_lp_filename.c_str());
            }

            const auto solve_start = std::chrono::steady_clock::now();
            const bool ok = cplex.solve();
            const auto solve_end = std::chrono::steady_clock::now();
            result.solve_time_sec = std::chrono::duration<double>(solve_end - solve_start).count();

            result.feasible = ok;
            if (ok) {
                result.recourse_cost = cplex.getObjValue();
                result.objective_value = result.revenue - result.recourse_cost;
            }
        }
    }
    catch (...) {
        env.end();
        throw;
    }

    env.end();
    return result;
}
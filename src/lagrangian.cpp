// lagrangian.cpp -- see lagrangian.h
#include "../include/lagrangian.h"
#include "../include/constants.h"

#include <ilcplex/ilocplex.h>
#include <algorithm>
#include <functional>
#include <utility>
#include <vector>

ILOSTLBEGIN

namespace lagrangian {

    namespace {
        struct Row {
            int agent;
            int h;
            IloRange range;
        };
    }

    Result solve_dual(const Instance& inst, const Model& model) {
        const int nN = inst.nN, nR = inst.nR, nH = inst.nH;

        Result res;
        res.lambda.assign(nN, std::vector<double>(nH, 0.0));
        res.best_gain.assign(nN, std::vector<double>(nR, 0.0));

        // targets[i] = j != i, j active, t_j >= t_i (same rule as RelaxedSubproblem / Subproblem)
        std::vector<std::vector<int>> targets(nN);
        for (int i : model.agents)
            for (int j : model.agents)
                if (j != i && inst.t[j] >= inst.t[i]) targets[i].push_back(j);

        std::vector<Row> rows;
        bool infeasible = false;

        IloEnv env;
        try {
            IloModel mdl(env);
            std::vector<std::vector<std::pair<IloNumVar, double>>> by_row(static_cast<std::size_t>(nN) * nH);

            IloExpr obj(env);
            for (int i : model.agents) {
                if (targets[i].empty()) continue;
                for (int r : model.movable[i]) {
                    IloExpr elig(env);
                    for (int j : targets[i]) {
                        IloNumVar w(env, 0.0, 1.0);
                        obj += static_cast<double>(inst.c[i][j][r]) * w;
                        elig += w;
                        //mdl.add(w <= 1.0);
                        for (int h = 0; h < nH; ++h) {
                            by_row[static_cast<std::size_t>(i) * nH + h].emplace_back(w, -static_cast<double>(inst.q[i][h][r]));  // outbound
                            by_row[static_cast<std::size_t>(j) * nH + h].emplace_back(w, static_cast<double>(inst.q[j][h][r]));   // inbound
                        }
                    }
                    mdl.add(elig <= 1.0);
                    elig.end();
                }
            }
            mdl.add(IloMinimize(env, obj));
            obj.end();

            for (int i : model.agents) {
                for (int h = 0; h < nH; ++h) {
                    const auto& terms = by_row[static_cast<std::size_t>(i) * nH + h];
                    const double rhs = static_cast<double>(inst.Q[i][h]) - model.base_load[i][h];
                    if (terms.empty()) {
                        if (rhs < -EPS) infeasible = true;   // nothing can fix this row
                        continue;
                    }
                    IloExpr e(env);
                    for (const auto& [var, coef] : terms) e += coef * var;
                    IloRange rg(env, -IloInfinity, e, rhs);
                    e.end();
                    mdl.add(rg);
                    rows.push_back({ i, h, rg });
                }
            }

            if (!infeasible) {
                if (rows.empty()) {
                    res.feasible = true;   // nothing to dualize -> trivial cut
                }
                else {
                    IloCplex cplex(mdl);
                    cplex.setOut(env.getNullStream());
                    cplex.setWarning(env.getNullStream());
                    cplex.setParam(IloCplex::Param::Threads, 1);
                    if (cplex.solve() && cplex.getStatus() == IloAlgorithm::Optimal) {
                        res.feasible = true;
                        res.lp_value = cplex.getObjValue();
                        for (const Row& row : rows) {
                            // min problem, "<=" row -> CPLEX dual <= 0; lambda = -dual >= 0
                            const double lam = -cplex.getDual(row.range);
                            if (lam > 1e-9) {
                                res.lambda[row.agent][row.h] = lam;
                                res.any_positive = true;
                            }
                        }
                    }
                }
            }
        }
        catch (IloException&) {
            res.feasible = false;
            res.any_positive = false;
            res.lambda.assign(nN, std::vector<double>(nH, 0.0));
        }
        env.end();

        if (!res.feasible) return res;

        // best_gain[i][r] for every active agent and every job (a master cut needs all of them).
        for (int i : model.agents) {
            for (int r = 0; r < nR; ++r) {
                double own = 0.0;
                for (int h = 0; h < nH; ++h) own += inst.q[i][h][r] * res.lambda[i][h];
                double best = 0.0;
                for (int j : targets[i]) {
                    double rc = static_cast<double>(inst.c[i][j][r]) - own;
                    for (int h = 0; h < nH; ++h) rc += inst.q[j][h][r] * res.lambda[j][h];
                    if (rc < best) best = rc;
                }
                res.best_gain[i][r] = best;
            }
        }

        double dv = 0.0;
        for (int i : model.agents) {
            for (int h = 0; h < nH; ++h)
                dv += res.lambda[i][h] * (model.base_load[i][h] - inst.Q[i][h]);
            for (int r : model.movable[i]) dv += res.best_gain[i][r];
        }
        res.dual_value = dv;
        return res;
    }

    std::vector<Event> cost_events(const Instance& inst, const std::vector<int>& owner,
        const std::vector<std::vector<double>>& fixed_load, const std::vector<int>& unknown_jobs) {

        const int U = static_cast<int>(unknown_jobs.size());
        const int nN = inst.nN, nH = inst.nH;

        // Group the unknown jobs by owner so that an agent's overassignment is decided early.
        std::vector<int> order(U);
        for (int u = 0; u < U; ++u) order[u] = u;
        std::stable_sort(order.begin(), order.end(),
            [&](int a, int b) { return owner[unknown_jobs[a]] < owner[unknown_jobs[b]]; });

        std::vector<std::vector<double>> load_min = fixed_load;   // fixed load + jobs fixed to 1
        std::vector<std::vector<double>> load_max = fixed_load;   // ... + every job not fixed to 0
        for (int u = 0; u < U; ++u) {
            const int r = unknown_jobs[u], o = owner[r];
            for (int h = 0; h < nH; ++h) load_max[o][h] += inst.q[o][h][r];
        }
        auto over = [&](const std::vector<std::vector<double>>& load) {
            for (int i = 0; i < nN; ++i)
                for (int h = 0; h < nH; ++h)
                    if (load[i][h] > inst.Q[i][h] + EPS) return true;
            return false;
            };

        std::vector<Event> result;
        std::vector<int> g(U, 0);
        std::function<void(int, double)> dfs = [&](int pos, double prob) {
            if (over(load_min)) {                      // costly whatever the remaining jobs do
                result.push_back({ g, prob });
                return;
            }
            if (pos == U || !over(load_max)) return;   // nobody can be over-assigned below: zero cost
            const int u = order[pos], r = unknown_jobs[u], o = owner[r];
            const double p = inst.p[r];
            if (p > 0.0) {                             // job r materializes
                g[u] = 1;
                for (int h = 0; h < nH; ++h) load_min[o][h] += inst.q[o][h][r];
                dfs(pos + 1, prob * p);
                for (int h = 0; h < nH; ++h) load_min[o][h] -= inst.q[o][h][r];
                g[u] = 0;
            }
            if (p < 1.0) {                             // job r does not materialize
                for (int h = 0; h < nH; ++h) load_max[o][h] -= inst.q[o][h][r];
                dfs(pos + 1, prob * (1.0 - p));
                for (int h = 0; h < nH; ++h) load_max[o][h] += inst.q[o][h][r];
            }
            };
        dfs(0, 1.0);
        return result;
    }

} // namespace lagrangian

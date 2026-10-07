// lagrangian.cpp -- see lagrangian.h
#include "../include/lagrangian.h"
#include "../include/constants.h"

#include <ilcplex/ilocplex.h>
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

} // namespace lagrangian

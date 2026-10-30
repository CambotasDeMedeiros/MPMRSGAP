// mrgap.cpp
// -----------------------------------------------------------------------
// See mrgap.h for the model description and why this exists.
// -----------------------------------------------------------------------
#include "../include/mrgap.h"
#include "../include/constants.h"

#include <ilcplex/ilocplex.h>
#include <stdexcept>
#include <string>

ILOSTLBEGIN

std::vector<std::vector<double>> solve_mrgap(const Instance& instance, bool verbose) {
    const int nN = instance.nN;
    const int nR = instance.nR;
    const int nH = instance.nH;

    IloEnv env;
    std::vector<std::vector<double>> x_out;

    try {
        IloModel model(env);

        // ---- Decision variables x_ir ------------------------------------
        IloArray<IloBoolVarArray> x(env, nN);
        for (int i = 0; i < nN; ++i) {
            x[i] = IloBoolVarArray(env, nR);
            for (int r = 0; r < nR; ++r) {
                x[i][r] = IloBoolVar(env,
                    (std::string("x_") + std::to_string(i) + "_" + std::to_string(r)).c_str());
            }
        }

        // ---- Objective: max sum_ir a_ir x_ir -----------------------------
        IloExpr obj(env);
        for (int i = 0; i < nN; ++i) {
            for (int r = 0; r < nR; ++r) {
                obj += instance.a[i][r] * x[i][r];
            }
        }
        if (bool_penalty_for_no_materialization) {
            for (int i = 0; i < instance.nN; ++i) {
                for (int r = 0; r < instance.nR; ++r) {
                    obj += -instance.a[i][r] * x[i][r] * value_penalty_for_no_materialization * (1 - instance.p[r]);
                }
            }
        }
        model.add(IloMaximize(env, obj));
        obj.end();

        // ---- Constraint (1): sum_i x_ir = 1, for all r -------------------
        for (int r = 0; r < nR; ++r) {
            IloExpr expr(env);
            for (int i = 0; i < nN; ++i) {
                expr += x[i][r];
            }
            model.add(expr == 1);
            expr.end();
        }

        // ---- Constraint (2): sum_r q_ir^h x_ir <= Q_i^h, EVERY agent -----
        // Unlike MasterProblem::build() (which only constrains the
        // last-period agent(s), leaving earlier agents' capacity to the
        // scenario-tree/recourse machinery), the MRGAP treats every job as
        // materializing with certainty, so every agent's own capacity is
        // enforced directly here.
        for (int i = 0; i < nN; ++i) {
            for (int h = 0; h < nH; ++h) {
                IloExpr expr(env);
                for (int r = 0; r < nR; ++r) {
                    expr += instance.q[i][h][r] * x[i][r];
                }
                model.add(expr <= instance.Q[i][h]);
                expr.end();
            }
        }

        IloCplex cplex(model);
        cplex.extract(model);
        cplex.setParam(IloCplex::Param::Advance, 0);
        cplex.setParam(IloCplex::Param::Threads, master_threads);
        cplex.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, cplex_mip_gap);
        cplex.setParam(IloCplex::Param::MIP::Tolerances::AbsMIPGap, cplex_mip_gap);
        cplex.setParam(IloCplex::Param::MIP::Tolerances::Integrality, EPS);
        if (!verbose) {
            cplex.setOut(env.getNullStream());
        }


        if (!cplex.solve()) {
            throw std::runtime_error(
                "solve_mrgap: MRGAP is infeasible (no full assignment satisfies every "
                "agent's deterministic capacity simultaneously).");
        }

        x_out.assign(nN, std::vector<double>(nR, 0.0));
        for (int i = 0; i < nN; ++i) {
            for (int r = 0; r < nR; ++r) {
                double v = cplex.getValue(x[i][r]);
                if (v < EPS) {
                    v = 0.0;
                }
                else if (v > 1.0 - EPS) {
                    v = 1.0;
                }
                x_out[i][r] = v;
            }
        }
    }
    catch (...) {
        env.end();
        throw;
    }

    env.end();
    return x_out;
}

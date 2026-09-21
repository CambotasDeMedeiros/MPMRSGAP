// relaxed_subproblem.cpp
// -----------------------------------------------------------------------
// See relaxed_subproblem.h for the model description and the reasoning
// behind rebuilding from scratch on every solve() call.
// -----------------------------------------------------------------------
#include "../include/relaxed_subproblem.h"

#include <iostream>
#include <stdexcept>

RelaxedSubproblem::RelaxedSubproblem(const Instance& instance)
    : instance_(instance),
    env_(),
    model_(env_),
    cplex_(env_),
    rho_([&instance]() {
    // Probability that EVERY job in the instance materializes --
    // fixed, independent of any master solution x (see header).
    double p = 1.0;
    for (int r = 0; r < instance.nR; ++r) {
        p *= instance.p[r];
    }
    return p;
        }()) {
    // "j is a valid reallocation target for i" is decided by AGENT INDEX
    // (j > i), not by period value -- see build()'s comment on later[].
    // That is only correct if agent indices are already in non-decreasing
    // order of starting period; check it once here so a violation is
    // caught loudly instead of silently producing a wrong model.
    for (int i = 1; i < instance_.nN; ++i) {
        if (instance_.t[i] < instance_.t[i - 1]) {
            std::cerr << "Warning: RelaxedSubproblem assumes agents are sorted by "
                "non-decreasing starting period (t), but agent " << i
                << " (t=" << instance_.t[i] << ") comes right after agent " << (i - 1)
                << " (t=" << instance_.t[i - 1] << "). Reallocation eligibility (j > i) "
                "will not match period order for this instance.\n";
            break;
        }
    }
}

RelaxedSubproblem::~RelaxedSubproblem() {
    env_.end();
}

void RelaxedSubproblem::set_verbose(bool verbose) {
    verbose_ = verbose;
    if (verbose_) {
        cplex_.setOut(env_.out());
    }
    else {
        cplex_.setOut(env_.getNullStream());
    }
}

void RelaxedSubproblem::reset_environment() {
    // Ending the old environment frees every Concert object (variables,
    // constraints, the model, the old cplex_) built against it in one
    // call -- necessary here since, unlike Subproblem/MasterProblem,
    // this class's variable SET itself changes on every solve() (it
    // depends on x_solution), so there is nothing to keep alive/update
    // incrementally between calls.
    env_.end();
    env_ = IloEnv();
    model_ = IloModel(env_);
    cplex_ = IloCplex(env_);

    w_.clear();
    has_variables_ = false;
    structurally_infeasible_ = false;

    // Re-apply the verbosity setting to the freshly-created cplex_.
    if (verbose_) {
        cplex_.setOut(env_.out());
    }
    else {
        cplex_.setOut(env_.getNullStream());
    }
}

void RelaxedSubproblem::build(const std::vector<std::vector<double>>& x_solution) {
    const int nN = instance_.nN;
    const int nR = instance_.nR;
    const int nH = instance_.nH;

    // jobs_owned[i] = {r : x_solution[i][r] == 1}, and later[i] = every
    // agent j with INDEX j > i -- the "all agents at once" generalization
    // of Subproblem's jobs_ / later_agents_ (which assumed one agent per
    // level and one later agent per later level).
    //
    // NOTE: eligibility is decided by AGENT INDEX (j > i), not by period
    // value (instance_.t). This matters the moment two agents share the
    // same period: comparing periods directly would make neither
    // "later" than the other, silently dropping every w_i,j,r variable
    // between them even though job r (owned by i) should still be
    // eligible to move to j whenever j > i. Index comparison is only
    // correct under the assumption -- checked once in the constructor --
    // that agents are already sorted by non-decreasing starting period.
    std::vector<std::vector<int>> jobs_owned(nN);
    for (int i = 0; i < nN; ++i) {
        for (int r = 0; r < nR; ++r) {
            if (x_solution[i][r] > 0.5) {
                jobs_owned[i].push_back(r);
            }
        }
    }

    std::vector<std::vector<int>> later(nN);
    for (int i = 0; i < nN; ++i) {
        for (int j = i + 1; j < nN; ++j) {
            later[i].push_back(j);
        }
    }

    // --- Decision variables: w[i][j][r], i any agent, r in jobs_owned[i],
    //     j in later[i] --------------------------------------------------
    for (int i = 0; i < nN; ++i) {
        if (later[i].empty() || jobs_owned[i].empty()) {
            continue;
        }
        for (int j : later[i]) {
            for (int r : jobs_owned[i]) {
                IloBoolVar var(env_, (std::string("w_") + std::to_string(i) + "_"
                    + std::to_string(j) + "_" + std::to_string(r)).c_str());
                w_[i][j][r] = var;
            }
        }
    }

    // --- (1) Eligibility: sum_{j in later[i]} w[i][j][r] <= 1, for r in jobs_owned[i] ---
    // (gamma_r = 1 and x_ir = 1 in this scenario, so Subproblem's own
    // "<= gamma_r * x_ir" collapses to "<= 1"). Skipped for an i with no
    // later agent at all -- same reasoning as Subproblem's
    // capacity_is_degenerate_: the row would have zero w-terms, making
    // it "0 <= 1", trivially true and not worth handing to CPLEX.
    for (int i = 0; i < nN; ++i) {
        if (later[i].empty()) {
            continue;
        }
        for (int r : jobs_owned[i]) {
            IloExpr expr(env_);
            for (int j : later[i]) {
                expr += w_[i][j][r];
            }
            model_.add(expr <= 1.0);
            expr.end();
        }
    }

    // --- (2) Capacity, for every agent i, resource h ---------------------
    for (int i = 0; i < nN; ++i) {
        for (int h = 0; h < nH; ++h) {
            double usage = 0.0;
            for (int r : jobs_owned[i]) {
                usage += instance_.q[i][h][r];
            }
            const double rhs = instance_.Q[i][h] - usage;

            IloExpr expr(env_);
            bool has_terms = false;

            // outbound: this agent pushing its own jobs to a later agent
            if (!later[i].empty() && !jobs_owned[i].empty()) {
                for (int j : later[i]) {
                    for (int r : jobs_owned[i]) {
                        expr -= instance_.q[i][h][r] * w_[i][j][r];
                        has_terms = true;
                    }
                }
            }

            // inbound: some earlier agent k (index k < i) pushing ITS
            // jobs into i
            for (int k = 0; k < i; ++k) {
                if (jobs_owned[k].empty()) {
                    continue;
                }
                for (int r : jobs_owned[k]) {
                    expr += instance_.q[i][h][r] * w_[k][i][r];
                    has_terms = true;
                }
            }

            if (has_terms) {
                model_.add(expr <= rhs);
            }
            else {
                // No w-term could ever appear in this row (i has no
                // later agent to push to, and no earlier agent could
                // ever push into it) -- a plain numeric fact, not a
                // variable-less row for CPLEX. Mirrors Subproblem's
                // capacity_is_degenerate_ handling.
                if (rhs < -EPS) {
                    structurally_infeasible_ = true;
                }
            }
            expr.end();
        }
    }

    // --- Objective: min sum_{i,j,r} c[i][j][r] * w[i][j][r] --------------
    IloExpr obj(env_);
    for (int i = 0; i < nN; ++i) {
        if (later[i].empty() || jobs_owned[i].empty()) {
            continue;
        }
        for (int j : later[i]) {
            for (int r : jobs_owned[i]) {
                obj += instance_.c[i][j][r] * w_[i][j][r];
            }
        }
    }
    IloObjective objective = IloMinimize(env_, obj);
    model_.add(objective);
    obj.end();

    // has_variables_: is there anything at all for CPLEX to decide? A
    // w_ entry requires some i with both a later agent AND an owned job.
    has_variables_ = false;
    for (int i = 0; i < nN && !has_variables_; ++i) {
        if (!later[i].empty() && !jobs_owned[i].empty()) {
            has_variables_ = true;
        }
    }

    if (has_variables_) {
        cplex_.extract(model_);
        //cplex_.setWarning(cplex_.getEnv().getNullStream());
        cplex_.setParam(IloCplex::Param::Advance, 0);
    }
}

double RelaxedSubproblem::solve(const std::vector<std::vector<double>>& x_solution) {
    reset_environment();
    build(x_solution);

	//std::cout << "RelaxedSubproblem::solve() solving...\n";

    const int nN = instance_.nN;
    const int nR = instance_.nR;

    if (!has_variables_) {
        // Nothing for CPLEX to decide: no agent has both a later agent
        // to push to and a job of its own to push. The only way this
        // scenario can still be infeasible is a fixed (non-decision)
        // capacity violation caught directly in build().
        last_feasible_ = !structurally_infeasible_;
        last_objective_value_ = 0.0;
    }
    else {
        bool ok = cplex_.solve();
        last_feasible_ = ok;
        last_objective_value_ = ok ? cplex_.getObjValue() : 0.0;
    }

    last_solution_.feasible = last_feasible_;
    last_solution_.objective_value = last_objective_value_;
    if (last_feasible_) {
        if (has_variables_) {
            extract_solution();
        }
        else {
            // Feasible with no real decision variable at all -- every w
            // is trivially 0 (nothing needed reallocating).
            last_solution_.w.assign(nN,
                std::vector<std::vector<double>>(nN, std::vector<double>(nR, 0.0)));
        }
    }
    else {
        last_solution_.w.clear();
    }

    //Printing solution for debugging
    //std::cout << "W\n";
	//for (int i = 0; i < nN; ++i) {
	//	for (int j = 0; j < nN; ++j) {
	//		for (int r = 0; r < nR; ++r) {
	//			if (last_solution_.w[i][j][r] > 0.5) {
	//				std::cout << "w[" << i << "][" << j << "][" << r << "] = "
	//					<< last_solution_.w[i][j][r] << "\n";
	//			}
	//		}
	//	}
	//}

    solved_at_least_once_ = true;

    if (!last_feasible_) {
        return -std::numeric_limits<double>::infinity();
    }
    return rho_ * last_objective_value_;
}

void RelaxedSubproblem::extract_solution() {
    const int nN = instance_.nN;
    const int nR = instance_.nR;

    last_solution_.w.assign(nN,
        std::vector<std::vector<double>>(nN, std::vector<double>(nR, 0.0)));

    for (const auto& [i, row] : w_) {
        for (const auto& [j, col] : row) {
            for (const auto& [r, var] : col) {
                double value = cplex_.getValue(var);
                if (value < EPS) {
                    value = 0.0;
                }
                else if (value > 1.0 - EPS) {
                    value = 1.0;
                }
                last_solution_.w[i][j][r] = value;
            }
        }
    }
}

const RelaxedSubproblemSolution& RelaxedSubproblem::get_solution() const {
    if (!solved_at_least_once_) {
        throw std::logic_error("RelaxedSubproblem::get_solution() called before solve().");
    }
    return last_solution_;
}

bool RelaxedSubproblem::last_feasible() const {
    if (!solved_at_least_once_) {
        throw std::logic_error("RelaxedSubproblem::last_feasible() called before solve().");
    }
    return last_feasible_;
}

double RelaxedSubproblem::last_objective_value() const {
    if (!solved_at_least_once_) {
        throw std::logic_error("RelaxedSubproblem::last_objective_value() called before solve().");
    }
    if (!last_feasible_) {
        throw std::logic_error("RelaxedSubproblem::last_objective_value() called with no feasible solution available.");
    }
    return last_objective_value_;
}

void RelaxedSubproblem::export_model(const std::string& filename) {
    if (!solved_at_least_once_) {
        throw std::logic_error("RelaxedSubproblem::export_model called before solve().");
    }
    if (!has_variables_) {
        return;   // nothing was extracted for the most recent build -- see build()
    }
    cplex_.exportModel(filename.c_str());
}
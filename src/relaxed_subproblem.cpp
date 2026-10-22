// relaxed_subproblem.cpp
// -----------------------------------------------------------------------
// See relaxed_subproblem.h for the model description (now generalized:
// period-based, bidirectional-within-a-period eligibility) and the
// reasoning behind rebuilding from scratch on every solve() call.
// -----------------------------------------------------------------------
#include "../include/relaxed_subproblem.h"
#include "../include/lagrangian.h"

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
    // No constructor-time index/order check is needed any more:
    // eligibility below is decided purely by comparing each agent's
    // OWN starting period value (instance_.t), never by agent index, so
    // there is nothing for an out-of-order instance to silently break.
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

    // jobs_owned[i] = {r : x_solution[i][r] == 1}.
    std::vector<std::vector<int>> jobs_owned(nN);
    for (int i = 0; i < nN; ++i) {
        for (int r = 0; r < nR; ++r) {
            if (x_solution[i][r] > 0.5) {
                jobs_owned[i].push_back(r);
            }
        }
    }

    // later[i] = valid reassignment TARGETS from agent i: every OTHER
    // agent j (j != i) with t_j >= t_i -- covers both same-period peers
    // (bidirectional trading, since t_j == t_i also satisfies t_j >= t_i
    // for BOTH i and j) and strictly-later-period agents
    // (one-directional: t_j > t_i does not imply t_i >= t_j). Purely
    // period-based; no agent index is ever compared.
    std::vector<std::vector<int>> later(nN);
    for (int i = 0; i < nN; ++i) {
        for (int j = 0; j < nN; ++j) {
            if (j != i && instance_.t[j] >= instance_.t[i]) {
                later[i].push_back(j);
            }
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

            // outbound: this agent pushing its own jobs to a valid target
            if (!later[i].empty() && !jobs_owned[i].empty()) {
                for (int j : later[i]) {
                    for (int r : jobs_owned[i]) {
                        expr -= instance_.q[i][h][r] * w_[i][j][r];
                        has_terms = true;
                    }
                }
            }

            // inbound: any OTHER agent k for which i is a valid target
            // (t_i >= t_k, k != i) pushing ITS jobs into i -- this now
            // includes same-period peers as well as strictly earlier
            // agents, replacing the old "k < i" index-based loop.
            for (int k = 0; k < nN; ++k) {
                if (k == i || jobs_owned[k].empty()) continue;
                if (instance_.t[i] < instance_.t[k]) continue;   // i is not a valid target of k
                for (int r : jobs_owned[k]) {
                    expr += instance_.q[i][h][r] * w_[k][i][r];
                    has_terms = true;
                }
            }

            if (has_terms) {
                model_.add(expr <= rhs);
            }
            else {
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
    // w_ entry requires some i with both a valid target AND an owned job.
    has_variables_ = false;
    for (int i = 0; i < nN && !has_variables_; ++i) {
        if (!later[i].empty() && !jobs_owned[i].empty()) {
            has_variables_ = true;
        }
    }

    if (has_variables_) {
        cplex_.extract(model_);
        cplex_.setParam(IloCplex::Param::Advance, 0);
        cplex_.setParam(IloCplex::Param::Threads, n_threads);
        cplex_.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, cplex_mip_gap);
        cplex_.setParam(IloCplex::Param::MIP::Tolerances::AbsMIPGap, cplex_mip_gap);
        cplex_.setParam(IloCplex::Param::MIP::Tolerances::Integrality, EPS);
    }
}

double RelaxedSubproblem::solve(const std::vector<std::vector<double>>& x_solution) {
    reset_environment();
    build(x_solution);

    const int nN = instance_.nN;
    const int nR = instance_.nR;

    if (!has_variables_) {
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
            last_solution_.w.assign(nN,
                std::vector<std::vector<double>>(nN, std::vector<double>(nR, 0.0)));
        }
    }
    else {
        last_solution_.w.clear();
    }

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

bool RelaxedSubproblem::compute_lagrangian_cut(const std::vector<std::vector<double>>& x_solution,
    LagrangianMasterCut& out) const {
    out = LagrangianMasterCut();
    const int nN = instance_.nN;
    const int nR = instance_.nR;
    const int nH = instance_.nH;

    lagrangian::Model m;
    m.movable.assign(nN, {});
    m.base_load.assign(nN, std::vector<double>(nH, 0.0));
    for (int i = 0; i < nN; ++i) {
        m.agents.push_back(i);
        for (int r = 0; r < nR; ++r) {
            if (x_solution[i][r] > 0.5) {
                m.movable[i].push_back(r);
                for (int h = 0; h < nH; ++h) m.base_load[i][h] += instance_.q[i][h][r];
            }
        }
    }

    const lagrangian::Result res = lagrangian::solve_dual(instance_, m);
    if (!res.feasible || !res.any_positive) {
        return false;
    }

    out.slope.assign(nN, std::vector<double>(nR, 0.0));
    double sum_lambda_Q = 0.0;
    for (int i = 0; i < nN; ++i) {
        for (int h = 0; h < nH; ++h) sum_lambda_Q += res.lambda[i][h] * instance_.Q[i][h];
        for (int r = 0; r < nR; ++r) {
            double coef = res.best_gain[i][r];
            for (int h = 0; h < nH; ++h) coef += res.lambda[i][h] * instance_.q[i][h][r];
            out.slope[i][r] = rho_ * coef;
        }
    }
    out.intercept = -rho_ * sum_lambda_Q - lagrangian_slack;
    out.valid = true;
    return true;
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

bool RelaxedSubproblem::compute_lagrangian_scenario_cut(const std::vector<std::vector<double>>& x,
    const std::vector<int>& gamma, LagrangianScenarioCut& out) const {
    out = LagrangianScenarioCut();
    const int nN = instance_.nN, nR = instance_.nR, nH = instance_.nH;

    lagrangian::Model m;
    m.movable.assign(nN, {});
    m.base_load.assign(nN, std::vector<double>(nH, 0.0));
    for (int i = 0; i < nN; ++i) {
        m.agents.push_back(i);
        for (int r = 0; r < nR; ++r)
            if (x[i][r] > 0.5 && gamma[r] == 1) {
                m.movable[i].push_back(r);
                for (int h = 0; h < nH; ++h) m.base_load[i][h] += instance_.q[i][h][r];
            }
    }
    const lagrangian::Result res = lagrangian::solve_dual(instance_, m);
    if (!res.feasible || !res.any_positive) return false;

    out.slope.assign(nN, std::vector<double>(nR, 0.0));
    double sum_lambda_Q = 0.0;
    for (int i = 0; i < nN; ++i) {
        for (int h = 0; h < nH; ++h) sum_lambda_Q += res.lambda[i][h] * instance_.Q[i][h];
        for (int r = 0; r < nR; ++r) {
            if (gamma[r] != 1) continue;                 // gamma_r x_ir = 0 -> no term
            double coef = res.best_gain[i][r];
            for (int h = 0; h < nH; ++h) coef += res.lambda[i][h] * instance_.q[i][h][r];
            out.slope[i][r] = coef;
        }
    }
    out.intercept = -sum_lambda_Q - lagrangian_slack;
    out.prob = 1.0;
    for (int r = 0; r < nR; ++r) out.prob *= gamma[r] ? instance_.p[r] : 1.0 - instance_.p[r];
    return true;
}
bool RelaxedSubproblem::compute_lagrangian_event_cuts(const std::vector<std::vector<double>>& x,
    const std::vector<int>& known_jobs, const std::vector<int>& known_gamma,
    std::vector<LagrangianEvent>& out) const {
    out.clear();
    const int nN = instance_.nN, nR = instance_.nR, nH = instance_.nH;

    std::vector<int> owner(nR, -1);
    for (int i = 0; i < nN; ++i)
        for (int r = 0; r < nR; ++r)
            if (x[i][r] > 0.5) owner[r] = i;

    std::vector<char> is_known(nR, 0);
    std::vector<std::vector<double>> fixed_load(nN, std::vector<double>(nH, 0.0));
    double known_prob = 1.0;
    for (int r : known_jobs) {
        is_known[r] = 1;
        known_prob *= known_gamma[r] ? instance_.p[r] : 1.0 - instance_.p[r];
        if (known_gamma[r] == 1 && owner[r] >= 0)
            for (int h = 0; h < nH; ++h) fixed_load[owner[r]][h] += instance_.q[owner[r]][h][r];
    }
    std::vector<int> unknown;
    for (int r = 0; r < nR; ++r) if (!is_known[r]) unknown.push_back(r);

    if (lagrangian_all_ones_only) {
        // Single "all-ones" event: every unknown job materializes.
        std::vector<int> gamma_full = known_gamma;
        double ev_prob = 1.0;
        for (int r : unknown) {
            gamma_full[r] = 1;
            ev_prob *= instance_.p[r];
        }
        LagrangianScenarioCut sc;
        if (compute_lagrangian_scenario_cut(x, gamma_full, sc)) {
            out.push_back({ std::move(sc.slope), sc.intercept, known_prob * ev_prob });
        }
    }
    else {
        for (const lagrangian::Event& ev : lagrangian::cost_events(instance_, owner, fixed_load, unknown)) {
            std::vector<int> gamma_full = known_gamma;
            for (std::size_t u = 0; u < unknown.size(); ++u) gamma_full[unknown[u]] = ev.gamma[u];   // free jobs = 0
            LagrangianScenarioCut sc;
            if (compute_lagrangian_scenario_cut(x, gamma_full, sc)) {
                out.push_back({ std::move(sc.slope), sc.intercept, known_prob * ev.prob });
            }
        }
    }
    return !out.empty();
}

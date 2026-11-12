// master_problem.cpp
// -----------------------------------------------------------------------
// See master_problem.h to see why this exists.
// -----------------------------------------------------------------------
#include "../include/master_problem.h"
#include "../include/lagrangian.h"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <functional>
#include <limits>
#include <algorithm>
#include <cmath>

namespace {
    // Min-cost subset of jobs covering need[h] for every h. +inf if no cover exists (exact).
    // Node limit hit -> returns 0.0 (a valid, trivial lower bound: no cut is generated).
    double min_cost_cover(const std::vector<double>& cost, const std::vector<std::vector<double>>& use,
        const std::vector<double>& need, long long node_limit) {
        const int n = static_cast<int>(cost.size());
        const int H = static_cast<int>(need.size());
        const double inf = std::numeric_limits<double>::infinity();
        std::vector<std::vector<double>> suf(n + 1, std::vector<double>(H, 0.0));
        for (int k = n - 1; k >= 0; --k)
            for (int h = 0; h < H; ++h) suf[k][h] = suf[k + 1][h] + use[k][h];
        for (int h = 0; h < H; ++h)
            if (suf[0][h] < need[h] - EPS) return inf;

        double best = inf;
        long long nodes = 0;
        bool limit = false;
        std::vector<double> cov(H, 0.0);
        std::function<void(int, double)> dfs = [&](int k, double cst) {
            if (limit) return;
            if (++nodes > node_limit) { limit = true; return; }
            bool done = true;
            for (int h = 0; h < H; ++h) if (cov[h] < need[h] - EPS) { done = false; break; }
            if (done) { best = std::min(best, cst); return; }
            if (k == n || cst >= best) return;
            for (int h = 0; h < H; ++h) if (cov[h] + suf[k][h] < need[h] - EPS) return;
            for (int h = 0; h < H; ++h) cov[h] += use[k][h];
            dfs(k + 1, cst + cost[k]);
            for (int h = 0; h < H; ++h) cov[h] -= use[k][h];
            dfs(k + 1, cst);
            };
        dfs(0, 0.0);
        return limit ? 0.0 : best;
    }
}

MasterProblem::MasterProblem(const Instance& instance)
    : instance_(instance),
    env_(),
    model_(env_),
    cplex_(env_),
    x_(env_),
    assignment_constraints_(env_),
    capacity_constraints_(env_),
    cuts_(env_) {}

MasterProblem::~MasterProblem() {
    // Frees every Concert object allocated against this environment
    // (variables, constraints, the model, ...) in one call.
    env_.end();
}

void MasterProblem::set_verbose(bool verbose) {
    if (verbose) {
        cplex_.setOut(env_.out());
    }
    else {
        cplex_.setOut(env_.getNullStream());
    }
}

void MasterProblem::build() {
    if (built_) {
        throw std::logic_error("MasterProblem::build() called more than once.");
    }

    const int nN = instance_.nN;
    const int nR = instance_.nR;
    const int nH = instance_.nH;
    const int nT = instance_.nT;

    // ---- Decision variables x_ir ------------------------------------
    x_ = IloArray<IloBoolVarArray>(env_, nN);
    for (int i = 0; i < nN; ++i) {
        x_[i] = IloBoolVarArray(env_);
        for (int r = 0; r < nR; ++r) {
            x_[i].add(IloBoolVar(env_, (std::string("x_") + std::to_string(i) + "_" + std::to_string(r)).c_str()));
        }
    }

    // ---- Recourse-cost variables theta_k -----------------------------
    // Created lazily, on demand, by get_or_create_theta() the first time
    // add_optimality_cut() is called for a given k -- see the class
    // comment in master_problem.h for why this can't be sized upfront.
    // theta_ starts empty here.

    // ---- Objective: max sum_ir a_ir x_ir (theta_k terms added later) ---
    IloExpr obj_expr(env_);
    for (int i = 0; i < nN; ++i) {
        for (int r = 0; r < nR; ++r) {
            obj_expr += instance_.a[i][r] * x_[i][r];
        }
    }
    if (bool_penalty_for_no_materialization) {
        for (int i = 0; i < instance_.nN; ++i) {
            for (int r = 0; r < instance_.nR; ++r) {
                obj_expr += -instance_.a[i][r] * x_[i][r] * value_penalty_for_no_materialization * (1 - instance_.p[r]);
            }
        }
    }
    objective_ = IloMaximize(env_, obj_expr);
    model_.add(objective_);
    obj_expr.end();

    // ---- Constraint (1): sum_i x_ir = 1, for all r ------------------
    assignment_constraints_ = IloRangeArray(env_, nR);
    for (int r = 0; r < nR; ++r) {
        IloExpr expr(env_);
        for (int i = 0; i < nN; ++i) {
            expr += x_[i][r];
        }
        assignment_constraints_[r] = IloRange(env_, 1.0, expr, 1.0,
            (std::string("assign_") + std::to_string(r)).c_str());
        expr.end();
    }
    model_.add(assignment_constraints_);

    // ---- Identify agent(s) active in the last period ----------------
    last_period_agents_.clear();
    for (int i = 0; i < nN; ++i) {
        if (instance_.t[i] == nT) {
            last_period_agents_.push_back(i);
        }
    }

    // ---- Constraint (2): sum_r q_ir^h x_ir <= Q_i^h ------------------
    // Added ONLY when there is EXACTLY ONE last-period agent -- see the
    // build() doc comment in master_problem.h for why more than one
    // last-period agent is now an intentionally supported configuration
    // that must NOT get this hard per-agent cap (they can trade jobs
    // among themselves; see Subproblem's generalized eligibility).
    if (last_period_agents_.empty()) {
        std::cerr << "Warning: no agent has t_i == nT; no capacity constraints were built.\n";
    }
    else if (last_period_agents_.size() == 1) {
        const int i = last_period_agents_[0];
        capacity_constraints_ = IloRangeArray(env_, nH);
        for (int h = 0; h < nH; ++h) {
            IloExpr expr(env_);
            for (int r = 0; r < nR; ++r) {
                expr += instance_.q[i][h][r] * x_[i][r];
            }
            capacity_constraints_[h] = IloRange(env_, -IloInfinity, expr, instance_.Q[i][h],
                (std::string("cap_") + std::to_string(i) + "_" + std::to_string(h)).c_str());
            expr.end();
        }
        model_.add(capacity_constraints_);
    }
    // else (more than one last-period agent): intentionally no hard
    // capacity constraint here -- see the doc comment above. Left to
    // Subproblem's own same-period reallocation, backed by
    // nlbbd_runner.cpp's cheap group-level pre-check.

    if (relaxed_in_master) {
        build_relaxed_model();
    }

    cplex_.extract(model_);
    cplex_.setParam(IloCplex::Param::Advance, 0);
    cplex_.setParam(IloCplex::Param::Threads, master_threads);
    cplex_.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, cplex_mip_gap);
    cplex_.setParam(IloCplex::Param::MIP::Tolerances::AbsMIPGap, cplex_mip_gap);
    cplex_.setParam(IloCplex::Param::MIP::Tolerances::Integrality, EPS);
    set_verbose(false);

    built_ = true;
}

void MasterProblem::add_mip_start(const std::vector<std::vector<double>>& x_solution) {
    if (!built_) {
        throw std::logic_error("MasterProblem::add_mip_start called before build().");
    }

    const int nN = instance_.nN;
    const int nR = instance_.nR;

    IloNumVarArray start_vars(env_);
    IloNumArray start_vals(env_);
    for (int i = 0; i < nN; ++i) {
        for (int r = 0; r < nR; ++r) {
            start_vars.add(x_[i][r]);
            start_vals.add(x_solution[i][r] > 0.5 ? 1.0 : 0.0);
        }
    }

    // IloCplex::addMIPStart registers this as a candidate incumbent for
    // the NEXT solve() -- it does not solve or validate it immediately.
    // If it happens to be infeasible for the master's own constraints
    // (assignment + last-period capacity + any cuts added so far),
    // CPLEX simply discards it and starts B&B from scratch instead; it
    // is not an error.
    cplex_.addMIPStart(start_vars, start_vals);

    start_vars.end();
    start_vals.end();

}

void MasterProblem::add_cut_impl(const std::vector<CutMasterTerm>& terms, double rhs, CutSense sense) {
    if (!built_) {
        throw std::logic_error("MasterProblem::add_cut called before build().");
    }

    IloExpr expr(env_);
    for (const CutMasterTerm& term : terms) {
        // Skip (near-)zero coefficients: they don't affect the
        // constraint but do cost CPLEX bookkeeping if included.
        if (std::abs(term.coeff) < EPS) {
            continue;
        }
        expr += term.coeff * x_[term.agent][term.job];
    }

    IloRange cut;
    switch (sense) {
    case CutSense::LessEq:
        cut = IloRange(env_, -IloInfinity, expr, rhs);
        break;
    case CutSense::GreaterEq:
        cut = IloRange(env_, rhs, expr, IloInfinity);
        break;
    case CutSense::Equal:
        cut = IloRange(env_, rhs, expr, rhs);
        break;
    }

    const std::string cut_name = "cut_" + std::to_string(num_cuts_);
    cut.setName(cut_name.c_str());

    expr.end();

    cuts_.add(cut);
    // Adding directly to the already-extracted model is an incremental
    // change: CPLEX does not rebuild the problem, it appends the row and
    // will warm-start the next solve() from the current basis/incumbent.
    model_.add(cut);

    ++num_cuts_;
}

void MasterProblem::add_feasibility_cut(const std::vector<CutMasterTerm>& terms, double rhs, CutSense sense) {
    add_cut_impl(terms, rhs, sense);

    CutMasterInfo info;
    info.type = CutType::Feasibility;
    cut_info_.push_back(std::move(info));
}

IloNumVar MasterProblem::get_or_create_theta(int k) {
    auto it = theta_.find(k);
    if (it != theta_.end()) {
        return it->second;
    }

    IloNumVar theta_k(env_, 0.0, IloInfinity, (std::string("theta_") + std::to_string(k)).c_str());
    theta_.emplace(k, theta_k);

    // Explicitly register the new variable with the model. This is an
    // incremental modification (no re-extraction of the whole model),
    // and makes the variable's presence unambiguous regardless of
    // whether setLinearCoef below would have auto-extracted it on its
    // own.
    model_.add(theta_k);

    // Fold theta_k into the already-extracted objective. setLinearCoef on
    // an extracted IloObjective is itself an incremental modification --
    // CPLEX does not rebuild the model, it just registers the new term
    // for the next solve().
    objective_.setLinearCoef(theta_k, -1.0);

    if (relaxed_link_created_) relaxed_link_.setLinearCoef(theta_k, 1.0);

    // The objective-bound constraint (if update_objective_bounds() has
    // already been called at least once) uses the SAME linear
    // expression as the objective, so it must pick up this new theta_k
    // too -- otherwise it would silently stop matching the objective the
    // moment a new subproblem/child index appears.
    if (objective_bound_created_) {
        objective_bound_.setLinearCoef(theta_k, -1.0);
    }

    for (auto& c : lagr_pool_) if (c.in_master) c.row.setLinearCoef(theta_k, c.scale);

    if (scenario_link_created_) scenario_link_.setLinearCoef(theta_k, 1.0);
    //if (overassign_link_created_) overassign_link_.setLinearCoef(theta_k, 1.0);
    for (auto& g : overassign_groups_) g.link.setLinearCoef(theta_k, 1.0);
    for (IloRange& link : event_links_) link.setLinearCoef(theta_k, 1.0);
    return theta_k;
}

void MasterProblem::add_optimality_cut(int k, double objective_value,
    const std::vector<std::vector<double>>& x_solution) {
    if (!built_) {
        throw std::logic_error("MasterProblem::add_optimality_cut called before build().");
    }

    const int nN = instance_.nN;
    const int nR = instance_.nR;
    const double Q = objective_value;
    const double M = Q + EPS;   // big-M coefficient, per the requested cut form

    IloNumVar theta_k = get_or_create_theta(k);

    // theta_k - (Q+EPS) * sum_{S1} x_ir  >=  Q - (Q+EPS) * n1
    // S1 = {(i,r): x*_ir = 1}, n1 = |S1| (== nR, thanks to the
    // assignment constraint). The textbook sum_{S0} x_ir term is
    // dropped -- see the header comment for why it's redundant given
    // sum_i x_ir = 1.
    IloExpr expr(env_);
    expr += theta_k;
    int n1 = 0;
    for (int i = 0; i < nN; ++i) {
        for (int r = 0; r < nR; ++r) {
            if (x_solution[i][r] > 0.5) {
                expr -= M * x_[i][r];
                ++n1;
            }
        }
    }
    const double rhs = Q - M * static_cast<double>(n1);

    IloRange cut(env_, rhs, expr, IloInfinity);
    expr.end();

    cuts_.add(cut);
    model_.add(cut);
    ++num_cuts_;

    CutMasterInfo info;
    info.type = CutType::Optimality;
    info.objective_value = Q;
    info.x_solution = x_solution;
    cut_info_.push_back(std::move(info));
}

bool MasterProblem::solve() {
    if (!built_) {
        throw std::logic_error("MasterProblem::solve() called before build().");
    }

    // Linear Problem
    //IloModel lpModel(env_);
    //lpModel.add(model_);
    //for (int i = 0; i < x_.getSize(); ++i) {
    //    lpModel.add(IloConversion(env_, x_[i], ILOFLOAT));
    //}
    //IloCplex lpCplex(lpModel);
    //lpCplex.setParam(IloCplex::Param::Advance, 0);
    //lpCplex.setParam(IloCplex::Param::Threads, n_threads);
    //lpCplex.setOut(env_.getNullStream());
    //bool lpok = lpCplex.solve();
    //if (lpok) {
    //    double upperBound = lpCplex.getObjValue();
    //    std::cout << "Master UB = " << upperBound << "\n";
    //}

    bool ok = cplex_.solve();
    last_solution_.feasible = ok;

    if (ok) {
        extract_solution();
        //std::cout << "Master Objective = " << last_solution_.objective_value << "\n";
    }
    else {
        last_solution_.objective_value = 0.0;
        last_solution_.x.clear();
        last_solution_.theta.clear();
    }

    return ok;
}

void MasterProblem::extract_solution() {
    const int nN = instance_.nN;
    const int nR = instance_.nR;

    last_solution_.objective_value = cplex_.getObjValue();
    last_solution_.x.assign(nN, std::vector<double>(nR));

    for (int i = 0; i < nN; ++i) {
        for (int r = 0; r < nR; ++r) {
            double value = cplex_.getValue(x_[i][r]);
            if (value < EPS) {
                value = 0.0;
            }
            else if (value > 1.0 - EPS) {
                value = 1.0;
            }
            last_solution_.x[i][r] = value;
        }
    }

    last_solution_.theta.clear();
    for (const auto& [k, theta_k] : theta_) {
        last_solution_.theta[k] = cplex_.getValue(theta_k);
    }
}

double MasterProblem::get_objective_value() const {
    if (!last_solution_.feasible) {
        throw std::logic_error("get_objective_value() called with no feasible solution available.");
    }
    return last_solution_.objective_value;
}

void MasterProblem::update_objective_bounds(double lb, double ub) {
    if (!built_) {
        throw std::logic_error("MasterProblem::update_objective_bounds called before build().");
    }

    if (!objective_bound_created_) {
        const int nN = instance_.nN;
        const int nR = instance_.nR;

        // Same linear expression as the objective (sum a_ir*x_ir -
        // sum_k theta_k), built independently here rather than sharing
        // the objective's own IloExpr handle -- kept in sync afterward
        // via get_or_create_theta() rather than by aliasing.
        IloExpr expr(env_);
        for (int i = 0; i < nN; ++i) {
            for (int r = 0; r < nR; ++r) {
                expr += instance_.a[i][r] * x_[i][r];
            }
        }
        for (const auto& [k, theta_k] : theta_) {
            expr -= theta_k;
        }

        if (bool_penalty_for_no_materialization) {
            for (int i = 0; i < nN; ++i) {
                for (int r = 0; r < nR; ++r) {
                    expr += -instance_.a[i][r] * x_[i][r] * value_penalty_for_no_materialization * (1 - instance_.p[r]);
                }
            }
        }

        objective_bound_ = IloRange(env_, lb, expr, ub, "objective_bounds");
        expr.end();

        model_.add(objective_bound_);
        objective_bound_created_ = true;
    }
    else {
        // Incremental modification: re-bounding an already-added
        // IloRange does not rebuild the model.
        objective_bound_.setBounds(lb, ub);
    }
}

void MasterProblem::export_model(const std::string& filename) {
    if (!built_) {
        throw std::logic_error("MasterProblem::export_model called before build().");
    }
    cplex_.exportModel(filename.c_str());
}

void MasterProblem::add_lagrangian_cut(const std::vector<std::vector<double>>& slope, double intercept) {
    if (!built_) throw std::logic_error("add_lagrangian_cut called before build().");
    const int nN = instance_.nN, nR = instance_.nR;

    // Per-job shift, valid because sum_i x_ir = 1: all coefficients become >= 0.
    std::vector<std::vector<double>> s = slope;
    double max_val = 0.0, mag = 0.0;
    for (int r = 0; r < nR; ++r) {
        double mn = std::numeric_limits<double>::infinity(), mx = -mn;
        for (int i = 0; i < nN; ++i) { mn = std::min(mn, slope[i][r]); mx = std::max(mx, slope[i][r]); }
        for (int i = 0; i < nN; ++i) s[i][r] -= mn;
        intercept += mn;
        max_val += (mx - mn);
        mag = std::max(mag, mx - mn);
    }
    mag = std::max(mag, std::abs(intercept));
    if (intercept + max_val <= EPS || mag <= 0.0) return;   // can never be positive: useless

    LagrangianPoolCut pc;
    for (int i = 0; i < nN; ++i)
        for (int r = 0; r < nR; ++r)
            if (s[i][r] > 0.0) pc.terms.push_back({ i, r, s[i][r] });
    pc.intercept = intercept;
    pc.scale = std::min(1.0 / mag, 1e6);
    lagr_pool_.push_back(std::move(pc));
}

int MasterProblem::separate_lagrangian_cuts(const std::vector<std::vector<double>>& x, double sum_theta) {
    if (theta_.empty()) get_or_create_theta(0);   // a cut needs at least one theta
    int added = 0;
    for (std::size_t p = 0; p < lagr_pool_.size(); ++p) {
        auto& c = lagr_pool_[p];
        if (c.in_master) continue;
        double v = c.intercept;
        for (const auto& t : c.terms) if (x[t.agent][t.job] > 0.5) v += t.coeff;
        if (v - sum_theta <= EPS) continue;       // not violated by the current solution

        IloExpr e(env_);
        for (const auto& [k, th] : theta_) e += c.scale * th;
        for (const auto& t : c.terms) e -= (c.scale * t.coeff) * x_[t.agent][t.job];
        c.row = IloRange(env_, c.scale * c.intercept, e, IloInfinity, ("lagr_" + std::to_string(p)).c_str());
        e.end();
        model_.add(c.row);
        c.in_master = true;
        ++num_cuts_;
        ++added;
    }
    return added;
}

void MasterProblem::purge_lagrangian_cuts() {
    for (auto& c : lagr_pool_) {
        if (!c.in_master) continue;
        if (cplex_.getSlack(c.row) > EPS * c.scale * 1e3 + EPS) {   // not binding at the last solution
            model_.remove(c.row);
            c.row.end();
            c.in_master = false;
        }
    }
}

void MasterProblem::add_lagrangian_scenario_cut(const std::vector<int>& gamma,
    const std::vector<std::vector<double>>& slope, double intercept, double prob) {
    if (!built_) throw std::logic_error("add_lagrangian_scenario_cut before build().");
    if (theta_.empty()) get_or_create_theta(0);

    if (!scenario_link_created_) {
        IloExpr l(env_);
        for (const auto& [k, th] : theta_) l += th;
        scenario_link_ = IloRange(env_, 0.0, l, IloInfinity, "scenario_link");
        l.end();
        model_.add(scenario_link_);
        scenario_link_created_ = true;
    }

    auto it = scenario_phi_.find(gamma);
    if (it == scenario_phi_.end()) {
        IloNumVar phi(env_, 0.0, IloInfinity);
        model_.add(phi);
        scenario_link_.setLinearCoef(phi, -prob);        // only once per distinct gamma
        it = scenario_phi_.emplace(gamma, phi).first;
    }

    IloExpr e(env_);
    e += it->second;
    for (int i = 0; i < instance_.nN; ++i)
        for (int r = 0; r < instance_.nR; ++r)
            if (slope[i][r] != 0.0) e -= slope[i][r] * x_[i][r];
    IloRange cut(env_, intercept, e, IloInfinity);
    e.end();
    model_.add(cut);
    ++num_cuts_;
}
void MasterProblem::add_lagrangian_event_cuts(const std::vector<LagrangianEvent>& events) {
    if (!built_) throw std::logic_error("add_lagrangian_event_cuts before build().");
    if (events.empty()) return;
    //if (events.size() == 1) {
    //    const auto& ev = events[0];
    //    std::vector<std::vector<double>> s = ev.slope;
    //    for (auto& row : s) for (double& v : row) v *= ev.prob;
    //    add_lagrangian_cut(s, ev.prob * ev.intercept);
    //    return;
    //}
    if (theta_.empty()) get_or_create_theta(0);

    IloExpr link(env_);
    for (const auto& [k, th] : theta_) link += th;

    for (const LagrangianEvent& ev : events) {
        IloNumVar phi(env_, 0.0, IloInfinity);
        model_.add(phi);
        link -= ev.prob * phi;

        IloExpr e(env_);
        e += phi;
        for (int i = 0; i < instance_.nN; ++i)
            for (int r = 0; r < instance_.nR; ++r)
                if (ev.slope[i][r] != 0.0) e -= ev.slope[i][r] * x_[i][r];
        IloRange cut(env_, ev.intercept, e, IloInfinity);
        e.end();
        model_.add(cut);
        ++num_cuts_;
    }

    IloRange row(env_, 0.0, link, IloInfinity, ("event_link_" + std::to_string(event_links_.size())).c_str());
    link.end();
    model_.add(row);
    event_links_.push_back(row);
}

// -----------------------------------------------------------------------
// Over-assignment cuts (see master_problem.h).
// -----------------------------------------------------------------------
//bool MasterProblem::add_overassign_penalty_cut(int agent, const std::vector<int>& jobs, double scaled_penalty) {
//    if (jobs.empty() || scaled_penalty <= 0.0) return false;
//    if (overassign_done_.count({ 0, agent, jobs })) return false;
//    overassign_done_.insert({ 0, agent, jobs });
//
//    if (!overassign_link_created_) {
//        if (theta_.empty()) get_or_create_theta(0);   // the link needs at least one theta
//        IloExpr l(env_);
//        for (const auto& [k, th] : theta_) l += th;
//        overassign_link_ = IloRange(env_, 0.0, l, IloInfinity, "overassign_link");
//        l.end();
//        model_.add(overassign_link_);
//        overassign_link_created_ = true;
//    }
//
//    auto pit = overassign_phi_.find(agent);
//    if (pit == overassign_phi_.end()) {
//        IloNumVar phi(env_, 0.0, IloInfinity, ("phi_over_" + std::to_string(agent)).c_str());
//        model_.add(phi);
//        overassign_link_.setLinearCoef(phi, -1.0);
//        pit = overassign_phi_.emplace(agent, phi).first;
//    }
//
//    // phi_i - P * sum_{r in I} x_ir  >=  P * (1 - |I|)   (relaxed by the usual slack)
//    IloExpr e(env_);
//    e += pit->second;
//    for (int r : jobs) e -= scaled_penalty * x_[agent][r];
//    IloRange cut(env_, scaled_penalty * (1.0 - static_cast<double>(jobs.size())) - lagrangian_slack, e, IloInfinity);
//    e.end();
//    model_.add(cut);
//    ++num_cuts_;
//    ++num_overassign_cuts_;
//    return true;
//}

bool MasterProblem::add_overassign_infeasibility_cut(int agent, const std::vector<int>& jobs) {
    if (jobs.empty()) return false;
    if (overassign_done_.count({ 1, agent, jobs })) return false;
    overassign_done_.insert({ 1, agent, jobs });

    std::vector<CutMasterTerm> terms;
    for (int r : jobs) terms.push_back({ agent, r, 1.0 });
    add_feasibility_cut(terms, static_cast<double>(jobs.size()) - 1.0, CutSense::LessEq);
    ++num_overassign_cuts_;
    return true;
}

//bool MasterProblem::add_overassignment_cuts(const std::vector<std::vector<double>>& x) {
//    if (!built_) throw std::logic_error("MasterProblem::add_overassignment_cuts called before build().");
//
//    const int nN = instance_.nN, nR = instance_.nR, nH = instance_.nH;
//    const double inf = std::numeric_limits<double>::infinity();
//
//    // Probability that every job materializes (the scenario the cuts are built on).
//    double rho = 1.0;
//    for (int r = 0; r < nR; ++r) rho *= instance_.p[r];
//    if (rho <= 0.0) return false;   // the all-ones scenario has probability 0: nothing can be concluded
//
//    bool cut_off = false;
//
//    for (int i = 0; i < nN; ++i) {
//        std::vector<int> owned;
//        for (int r = 0; r < nR; ++r) if (x[i][r] > 0.5) owned.push_back(r);
//        if (owned.empty()) continue;
//
//        // Quick exit: the agent already fits in every resource -> zero penalty.
//        bool exceeds = false;
//        for (int h = 0; h < nH && !exceeds; ++h) {
//            double load = 0.0;
//            for (int r : owned) load += instance_.q[i][h][r];
//            if (load > instance_.Q[i][h] + EPS) exceeds = true;
//        }
//        if (!exceeds) continue;
//
//        // Eligible targets of i (same rule as RelaxedSubproblem): j != i with t_j >= t_i.
//        std::vector<int> targets;
//        for (int j = 0; j < nN; ++j)
//            if (j != i && instance_.t[j] >= instance_.t[i]) targets.push_back(j);
//
//        std::vector<double> cmin(nR, inf);   // cheapest move of job r out of agent i (inf: no target)
//        for (int r : owned)
//            for (int j : targets) cmin[r] = std::min(cmin[r], static_cast<double>(instance_.c[i][j][r]));
//
//        // P_i(I): agent i is assigned exactly the jobs I (all materialize); inbound ignored.
//        auto penalty = [&](const std::vector<int>& I) -> double {
//            std::vector<double> need(nH, 0.0);
//            bool any = false;
//            for (int h = 0; h < nH; ++h) {
//                double load = 0.0;
//                for (int r : I) load += instance_.q[i][h][r];
//                need[h] = std::max(0.0, load - instance_.Q[i][h]);
//                if (need[h] > EPS) any = true;
//            }
//            if (!any) return 0.0;
//            std::vector<double> cost;
//            std::vector<std::vector<double>> use;
//            for (int r : I) {
//                if (std::isinf(cmin[r])) continue;   // not movable
//                cost.push_back(cmin[r]);
//                std::vector<double> u(nH);
//                for (int h = 0; h < nH; ++h) u[h] = instance_.q[i][h][r];
//                use.push_back(std::move(u));
//            }
//            return min_cost_cover(cost, use, need, master_cover_node_limit);
//            };
//
//        const double P = penalty(owned);
//        if (P <= 0.0) continue;
//
//        std::vector<int> minimal = owned;   // greedy: drop jobs while the status is preserved
//        if (std::isinf(P)) {
//            for (int r : owned) {
//                std::vector<int> trial;
//                for (int s : minimal) if (s != r) trial.push_back(s);
//                if (std::isinf(penalty(trial))) minimal = std::move(trial);
//            }
//            // Any NEW infeasibility cut is violated by the current x (it assigns all of `minimal` to i).
//            cut_off |= add_overassign_infeasibility_cut(i, minimal);
//            continue;
//        }
//
//        add_overassign_penalty_cut(i, owned, rho * P);
//        for (int r : owned) {
//            std::vector<int> trial;
//            for (int s : minimal) if (s != r) trial.push_back(s);
//            if (penalty(trial) > 0.0) minimal = std::move(trial);
//        }
//        if (minimal.size() < owned.size())
//            add_overassign_penalty_cut(i, minimal, rho * penalty(minimal));
//    }
//    return cut_off;
//}

MasterProblem::OverassignResult MasterProblem::add_overassignment_cuts(
    const std::vector<std::vector<double>>& x) {
    if (!built_) throw std::logic_error("MasterProblem::add_overassignment_cuts called before build().");
    OverassignResult out;

    const int nN = instance_.nN, nR = instance_.nR, nH = instance_.nH;
    const double inf = std::numeric_limits<double>::infinity();

    std::vector<int> owner(nR, -1);
    for (int i = 0; i < nN; ++i)
        for (int r = 0; r < nR; ++r)
            if (x[i][r] > 0.5) owner[r] = i;

    double sum_theta = 0.0;
    for (const auto& [k, v] : last_solution_.theta) sum_theta += v;

    struct Pending { int agent; std::vector<int> jobs; double prob; double P; };
    std::vector<Pending> pending;
    const std::vector<std::vector<double>> zero_load(nN, std::vector<double>(nH, 0.0));

    for (int i = 0; i < nN; ++i) {
        std::vector<int> owned;
        for (int r = 0; r < nR; ++r) if (owner[r] == i) owned.push_back(r);
        if (owned.empty()) continue;

        std::vector<int> targets;
        for (int j = 0; j < nN; ++j)
            if (j != i && instance_.t[j] >= instance_.t[i]) targets.push_back(j);

        std::vector<double> cmin(nR, inf);
        for (int r : owned)
            for (int j : targets)
                cmin[r] = std::min(cmin[r], static_cast<double>(instance_.c[i][j][r]));

        auto penalty = [&](const std::vector<int>& I) -> double {
            std::vector<double> need(nH, 0.0);
            bool any = false;
            for (int h = 0; h < nH; ++h) {
                double load = 0.0;
                for (int r : I) load += instance_.q[i][h][r];
                need[h] = std::max(0.0, load - instance_.Q[i][h]);
                if (need[h] > EPS) any = true;
            }
            if (!any) return 0.0;
            std::vector<double> cost;
            std::vector<std::vector<double>> use;
            for (int r : I) {
                if (std::isinf(cmin[r])) continue;
                cost.push_back(cmin[r]);
                std::vector<double> u(nH);
                for (int h = 0; h < nH; ++h) u[h] = instance_.q[i][h][r];
                use.push_back(std::move(u));
            }
            return min_cost_cover(cost, use, need, master_cover_node_limit);
            };

        // Disjoint events over agent i's own jobs. In an event, the jobs fixed to 1 (J)
        // already over-assign i; the others are free. Every J is a subset of owned.
        const std::vector<lagrangian::Event> events =
            lagrangian::cost_events(instance_, owner, zero_load, owned);

        for (const lagrangian::Event& ev : events) {
            std::vector<int> J;
            for (std::size_t u = 0; u < owned.size(); ++u)
                if (ev.gamma[u] == 1) J.push_back(owned[u]);
            if (J.empty()) continue;

            const double P = penalty(J);
            if (std::isinf(P)) {   // all of J on agent i is infeasible, and the event has prob > 0
                std::vector<int> minimal = J;
                for (int r : J) {
                    std::vector<int> trial;
                    for (int s : minimal) if (s != r) trial.push_back(s);
                    if (std::isinf(penalty(trial))) minimal = std::move(trial);
                }
                out.infeasibility_cut |= add_overassign_infeasibility_cut(i, minimal);
                continue;
            }
            if (P <= 0.0) continue;
            out.lower_bound += ev.prob * P;
            pending.push_back({ i, std::move(J), ev.prob, P });
        }
    }

    if (out.infeasibility_cut) return out;                                   // x is cut off; the caller re-solves
    if (pending.empty() || out.lower_bound <= sum_theta + EPS) return out;   // not violated at x
    if (overassign_live_.count(owner)) return out;                           // already in the model

    if (theta_.empty()) get_or_create_theta(0);

    OverassignGroup g;
    g.signature = owner;
    IloExpr link(env_);
    for (const auto& [k, th] : theta_) link += th;

    for (const Pending& p : pending) {
        IloNumVar phi(env_, 0.0, IloInfinity);
        model_.add(phi);
        g.phis.push_back(phi);
        link -= p.prob * phi;

        IloExpr e(env_);
        e += phi;
        for (int r : p.jobs) e -= p.P * x_[p.agent][r];
        IloRange row(env_, p.P * (1.0 - static_cast<double>(p.jobs.size())) - lagrangian_slack,
            e, IloInfinity);
        e.end();
        model_.add(row);
        g.rows.push_back(row);
        ++num_cuts_;
        ++num_overassign_cuts_;
    }
    g.link = IloRange(env_, 0.0, link, IloInfinity,
        ("overassign_link_" + std::to_string(num_overassign_cuts_)).c_str());
    link.end();
    model_.add(g.link);

    overassign_live_.insert(owner);
    overassign_groups_.push_back(std::move(g));
    out.penalty_added = true;
    return out;
}

void MasterProblem::purge_overassign_cuts() {
    for (std::size_t k = 0; k < overassign_groups_.size();) {
        OverassignGroup& g = overassign_groups_[k];
        if (cplex_.getSlack(g.link) > EPS) {   // exerts no pressure on theta at this solution
            model_.remove(g.link);  g.link.end();
            for (IloRange& r : g.rows) { model_.remove(r); r.end(); }
            for (IloNumVar& v : g.phis) { model_.remove(v); v.end(); }
            overassign_live_.erase(g.signature);
            overassign_groups_.erase(overassign_groups_.begin() + k);
        }
        else {
            ++k;
        }
    }
}

void MasterProblem::build_relaxed_model() {
    const int nN = instance_.nN;
    const int nR = instance_.nR;
    const int nH = instance_.nH;

    // rho = probability that every job materializes (independent of x)
    double rho = 1.0;
    for (int r = 0; r < nR; ++r) rho *= instance_.p[r];

    // targets[i] = j != i with t_j >= t_i (same rule as RelaxedSubproblem)
    std::vector<std::vector<int>> targets(nN);
    for (int i = 0; i < nN; ++i)
        for (int j = 0; j < nN; ++j)
            if (j != i && instance_.t[j] >= instance_.t[i]) targets[i].push_back(j);

    // ---- Variables w[i][j][r] (created only for valid targets) --------
    w_relaxed_ = IloArray<IloArray<IloBoolVarArray>>(env_, nN);
    for (int i = 0; i < nN; ++i) {
        w_relaxed_[i] = IloArray<IloBoolVarArray>(env_, nN);
        for (int j = 0; j < nN; ++j) {
            w_relaxed_[i][j] = IloBoolVarArray(env_);
            if (std::find(targets[i].begin(), targets[i].end(), j) == targets[i].end()) continue;
            for (int r = 0; r < nR; ++r) {
                w_relaxed_[i][j].add(IloBoolVar(env_,
                    ("wr_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(r)).c_str()));
            }
        }
    }
    auto has_w = [&](int i, int j) { return w_relaxed_[i][j].getSize() > 0; };

    // ---- (1) Eligibility: sum_j w_ijr <= x_ir -------------------------
    for (int i = 0; i < nN; ++i) {
        if (targets[i].empty()) continue;
        for (int r = 0; r < nR; ++r) {
            IloExpr e(env_);
            for (int j : targets[i]) e += w_relaxed_[i][j][r];
            e -= x_[i][r];
            model_.add(IloRange(env_, -IloInfinity, e, 0.0,
                ("relax_elig_" + std::to_string(i) + "_" + std::to_string(r)).c_str()));
            e.end();
        }
    }

    // ---- (2) Capacity: sum_r q x_ir + inbound(w) - outbound(w) <= Q_i^h
    for (int i = 0; i < nN; ++i) {
        for (int h = 0; h < nH; ++h) {
            IloExpr e(env_);
            for (int r = 0; r < nR; ++r) e += instance_.q[i][h][r] * x_[i][r];
            for (int j : targets[i])                       // outbound
                for (int r = 0; r < nR; ++r)
                    e -= instance_.q[i][h][r] * w_relaxed_[i][j][r];
            for (int k = 0; k < nN; ++k) {                 // inbound
                if (k == i || !has_w(k, i)) continue;
                for (int r = 0; r < nR; ++r)
                    e += instance_.q[i][h][r] * w_relaxed_[k][i][r];
            }
            model_.add(IloRange(env_, -IloInfinity, e, instance_.Q[i][h],
                ("relax_cap_" + std::to_string(i) + "_" + std::to_string(h)).c_str()));
            e.end();
        }
    }

    // ---- Link: sum_k theta_k >= rho * sum c_ijr w_ijr -----------------
    // Row is created first (without thetas); get_or_create_theta() adds
    // coefficient +1 for every theta, including theta_0 created below.
    IloExpr link(env_);
    for (int i = 0; i < nN; ++i)
        for (int j : targets[i])
            for (int r = 0; r < nR; ++r)
                link -= (rho * instance_.c[i][j][r]) * w_relaxed_[i][j][r];
    relaxed_link_ = IloRange(env_, 0.0, link, IloInfinity, "relaxed_link");
    link.end();
    model_.add(relaxed_link_);
    relaxed_link_created_ = true;

    // At least one theta must exist, otherwise the row would force w = 0.
    get_or_create_theta(0);
}
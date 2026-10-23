// master_problem.cpp
// -----------------------------------------------------------------------
// See master_problem.h to see why this exists.
// -----------------------------------------------------------------------
#include "../include/master_problem.h"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <cmath>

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

    // The objective-bound constraint (if update_objective_bounds() has
    // already been called at least once) uses the SAME linear
    // expression as the objective, so it must pick up this new theta_k
    // too -- otherwise it would silently stop matching the objective the
    // moment a new subproblem/child index appears.
    if (objective_bound_created_) {
        objective_bound_.setLinearCoef(theta_k, -1.0);
    }


    for (LagrangianRow& rec : lagrangian_cuts_) rec.cut.setLinearCoef(theta_k, rec.theta_coef);

    if (scenario_link_created_) scenario_link_.setLinearCoef(theta_k, 1.0);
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
                    expr += - instance_.a[i][r] * x_[i][r] * value_penalty_for_no_materialization * (1- instance_.p[r]);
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
    if (!built_) throw std::logic_error("MasterProblem::add_lagrangian_cut called before build().");
    if (theta_.empty()) get_or_create_theta(0);   // the cut needs at least one theta

    double mag = std::abs(intercept);
    for (const auto& row : slope) for (double s : row) mag = std::max(mag, std::abs(s));
    if (mag <= 0.0) return;
    const double scale = std::min(1.0 / mag, 1e6);   // rho can be ~1e-8: keep the row numerically visible

    IloExpr expr(env_);
    for (const auto& [k, th] : theta_) expr += scale * th;
    for (int i = 0; i < instance_.nN; ++i)
        for (int r = 0; r < instance_.nR; ++r)
            if (slope[i][r] != 0.0) expr -= (scale * slope[i][r]) * x_[i][r];   // NOT the EPS filter

    IloRange cut(env_, scale * intercept, expr, IloInfinity,
        ("lagr_" + std::to_string(lagrangian_cuts_.size())).c_str());
    expr.end();
    model_.add(cut);
    lagrangian_cuts_.push_back({ cut, scale });
    ++num_cuts_;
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

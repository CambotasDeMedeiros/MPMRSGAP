// subproblem.cpp
// -----------------------------------------------------------------------
// See subproblem.h for the model description (now generalized to allow
// more than one agent per period, with bidirectional same-period
// trading and one-directional forward reassignment to strictly later
// periods -- purely period-based, no agent-index comparison anywhere).
// -----------------------------------------------------------------------
#include "../include/subproblem.h"

#include <iostream>
#include <map>
#include <algorithm>
#include <unordered_set>

Subproblem::Subproblem(const Instance& instance, const ScenarioTree& tree, SubproblemId id,
    int node_index, int num_children,
    std::unordered_map<int, std::vector<int>> inbound_jobs,
    const std::vector<std::vector<double>>& x_solution)
    : instance_(instance),
    tree_(tree),
    id_(id),
    node_index_(node_index),
    num_children_(num_children),
    inbound_jobs_(std::move(inbound_jobs)),
    x_solution_(x_solution),
    env_(),
    model_(env_),
    cplex_(env_),
    cuts_(env_) {}

Subproblem::~Subproblem() {
    if (!env_released_) {
        env_.end();
    }
}

void Subproblem::set_verbose(bool verbose) {
    if (verbose) {
        cplex_.setOut(env_.out());
    }
    else {
        cplex_.setOut(env_.getNullStream());
    }
}

bool Subproblem::has_w(int i, int j, int r) const {
    auto it_i = w_.find(i);
    if (it_i == w_.end()) return false;

    auto it_j = it_i->second.find(j);
    if (it_j == it_i->second.end()) return false;

    return it_j->second.find(r) != it_j->second.end();
}

IloBoolVar Subproblem::get_w(int i, int j, int r) const {
    auto matrix_it = w_.find(i);
    if (matrix_it == w_.end()) {
        throw std::out_of_range("Subproblem::get_w: no reallocation variables for source agent " + std::to_string(i));
    }
    auto row_it = matrix_it->second.find(j);
    if (row_it == matrix_it->second.end()) {
        throw std::out_of_range("Subproblem::get_w: no reallocation variable for target agent "
            + std::to_string(j) + " (job " + std::to_string(r) + ")");
    }
    auto col_it = row_it->second.find(r);
    if (col_it == row_it->second.end()) {
        throw std::out_of_range("Subproblem::get_w: no reallocation variable for job "
            + std::to_string(r) + " at target agent " + std::to_string(j));
    }
    return col_it->second;
}

std::vector<int> Subproblem::eligible_targets(int owner) const {
    std::vector<int> targets;
    targets.reserve(current_agents_.size() + later_agents_.size());
    for (int j : current_agents_) {
        if (j != owner) {
            targets.push_back(j);
        }
    }
    for (int j : later_agents_) {
        targets.push_back(j);
    }
    return targets;
}

void Subproblem::build() {
    if (built_) {
        throw std::logic_error("Subproblem::build() called more than once.");
    }

    const ScenarioNode& node = tree_.nodes()[node_index_];
    const std::vector<LevelInfo>& levels = tree_.levels();
    const LevelInfo& lvl = levels[node.level_index];

    current_agents_ = lvl.agents;
    jobs_ = lvl.jobs;
    job_owner_ = lvl.job_owner;

    // Later agents: EVERY agent active at EVERY level strictly after
    // this one (not just the first agent of each later level, which was
    // a bug once a period can host more than one agent) -- these are
    // one-directional reassignment targets for this level's own jobs.
    later_agents_.clear();
    for (std::size_t li = static_cast<std::size_t>(node.level_index) + 1; li < levels.size(); ++li) {
        for (int a : levels[li].agents) {
            later_agents_.push_back(a);
        }
    }

    // gamma lookup for this level's own jobs (ScenarioNode::gamma is
    // aligned with LevelInfo::jobs, i.e. jobs_, positionally).
    std::unordered_map<int, int> gamma_by_job;
    gamma_by_job.reserve(jobs_.size());
    for (std::size_t k = 0; k < jobs_.size(); ++k) {
        gamma_by_job[jobs_[k]] = node.gamma[k];
    }

    const int nH = instance_.nH;

    // --- Decide trivial vs. full model -----------------------------------
    // Unaffected by the generalization: already loops over every
    // current_agents_ member independently, so "any current agent over
    // capacity => not trivial" already covers several agents sharing a
    // level.
    bool all_within_capacity = true;
    for (int i : current_agents_) {
        const auto xi_it = node.xi.find(i);
        if (xi_it == node.xi.end()) {
            throw std::logic_error("Subproblem::build(): scenario node has no xi entry for agent " + std::to_string(i));
        }
        const std::vector<double>& xi_i = xi_it->second;
        for (int h = 0; h < nH; ++h) {
            if (xi_i[h] > instance_.Q[i][h] + EPS) all_within_capacity = false;
        }
    }

    bool has_inbound = false;
    for (int i : current_agents_) {
        auto it = inbound_jobs_.find(i);
        if (it != inbound_jobs_.end() && !it->second.empty()) {
            has_inbound = true;
            break;
        }
    }
    trivial_ = all_within_capacity && !has_inbound;

    // --- Decision variables: w_[owner][target][r], created PER JOB
    // (using that job's actual owner from job_owner_) x PER ELIGIBLE
    // TARGET of that owner. A level-wide current_agents_ x later_agents_
    // x jobs_ triple loop would be wrong now: several current-level
    // agents can each own a different subset of jobs_, and each owner
    // has its OWN eligible-target set (its same-period peers plus every
    // later agent).
    for (std::size_t k = 0; k < jobs_.size(); ++k) {
        const int r = jobs_[k];
        const int owner = job_owner_[k];
        for (int target : eligible_targets(owner)) {
            IloBoolVar var(env_, (std::string("w_") + std::to_string(owner) + "_"
                + std::to_string(target) + "_" + std::to_string(r)).c_str());
            w_[owner][target][r] = var;
        }
    }

    if (trivial_) {
        for (auto& [i, row] : w_) {
            for (auto& [j, col] : row) {
                for (auto& [r, var] : col) {
                    model_.add(var == 0);
                }
            }
        }
    }
    else {
        // (1) eligibility: sum_{j in eligible_targets(owner)} w_[owner][j][r] <= gamma_r * x_[owner][r]
        // Built per job/owner. Skipped for a job whose owner has no
        // eligible target at all (w_ has no entry for that owner) --
        // nothing to add, mirrors the previous "later_agents_ empty ->
        // skip" reasoning, just decided per owner instead of per level.
        for (std::size_t k = 0; k < jobs_.size(); ++k) {
            const int r = jobs_[k];
            const int owner = job_owner_[k];
            auto owner_it = w_.find(owner);
            if (owner_it == w_.end()) {
                continue;
            }
            IloExpr expr(env_);
            bool any = false;
            for (auto& [target, col] : owner_it->second) {
                auto r_it = col.find(r);
                if (r_it != col.end()) {
                    expr += r_it->second;
                    any = true;
                }
            }
            if (any) {
                model_.add(expr <= gamma_by_job[r] * x_solution_[owner][r]);
            }
            expr.end();
        }

        // (2) capacity, for every CURRENT-LEVEL agent i and resource h.
        // The LHS now carries TWO kinds of real (endogenous) w-terms:
        //   - outbound: i shipping ITS OWN jobs to any of its eligible
        //     targets (same-period peers or later agents);
        //   - inbound-peer (NEW): any SAME-PERIOD peer k shipping ITS
        //     jobs into i -- only possible because k and i now share a
        //     level; a job inbound from a STRICTLY EARLIER period is
        //     still exogenous and stays folded into the RHS via
        //     inbound_jobs_/capacity_baseline_, unchanged.
        // A row with neither kind of term is checked as a plain numeric
        // fact (has_terms == false) instead of an empty-LHS CPLEX row --
        // the same has_terms pattern RelaxedSubproblem::build() already
        // uses per (agent, resource), replacing the old, level-wide
        // capacity_is_degenerate_ flag (which could not tell a
        // last-period agent with same-period peers to trade with apart
        // from one with no recourse options at all).
        for (int i : current_agents_) {
            const std::vector<double>& xi_i = node.xi.at(i);
            const auto inbound_it = inbound_jobs_.find(i);

            capacity_baseline_[i].assign(nH, 0.0);

            for (int h = 0; h < nH; ++h) {
                double inbound_sum = 0.0;
                if (inbound_it != inbound_jobs_.end()) {
                    for (int r : inbound_it->second) {
                        inbound_sum += instance_.q[i][h][r];
                    }
                }

                const double baseline = instance_.Q[i][h] - xi_i[h];
                capacity_baseline_[i][h] = baseline;

                IloExpr cap(env_);
                bool has_terms = false;

                // outbound: i's own jobs pushed to any eligible target.
                auto i_it = w_.find(i);
                if (i_it != w_.end()) {
                    for (auto& [target, col] : i_it->second) {
                        for (auto& [r, var] : col) {
                            cap -= instance_.q[i][h][r] * var;
                            has_terms = true;
                        }
                    }
                }

                // inbound-peer: any OTHER current-level agent k pushing
                // its own jobs into i (endogenous).
                for (int k : current_agents_) {
                    if (k == i) continue;
                    auto k_it = w_.find(k);
                    if (k_it == w_.end()) continue;
                    auto k_to_i = k_it->second.find(i);
                    if (k_to_i == k_it->second.end()) continue;
                    for (auto& [r, var] : k_to_i->second) {
                        cap += instance_.q[i][h][r] * var;
                        has_terms = true;
                    }
                }

                if (has_terms) {
                    IloRange constraint(env_, -IloInfinity, cap, baseline - inbound_sum);
                    model_.add(constraint);
                    capacity_constraints_[i][h] = constraint;
                }
                else if (baseline - inbound_sum < -EPS) {
                    structurally_infeasible_ = true;
                }
                cap.end();
            }
        }
    }
    
    // ---- (3) Last-period agents ----------------------------------------
    // Valid necessary conditions on agents that sit strictly AFTER this level
    // and start in the last period. Ancestor inbound (exogenous) is ignored, which
    // only makes these conditions weaker, never invalid.
    if (lvl.period < instance_.nT) {
        // Last-period agents that are strictly later than this node's level.
        std::vector<int> last_agents;
        for (int i = 0; i < instance_.nN; ++i) {
            if (instance_.t[i] == instance_.nT && instance_.t[i] > lvl.period) {
                last_agents.push_back(i);
            }
        }

        // Baseline load of agent i in resource h: every job the master gave i,
        // worst case (gamma = 1). Constant.
        auto baseline_load = [&](int i, int h) {
            double load = 0.0;
            for (int r = 0; r < instance_.nR; ++r) {
                if (x_solution_[i][r] > 0.5) load += instance_.q[i][h][r];
            }
            return load;
            };

        // Adds sum of q[i][h][r] * w[owner][i][r] over every EXISTING variable
        // that pushes a job into agent i. Iterates the real map: no .at().
        auto add_inbound = [&](IloExpr& expr, int i, int h) -> bool {
            bool any = false;
            for (auto& [owner, row] : w_) {
                if (owner == i) continue;
                auto to_i = row.find(i);
                if (to_i == row.end()) continue;
                for (auto& [r, var] : to_i->second) {
                    expr += instance_.q[i][h][r] * var;
                    any = true;
                }
            }
            return any;
            };

        if (!last_agents.empty()) {

            if (last_agents.size() == 1) {
                // One last-period agent: it can neither ship out nor trade, so
                // baseline + inbound from this node must fit.
                const int i = last_agents[0];
                for (int h = 0; h < nH; ++h) {
                    IloExpr expr(env_);
                    const bool has_terms = add_inbound(expr, i, h);
                    if (has_terms) {
                        model_.add(IloRange(env_, -IloInfinity, expr,
                            instance_.Q[i][h] - baseline_load(i, h)));
                    }
                    expr.end();
                }
            }
            //else {
            //    // Several last-period agents can trade among themselves, and
            //    // trading only moves load, so per resource h at least one of them
            //    // must end up within capacity:  sum_i z_ih <= |last| - 1,
            //    // where z_ih = 1 is allowed to mean "i is over in h" and is
            //    // FORCED to 1 whenever i is over in h:
            //    //     load_ih <= Q_ih + M_ih * z_ih
            //    std::map<int, IloBoolVar> y;                      // i over-assigned in some resource
            //    std::map<int, std::map<int, IloBoolVar>> z;       // i over-assigned in resource h
            //
            //    for (int i : last_agents) {
            //        y.emplace(i, IloBoolVar(env_, ("y_" + std::to_string(i)).c_str()));
            //        for (int h = 0; h < nH; ++h) {
            //            z[i].emplace(h, IloBoolVar(env_,
            //                ("z_" + std::to_string(i) + "_" + std::to_string(h)).c_str()));
            //        }
            //    }
            //
            //    for (int i : last_agents) {
            //        for (int h = 0; h < nH; ++h) {
            //            const double base = baseline_load(i, h);
            //            const double Q = instance_.Q[i][h];
            //
            //            // Largest possible inbound consumption into i (every existing inbound var = 1).
            //            double max_inb = 0.0;
            //            for (auto& [owner, row] : w_) {
            //                if (owner == i) continue;
            //                auto to_i = row.find(i);
            //                if (to_i == row.end()) continue;
            //                for (auto& [r, var] : to_i->second) max_inb += instance_.q[i][h][r];
            //            }
            //
            //            const double M_a = base + max_inb - Q;            // max of (load - Q)
            //            const double M_b = std::max(0.0, Q + 1.0 - base); // max of (Q + 1 - load)
            //
            //            if (M_a <= 0.0) {
            //                // Can never be over capacity: force z = 0.
            //                model_.add(z[i].at(h) == 0);
            //                continue;
            //            }
            //
            //            // (a) inb - M_a z <= Q - base
            //            IloExpr a(env_);
            //            add_inbound(a, i, h);
            //            a -= M_a * z[i].at(h);
            //            model_.add(IloRange(env_, -IloInfinity, a, Q - base));
            //            a.end();
            //
            //            // (b) inb - M_b z >= Q + 1 - base - M_b
            //            IloExpr b(env_);
            //            add_inbound(b, i, h);
            //            b -= M_b * z[i].at(h);
            //            model_.add(IloRange(env_, Q + 1.0 - base - M_b, b, IloInfinity));
            //            b.end();
            //        }
            //
            //        // y_i = 1  <=>  at least one z_ih = 1
            //        IloExpr sum_z_hi(env_), sum_z_lo(env_);
            //        for (int h = 0; h < nH; ++h) {
            //            sum_z_hi += z[i].at(h);
            //            sum_z_lo += z[i].at(h);
            //        }
            //        sum_z_hi -= nH * y.at(i);                                   // sum z <= nH * y
            //        model_.add(IloRange(env_, -IloInfinity, sum_z_hi, 0.0));
            //        sum_z_lo -= y.at(i);                                        // sum z >= y
            //        model_.add(IloRange(env_, 0.0, sum_z_lo, IloInfinity));
            //        sum_z_hi.end();
            //        sum_z_lo.end();
            //    }
            //
            //    // At least one last-period agent is not over-assigned.
            //    IloExpr num_over(env_);
            //    for (int i : last_agents) num_over += y.at(i);
            //    model_.add(IloRange(env_, -IloInfinity, num_over,
            //        static_cast<double>(last_agents.size()) - 1.0));
            //    num_over.end();
            //
            //}
        }
    }

    // --- theta_t, t = 0..num_children_-1 ---------------------------------
    theta_ = IloNumVarArray(env_, num_children_);
    for (int t = 0; t < num_children_; ++t) {
        theta_[t] = IloNumVar(env_, 0.0, IloInfinity,
            (std::string("theta_") + std::to_string(t)).c_str());
    }

    // Does this subproblem have ANY real decision variable at all? A w_
    // entry requires SOME job to have had a non-empty eligible-target
    // set (populated in the loop above); a theta_t requires
    // num_children_ > 0.
    has_variables_ = !w_.empty() || (num_children_ > 0);

    // --- Objective: min rho * sum c_owner_target_r * w_owner_target_r  +  sum_t theta_t ---
    const double rho = tree_.path_probability(node_index_);

    IloExpr obj(env_);
    for (auto& [i, row] : w_) {
        for (auto& [j, col] : row) {
            for (auto& [r, var] : col) {
                obj += instance_.c[i][j][r] * var;
            }
        }
    }
    obj = obj * rho;
    for (int t = 0; t < num_children_; ++t) {
        obj += theta_[t];
    }

    objective_ = IloMinimize(env_, obj);
    model_.add(objective_);
    obj.end();

    if (has_variables_) {
        cplex_.extract(model_);
        cplex_.setParam(IloCplex::Param::Advance, 0);
        cplex_.setParam(IloCplex::Param::Threads, n_threads);
        cplex_.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, cplex_mip_gap);
        cplex_.setParam(IloCplex::Param::MIP::Tolerances::AbsMIPGap, cplex_mip_gap);
        cplex_.setParam(IloCplex::Param::MIP::Tolerances::Integrality, EPS);
        set_verbose(false);
    }

    built_ = true;
}

void Subproblem::update_inbound_jobs(const std::unordered_map<int, std::vector<int>>& new_inbound_jobs) {
    if (!built_) {
        throw std::logic_error("Subproblem::update_inbound_jobs called before build().");
    }
    if (env_released_) {
        throw std::logic_error("Subproblem::update_inbound_jobs called after release_environment() -- "
            "this node was already proven converged and permanently done.");
    }

    if (trivial_) {
        throw std::logic_error("Subproblem::update_inbound_jobs called on a trivial subproblem; "
            "trivial subproblems have no capacity constraints to update -- construct a new "
            "Subproblem for this node instead.");
    }

    const int nH = instance_.nH;

    // Per (agent, resource) row: if it was backed by a real IloRange at
    // build() time (has_terms == true there -- see capacity_constraints_),
    // only its RHS (the exogenous, ancestor-inbound part) moves via
    // setUB(), an incremental modification; the endogenous same-period
    // peer-inbound term already on the LHS is untouched. A row with no
    // real IloRange at all is a plain numeric fact, rechecked directly
    // against the new exogenous inbound.
    structurally_infeasible_ = false;
    for (int i : current_agents_) {
        const auto inbound_it = new_inbound_jobs.find(i);
        auto agent_constraints_it = capacity_constraints_.find(i);

        for (int h = 0; h < nH; ++h) {
            double inbound_sum = 0.0;
            if (inbound_it != new_inbound_jobs.end()) {
                for (int r : inbound_it->second) {
                    inbound_sum += instance_.q[i][h][r];
                }
            }

            const double new_rhs = capacity_baseline_.at(i)[h] - inbound_sum;

            bool has_range = false;
            if (agent_constraints_it != capacity_constraints_.end()) {
                auto h_it = agent_constraints_it->second.find(h);
                if (h_it != agent_constraints_it->second.end()) {
                    h_it->second.setUB(new_rhs);
                    has_range = true;
                }
            }

            if (!has_range && new_rhs < -EPS) {
                structurally_infeasible_ = true;
            }
        }
    }

    inbound_jobs_ = new_inbound_jobs;

    // The exogenous inbound enters every Lagrangian cut through its constant: refresh it.
    for (LagrangianCutRecord& rec : lagrangian_cuts_) {
        rec.cut.setLB(lagrangian_rhs(rec));
    }
}

std::vector<Subproblem::CutVariable> Subproblem::relevant_cut_variables(
    const std::vector<std::vector<std::vector<double>>>& w_solution) const {

    const ScenarioNode& node = tree_.nodes()[node_index_];
    std::unordered_map<int, int> gamma_by_job;
    gamma_by_job.reserve(jobs_.size());
    for (std::size_t k = 0; k < jobs_.size(); ++k) {
        gamma_by_job[jobs_[k]] = node.gamma[k];
    }

    // Jobs that w_solution reassigns (some variable of the job equals 1).
    std::unordered_set<int> reassigned_jobs;
    for (const auto& [i, row] : w_) {
        for (const auto& [j, col] : row) {
            for (const auto& [r, var] : col) {
                (void)var;
                if (w_solution[i][j][r] > 0.5) {
                    reassigned_jobs.insert(r);
                }
            }
        }
    }

    std::vector<CutVariable> result;
    for (const auto& [i, row] : w_) {
        for (const auto& [j, col] : row) {
            for (const auto& [r, var] : col) {
                const bool is_one = w_solution[i][j][r] > 0.5;
                if (!is_one) {
                    if (trivial_) continue;                      // every w is fixed at 0
                    if (reassigned_jobs.count(r)) continue;      // job already moved: the rest of its variables are 0
                    if (gamma_by_job.at(r) == 0) continue;       // job did not materialize: all its w are 0
                }
                result.push_back({ i, j, r, is_one, var });
            }
        }
    }
    return result;
}

void Subproblem::add_feasibility_cut(const std::vector<CutSubproblemTerm>& terms, double rhs, CutSense sense) {
    if (!built_) {
        throw std::logic_error("Subproblem::add_feasibility_cut called before build().");
    }
    if (env_released_) {
        throw std::logic_error("Subproblem::add_feasibility_cut called after release_environment() -- "
            "this node was already proven converged and permanently done.");
    }

    IloExpr expr(env_);
    for (const CutSubproblemTerm& term : terms) {
        if (std::abs(term.coeff) < EPS) {
            continue;
        }
        expr += term.coeff * get_w(term.old_agent, term.new_agent, term.job);   // throws if the triple isn't a real variable here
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
    expr.end();

    cuts_.add(cut);
    model_.add(cut);   // incremental: appends the row, no model rebuild
    ++num_cuts_;

    CutSubproblemInfo info;
    info.type = CutType::Feasibility;
    cut_info_.push_back(std::move(info));
}

void Subproblem::add_no_good_cut() {
    if (!built_) {
        throw std::logic_error("Subproblem::add_no_good_cut called before build().");
    }
    if (!last_solution_.feasible) {
        throw std::logic_error("Subproblem::add_no_good_cut called with no feasible solution to rule out.");
    }

    // Standard combinatorial no-good cut over THIS subproblem's own
    // real variables: sum_{S0} w - sum_{S1} w >= 1 - n1, where S1 =
    // {(owner,target,r) : w*=1} (n1 = |S1|), S0 = the rest -- forces at
    // least one variable to flip relative to the current solution.
    // Iterates the ACTUAL populated w_ map (not a
    // current_agents_ x later_agents_ x jobs_ triple loop, which would
    // silently assume every job belongs to a single current agent).
    std::vector<CutSubproblemTerm> terms;
    int n1 = 0;
    for (const CutVariable& cv : relevant_cut_variables(last_solution_.w)) {
        terms.push_back({ cv.owner, cv.target, cv.job, cv.is_one ? -1.0 : 1.0 });
        if (cv.is_one) {
            ++n1;
        }
    }
    const double rhs = 1.0 - static_cast<double>(n1);

    add_feasibility_cut(terms, rhs, CutSense::GreaterEq);
}

double Subproblem::lagrangian_rhs(const LagrangianCutRecord& rec) const {
    double inbound_term = 0.0;
    for (const auto& [agent, jobs] : inbound_jobs_) {
        for (int r : jobs) {
            for (int h = 0; h < instance_.nH; ++h) {
                inbound_term += rec.lambda[agent][h] * instance_.q[agent][h][r];
            }
        }
    }
    return rec.rho_hat * (rec.base_constant + inbound_term) - lagrangian_slack;
}

bool Subproblem::lagrangian_cut_attempted(int t) const {
    return t >= 0 && t < static_cast<int>(lagrangian_attempted_.size()) && lagrangian_attempted_[t] != 0;
}

void Subproblem::mark_lagrangian_cut_attempted(int t) {
    if (t < 0 || t >= num_children_) return;
    if (static_cast<int>(lagrangian_attempted_.size()) < num_children_) {
        lagrangian_attempted_.resize(num_children_, 0);
    }
    lagrangian_attempted_[t] = 1;
}

void Subproblem::add_lagrangian_row(IloNumVar lhs, double rho_hat,
    const std::vector<std::vector<double>>& lambda, double base_constant) {
    IloExpr expr(env_);
    expr += lhs;
    for (auto& [owner, row] : w_) {
        for (auto& [target, col] : row) {
            for (auto& [r, var] : col) {
                double coef = 0.0;
                for (int h = 0; h < instance_.nH; ++h) {
                    coef += lambda[target][h] * instance_.q[target][h][r];
                }
                if (coef > 0.0) {
                    expr -= (rho_hat * coef) * var;
                }
            }
        }
    }
    LagrangianCutRecord rec{ IloRange(), rho_hat, lambda, base_constant };
    IloRange cut(env_, lagrangian_rhs(rec), expr, IloInfinity);
    expr.end();
    model_.add(cut);
    rec.cut = cut;
    lagrangian_cuts_.push_back(std::move(rec));
    ++num_cuts_;
}

void Subproblem::add_lagrangian_cut(int t, double rho_hat,
    const std::vector<std::vector<double>>& lambda, double base_constant) {
    add_lagrangian_event_cuts(t, { LagrangianEventCut{ rho_hat, lambda, base_constant } });
}

void Subproblem::add_lagrangian_event_cuts(int t, const std::vector<LagrangianEventCut>& events) {
    if (!built_) throw std::logic_error("Subproblem::add_lagrangian_event_cuts called before build().");
    if (env_released_) throw std::logic_error("Subproblem::add_lagrangian_event_cuts called after release_environment().");
    if (t < 0 || t >= num_children_) throw std::out_of_range("Subproblem::add_lagrangian_event_cuts: t out of range.");
    mark_lagrangian_cut_attempted(t);
    if (trivial_ || events.empty()) return;   // trivial keeps its analytic fast path

    if (events.size() == 1) {
        add_lagrangian_row(theta_[t], events[0].rho_hat, events[0].lambda, events[0].base_constant);
        return;
    }

    IloExpr link(env_);
    link += theta_[t];
    for (const LagrangianEventCut& ev : events) {
        IloNumVar phi(env_, 0.0, IloInfinity);
        model_.add(phi);                         // incremental, like theta in MasterProblem
        add_lagrangian_row(phi, ev.rho_hat, ev.lambda, ev.base_constant);
        link -= phi;
    }
    IloRange row(env_, 0.0, link, IloInfinity);
    link.end();
    model_.add(row);
}

void Subproblem::add_optimality_cut(int t, double objective_value,
    const std::vector < std::vector < std::vector<double >> >& w_solution) {
    if (!built_) {
        throw std::logic_error("Subproblem::add_optimality_cut called before build().");
    }
    if (env_released_) {
        throw std::logic_error("Subproblem::add_optimality_cut called after release_environment() -- "
            "this node was already proven converged and permanently done.");
    }
    if (t < 0 || t >= num_children_) {
        throw std::out_of_range("Subproblem::add_optimality_cut: t out of range.");
    }

    const double Q = objective_value;
    const double M = Q + EPS;

    // theta_t + M * sum_{S0} w - M * sum_{S1} w  >=  Q - M * n1
    // where S1/S0 partition this subproblem's ACTUAL variables (from
    // the w_ map), n1 = |S1|.
    IloExpr expr(env_);
    expr += theta_[t];
    int n1 = 0;
    for (const CutVariable& cv : relevant_cut_variables(w_solution)) {
        if (cv.is_one) {
            expr -= M * cv.var;
            ++n1;
        }
        else {
            expr += M * cv.var;
        }
    }
    const double rhs = Q - M * static_cast<double>(n1);

    IloRange cut(env_, rhs, expr, IloInfinity);
    expr.end();

    cuts_.add(cut);
    model_.add(cut);
    ++num_cuts_;

    CutSubproblemInfo info;
    info.type = CutType::Optimality;
    info.subproblem_index = t;
    info.objective_value = Q;
    info.w_solution = w_solution;
    cut_info_.push_back(std::move(info));
}

bool Subproblem::solve() {
    if (!built_) {
        throw std::logic_error("Subproblem::solve() called before build().");
    }
    if (env_released_) {
        throw std::logic_error("Subproblem::solve() called after release_environment() -- "
            "this node was already proven converged and permanently done.");
    }

    if (!has_variables_) {
        last_solution_.feasible = !structurally_infeasible_;
        last_solution_.objective_value = 0.0;
        last_solution_.theta.assign(num_children_, 0.0);
        if (last_solution_.feasible) {
            last_solution_.w.assign(instance_.nN,
                std::vector<std::vector<double>>(instance_.nN, std::vector<double>(instance_.nR, 0.0)));
        }
        else {
            last_solution_.w.clear();
        }

        return last_solution_.feasible;
    }

    if (trivial_) {
        return solve_trivial_analytically();
    }

    // Linear Problem
    //IloModel lpModel(env_);
    //lpModel.add(model_);
    //for (const auto& [owner, targets] : w_) {
    //    for (const auto& [target, jobs] : targets) {
    //        for (const auto& [r, var] : jobs) {
    //            lpModel.add(IloConversion(env_, var, ILOFLOAT));
    //        }
    //    }
    //}
    //
    //IloCplex lpCplex(lpModel);
    //lpCplex.setParam(IloCplex::Param::Advance, 0);
    //lpCplex.setParam(IloCplex::Param::Threads, n_threads);
    //lpCplex.setOut(env_.getNullStream());
    //bool lpok = lpCplex.solve();
    //if (lpok) {
    //    double lowerBound = lpCplex.getObjValue();
    //    std::cout << "Subproblem LB = " << lowerBound << "\n";
    //}

    bool ok = cplex_.solve();
    if (ok) {
        double objective = cplex_.getObjValue();
        //std::cout << "Subproblem Objective = " << objective << "\n";
    }
    last_solution_.feasible = ok;

    if (ok) {
        extract_solution();
    }
    else {
        last_solution_.objective_value = 0.0;
        last_solution_.w.clear();
        last_solution_.theta.clear();
    }

    return ok;
}

void Subproblem::print_debug_info(bool ok) const {
    const ScenarioNode& node = tree_.nodes()[node_index_];
    const double rho = tree_.path_probability(node_index_);

    std::cout << "\tSubproblem (" << id_.i << ", " << id_.s << "): ";
    if (ok) {
        std::cout << "objective = " << last_solution_.objective_value;
        std::cout << " LB = " << LB << " UB = " << UB << "\n";
    }
    else {
        std::cout << "INFEASIBLE\n";
    }
    std::cout << "\trho = " << rho << "\n";

    std::cout << "\tgamma = {";
    for (std::size_t k = 0; k < jobs_.size(); ++k) {
        std::cout << "job " << jobs_[k] << ": " << node.gamma[k];
        if (k + 1 < jobs_.size()) {
            std::cout << ", ";
        }
    }
    std::cout << "}\n";

    std::cout << "\txi = {";
    bool first_agent = true;
    for (int i : current_agents_) {
        const auto xi_it = node.xi.find(i);
        if (xi_it == node.xi.end()) {
            continue;
        }
        if (!first_agent) {
            std::cout << ", ";
        }
        first_agent = false;

        std::cout << "agent " << i << ": [";
        const std::vector<double>& xi_i = xi_it->second;
        for (std::size_t h = 0; h < xi_i.size(); ++h) {
            std::cout << xi_i[h];
            if (h + 1 < xi_i.size()) {
                std::cout << ", ";
            }
        }
        std::cout << "]";
    }
    std::cout << "}\n\n";
}

void Subproblem::extract_solution() {
    const int nN = instance_.nN;
    const int nR = instance_.nR;

    last_solution_.objective_value = cplex_.getObjValue();

    last_solution_.w.assign(
        nN,
        std::vector<std::vector<double>>(
            nN,
            std::vector<double>(nR, 0.0)
        )
    );
    for (auto& [i, row] : w_) {
        for (auto& [j, col] : row) {
            for (auto& [r, var] : col) {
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

    last_solution_.theta.assign(num_children_, 0.0);
    for (int t = 0; t < num_children_; ++t) {
        last_solution_.theta[t] = cplex_.getValue(theta_[t]);
    }
}

double Subproblem::get_objective_value() const {
    if (!last_solution_.feasible) {
        throw std::logic_error("get_objective_value() called with no feasible solution available.");
    }
    return last_solution_.objective_value;
}

double Subproblem::get_local_cost() const {
    if (!last_solution_.feasible) {
        throw std::logic_error("get_local_cost() called with no feasible solution available.");
    }

    const double rho = tree_.path_probability(node_index_);
    double cost = 0.0;
    for (const auto& [i, row] : w_) {
        for (const auto& [j, col] : row) {
            for (const auto& [r, var] : col) {
                (void)var;
                cost += instance_.c[i][j][r] * last_solution_.w[i][j][r];
            }
        }
    }
    return rho * cost;
}

void Subproblem::export_model(const std::string& filename) {
    if (!built_) {
        throw std::logic_error("Subproblem::export_model called before build().");
    }
    if (!has_variables_ || env_released_) {
        return;
    }
    cplex_.exportModel(filename.c_str());
}

bool Subproblem::solve_trivial_analytically() {
    for (const CutSubproblemInfo& info : cut_info_) {
        if (info.type == CutType::Feasibility) {
            bool ok = cplex_.solve();
            last_solution_.feasible = ok;
            if (ok) {
                extract_solution();
            }
            else {
                last_solution_.objective_value = 0.0;
                last_solution_.w.clear();
                last_solution_.theta.clear();
            }
            return ok;
        }
    }

    std::vector<double> theta_value(num_children_, 0.0);   // theta_t's own declared lower bound
    for (const CutSubproblemInfo& info : cut_info_) {
        const int t = info.subproblem_index;
        const double Q = info.objective_value;
        const double M = Q + EPS;

        // Every real w in this subproblem is fixed at 0 (trivial_), so
        // n1 counts how many of THIS subproblem's ACTUAL variables were
        // 1 in the solution the cut was derived from.
        int n1 = 0;
        for (const auto& [i, row] : w_) {
            for (const auto& [j, col] : row) {
                for (const auto& [r, var] : col) {
                    (void)var;
                    if (info.w_solution[i][j][r] > 0.5) ++n1;
                }
            }
        }

        theta_value[t] = std::max(theta_value[t], Q - M * static_cast<double>(n1));
    }

    double total = 0.0;
    for (int t = 0; t < num_children_; ++t) total += theta_value[t];

    last_solution_.feasible = true;
    last_solution_.objective_value = total;   // rho * 0 (w == 0 everywhere) + sum_t theta_t
    last_solution_.theta = std::move(theta_value);
    last_solution_.w.assign(instance_.nN,
        std::vector<std::vector<double>>(instance_.nN, std::vector<double>(instance_.nR, 0.0)));

    return true;

}

void Subproblem::release_environment() {
    if (!built_) {
        throw std::logic_error("Subproblem::release_environment called before build().");
    }
    if (env_released_) {
        return;   // idempotent
    }
    env_.end();
    env_released_ = true;
}

bool Subproblem::find_push_var(int agent, int r, int& owner, IloBoolVar& var) const {
    for (std::size_t k = 0; k < jobs_.size(); ++k) {
        if (jobs_[k] != r) continue;
        owner = job_owner_[k];
        if (!has_w(owner, agent, r)) return false;
        var = get_w(owner, agent, r);
        return true;
    }
    return false;
}

bool Subproblem::add_inbound_penalty_cut(int t, int agent, const std::vector<int>& pushed_jobs, double scaled_penalty) {
    if (!built_) throw std::logic_error("Subproblem::add_inbound_penalty_cut called before build().");
    if (env_released_) throw std::logic_error("Subproblem::add_inbound_penalty_cut called after release_environment().");
    if (t < 0 || t >= num_children_) throw std::out_of_range("Subproblem::add_inbound_penalty_cut: t out of range.");
    if (trivial_ || pushed_jobs.empty() || scaled_penalty <= 0.0) return false;

    std::vector<int> key = pushed_jobs;
    std::sort(key.begin(), key.end());
    if (penalty_cuts_done_.count({ t, agent, key })) return false;

    // Every job must be pushable to `agent`; otherwise the sum can never reach |I| and the cut is vacuous.
    std::vector<IloBoolVar> vars;
    for (int r : key) {
        int owner = -1;
        IloBoolVar v;
        if (!find_push_var(agent, r, owner, v)) return false;
        vars.push_back(v);
    }
    penalty_cuts_done_.insert({ t, agent, key });

    auto pit = penalty_phi_.find({ t, agent });
    if (pit == penalty_phi_.end()) {
        IloNumVar phi(env_, 0.0, IloInfinity);
        model_.add(phi);
        auto lit = penalty_link_.find(t);
        if (lit == penalty_link_.end()) {
            IloRange link(env_, 0.0, theta_[t], IloInfinity);
            model_.add(link);
            lit = penalty_link_.emplace(t, link).first;
        }
        lit->second.setLinearCoef(phi, -1.0);
        pit = penalty_phi_.emplace(std::make_pair(t, agent), phi).first;
    }

    IloExpr e(env_);
    e += pit->second;
    for (const IloBoolVar& v : vars) e -= scaled_penalty * v;
    IloRange cut(env_, scaled_penalty * (1.0 - static_cast<double>(key.size())) - lagrangian_slack, e, IloInfinity);
    e.end();
    model_.add(cut);
    ++num_cuts_;
    return true;
}

bool Subproblem::add_inbound_infeasibility_cut(int agent, const std::vector<int>& pushed_jobs) {
    if (!built_) throw std::logic_error("Subproblem::add_inbound_infeasibility_cut called before build().");
    if (env_released_) throw std::logic_error("Subproblem::add_inbound_infeasibility_cut called after release_environment().");
    if (trivial_ || pushed_jobs.empty()) return false;

    std::vector<int> key = pushed_jobs;
    std::sort(key.begin(), key.end());
    if (penalty_cuts_done_.count({ -1, agent, key })) return false;

    std::vector<CutSubproblemTerm> terms;
    for (int r : key) {
        int owner = -1;
        IloBoolVar v;
        if (!find_push_var(agent, r, owner, v)) return false;   // can never push them all: nothing to cut
        terms.push_back({ owner, agent, r, 1.0 });
    }
    penalty_cuts_done_.insert({ -1, agent, key });
    add_feasibility_cut(terms, static_cast<double>(key.size()) - 1.0, CutSense::LessEq);
    return true;
}
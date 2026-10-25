// classic_lbbd_subproblem.cpp
// -----------------------------------------------------------------------
// See classic_lbbd_subproblem.h for the model description (one
// monolithic MIP per level-0 branch, node-based non-anticipativity via
// shared variables per scenario-tree node, real -- not exogenous --
// inbound/outbound linking between ancestor and descendant nodes) and
// the reasoning behind rebuilding from scratch on every solve() call.
// -----------------------------------------------------------------------
#include "../include/classic_lbbd_subproblem.h"

#include <stdexcept>
#include <string>

LevelZeroSubproblem::LevelZeroSubproblem(const Instance& instance)
    : instance_(instance), env_(), model_(env_), cplex_(env_) {}

LevelZeroSubproblem::~LevelZeroSubproblem() {
    {
        std::lock_guard<std::mutex> lock(abort_mutex_);
        aborter_.reset();
    }
    env_.end();
}

void LevelZeroSubproblem::request_abort() {
    abort_requested_.store(true);
    std::lock_guard<std::mutex> lock(abort_mutex_);
    if (aborter_) aborter_->abort();
}

void LevelZeroSubproblem::set_verbose(bool verbose) {
    verbose_ = verbose;
    if (verbose_) {
        cplex_.setOut(env_.out());
    }
    else {
        cplex_.setOut(env_.getNullStream());
    }
}

void LevelZeroSubproblem::reset_environment() {
    {
        std::lock_guard<std::mutex> lock(abort_mutex_);
        aborter_.reset();   // must go before its environment
    }
    env_.end();
    env_ = IloEnv();
    model_ = IloModel(env_);
    cplex_ = IloCplex(env_);

    w_.clear();
    is_trivial_node_.clear();
    aggregated_leaves_.clear();
    has_variables_ = false;
    structurally_infeasible_ = false;

    if (verbose_) {
        cplex_.setOut(env_.out());
    }
    else {
        cplex_.setOut(env_.getNullStream());
    }
}

bool LevelZeroSubproblem::level_max_demand_fits(int level_index) const {
    const LevelInfo& lvl = tree_->levels()[level_index];
    const std::vector<std::vector<double>>& x = tree_->x();
    const int nH = instance_.nH;
    const int nR = instance_.nR;

    for (int i : lvl.agents) {
        for (int h = 0; h < nH; ++h) {
            double demand = 0.0;
            for (int r = 0; r < nR; ++r) {
                if (x[i][r] > 0.5) demand += instance_.q[i][h][r];
            }
            if (demand > instance_.Q[i][h] + EPS) return false;
        }
    }
    return true;
}

void LevelZeroSubproblem::compute_suffix_safe() {
    const int num_levels = static_cast<int>(tree_->levels().size());
    suffix_safe_.assign(num_levels + 1, true);
    for (int L = num_levels - 1; L >= 0; --L) {
        suffix_safe_[L] = level_max_demand_fits(L) && suffix_safe_[L + 1];
    }
}

bool LevelZeroSubproblem::node_within_capacity(int node_index) const {
    const ScenarioNode& node = tree_->nodes()[node_index];
    const LevelInfo& lvl = tree_->levels()[node.level_index];
    const int nH = instance_.nH;

    for (int i : lvl.agents) {
        const std::vector<double>& xi_i = node.xi.at(i);
        for (int h = 0; h < nH; ++h) {
            if (xi_i[h] > instance_.Q[i][h] + EPS) return false;
        }
    }
    return true;
}

std::vector<std::vector<int>> LevelZeroSubproblem::build_subtree(int root_node_index) {
    const int num_levels = instance_.nT;
    std::vector<std::vector<int>> level_nodes(num_levels);

    if (aggregate_trivial_paths_) {
        compute_suffix_safe();
    }

    std::unordered_map<int, bool> trivial_prefix;
    trivial_prefix[-1] = true;   // "before" the level-0 branch itself: vacuously true

    const ScenarioNode& root_node = tree_->nodes()[root_node_index];
    const int root_level = root_node.level_index;   // == 0

    const bool root_trivial = trivial_prefix.at(-1) && node_within_capacity(root_node_index);
    trivial_prefix[root_node_index] = root_trivial;

    const bool root_future_safe = (root_level + 1 >= num_levels) ? true : suffix_safe_[root_level + 1];

    if (aggregate_trivial_paths_ && root_trivial && root_future_safe && root_level != num_levels - 1) {
        // The WHOLE branch (this level-0 node and everything beneath
        // it) collapses into a single zero-cost leaf.
        aggregated_leaves_[root_node_index] = tree_->path_probability(root_node_index);
        if (stats_) {
            stats_->level(root_level).nodes_generated.add();
            stats_->level(root_level).nodes_aggregated.add();
        }
        return level_nodes;
    }

    is_trivial_node_[root_node_index] = root_trivial;
    level_nodes[root_level] = { root_node_index };
    if (stats_) stats_->level(root_level).nodes_generated.add();

    std::vector<int> frontier = { root_node_index };
    for (int level_index = root_level + 1; level_index < num_levels; ++level_index) {
        if (deadline_passed()) {
            timed_out_ = true;
            return level_nodes;
        }

        std::vector<int> children = tree_->expand_level(level_index, frontier);
        if (stats_) stats_->level(level_index).nodes_generated.add(static_cast<long long>(children.size()));

        const bool future_always_safe = (level_index + 1 >= num_levels) ? true : suffix_safe_[level_index + 1];
        std::vector<int> kept;
        kept.reserve(children.size());

        for (int node_index : children) {
            const int parent = tree_->nodes()[node_index].parent;
            const bool parent_trivial = trivial_prefix.at(parent);
            const bool this_trivial = parent_trivial && node_within_capacity(node_index);
            trivial_prefix[node_index] = this_trivial;

            if (aggregate_trivial_paths_ && this_trivial && future_always_safe && level_index != num_levels - 1) {
                aggregated_leaves_[node_index] = tree_->path_probability(node_index);
                if (stats_) stats_->level(level_index).nodes_aggregated.add();
            }
            else {
                is_trivial_node_[node_index] = this_trivial;
                kept.push_back(node_index);
            }
        }

        level_nodes[level_index] = kept;
        frontier = kept;
    }

    return level_nodes;
}

void LevelZeroSubproblem::build_model(const std::vector<std::vector<int>>& level_nodes) {
    const int nH = instance_.nH;
    const std::vector<LevelInfo>& levels = tree_->levels();

    std::vector<int> all_nodes;
    for (const auto& v : level_nodes) {
        all_nodes.insert(all_nodes.end(), v.begin(), v.end());
    }

    // ---- Pass 1: create w_ variables (owner/target/job) per node ------
    for (int node_index : all_nodes) {
        if (is_trivial_node_.at(node_index)) {
            continue;   // no real variables -- forced to zero (nothing to add: eligibility/capacity skip it entirely)
        }

        const ScenarioNode& node = tree_->nodes()[node_index];
        const LevelInfo& lvl = levels[node.level_index];

        std::vector<int> later_agents;
        for (std::size_t li = static_cast<std::size_t>(node.level_index) + 1; li < levels.size(); ++li) {
            for (int a : levels[li].agents) later_agents.push_back(a);
        }

        for (std::size_t k = 0; k < lvl.jobs.size(); ++k) {
            const int r = lvl.jobs[k];
            const int owner = lvl.job_owner[k];

            std::vector<int> eligible;
            for (int j : lvl.agents) {
                if (j != owner) eligible.push_back(j);   // same-period peers, bidirectional
            }
            for (int j : later_agents) eligible.push_back(j);   // strictly-later periods, one-directional

            for (int target : eligible) {
                IloBoolVar var(env_, (std::string("w_n") + std::to_string(node_index) + "_"
                    + std::to_string(owner) + "_" + std::to_string(target) + "_" + std::to_string(r)).c_str());
                w_[node_index][owner][target][r] = var;
            }
        }
    }

    // ---- Pass 2: eligibility + capacity constraints --------------------
    for (int node_index : all_nodes) {
        if (is_trivial_node_.at(node_index)) {
            continue;   // everything here is implicitly 0 -- no constraints needed
        }

        const ScenarioNode& node = tree_->nodes()[node_index];
        const LevelInfo& lvl = levels[node.level_index];

        std::unordered_map<int, int> gamma_by_job;
        for (std::size_t k = 0; k < lvl.jobs.size(); ++k) {
            gamma_by_job[lvl.jobs[k]] = node.gamma[k];
        }

        auto node_w_it = w_.find(node_index);

        // (1) eligibility: sum_{target} w[node][owner][target][r] <= gamma_r
        // (x_owner_r is always 1 here -- job r belongs to owner by
        // construction of LevelInfo::job_owner -- so the textbook
        // gamma_r * x_owner_r factor reduces to plain gamma_r.)
        for (std::size_t k = 0; k < lvl.jobs.size(); ++k) {
            const int r = lvl.jobs[k];
            const int owner = lvl.job_owner[k];
            if (node_w_it == w_.end()) continue;
            auto owner_it = node_w_it->second.find(owner);
            if (owner_it == node_w_it->second.end()) continue;

            IloExpr expr(env_);
            bool any = false;
            for (auto& [target, col] : owner_it->second) {
                auto r_it = col.find(r);
                if (r_it != col.end()) { expr += r_it->second; any = true; }
            }
            if (any) {
                model_.add(expr <= static_cast<double>(gamma_by_job[r]));
            }
            expr.end();
        }

        // (2) capacity, per current-level agent i and resource h. The
        // LHS carries THREE kinds of real (endogenous, LP) terms:
        //   - outbound: i's own jobs pushed to any eligible target;
        //   - inbound-peer: a same-node (same-period) peer pushing into i;
        //   - inbound-ancestor: EVERY strict ancestor node's own
        //     (non-trivial) w pushing into i -- real decision-variable
        //     terms, not exogenous constants, since every ancestor's
        //     decision lives in THIS SAME monolithic model.
        for (int i : lvl.agents) {
            const std::vector<double>& xi_i = node.xi.at(i);
            for (int h = 0; h < nH; ++h) {
                IloExpr expr(env_);
                bool has_terms = false;

                if (node_w_it != w_.end()) {
                    auto i_it = node_w_it->second.find(i);
                    if (i_it != node_w_it->second.end()) {
                        for (auto& [target, col] : i_it->second) {
                            for (auto& [r, var] : col) {
                                expr -= instance_.q[i][h][r] * var;
                                has_terms = true;
                            }
                        }
                    }

                    for (int k : lvl.agents) {
                        if (k == i) continue;
                        auto k_it = node_w_it->second.find(k);
                        if (k_it == node_w_it->second.end()) continue;
                        auto k_to_i = k_it->second.find(i);
                        if (k_to_i == k_it->second.end()) continue;
                        for (auto& [r, var] : k_to_i->second) {
                            expr += instance_.q[i][h][r] * var;
                            has_terms = true;
                        }
                    }
                }

                int anc = node.parent;
                while (anc != -1) {
                    auto anc_w_it = w_.find(anc);
                    if (anc_w_it != w_.end()) {
                        for (auto& [owner, row] : anc_w_it->second) {
                            auto to_i = row.find(i);
                            if (to_i != row.end()) {
                                for (auto& [r, var] : to_i->second) {
                                    expr += instance_.q[i][h][r] * var;
                                    has_terms = true;
                                }
                            }
                        }
                    }
                    anc = tree_->nodes()[anc].parent;
                }

                const double rhs = instance_.Q[i][h] - xi_i[h];
                if (has_terms) {
                    model_.add(expr <= rhs);
                }
                else if (rhs < -EPS) {
                    structurally_infeasible_ = true;
                }
                expr.end();
            }
        }
    }

    // ---- Objective: min sum over every non-trivial node of
    //      rho_node * sum c_owner_target_r * w_owner_target_r ----------
    IloExpr obj(env_);
    for (int node_index : all_nodes) {
        if (is_trivial_node_.at(node_index)) continue;
        const double rho = tree_->path_probability(node_index);
        auto it = w_.find(node_index);
        if (it == w_.end()) continue;
        for (auto& [owner, row] : it->second) {
            for (auto& [target, col] : row) {
                for (auto& [r, var] : col) {
                    obj += rho * instance_.c[owner][target][r] * var;
                }
            }
        }
    }
    IloObjective objective = IloMinimize(env_, obj);
    model_.add(objective);
    obj.end();

    has_variables_ = !w_.empty();
}

double LevelZeroSubproblem::solve(const std::vector<std::vector<double>>& x_solution, int s0) {
    timed_out_ = false;
    aborted_ = false;
    leaf_records_.clear();
    if (abort_requested_.load()) {
        aborted_ = true;
        last_feasible_ = false;
        solved_at_least_once_ = true;
        return -std::numeric_limits<double>::infinity();
    }
    if (stats_) stats_->classic.branch_subproblems.add();
    // Thread cpu of subtree enumeration + model building; stopped right before the CPLEX solve
    // (or automatically on any early return).
    std::optional<decomp::ScopedTime> build_timer;
    if (stats_) build_timer.emplace(nullptr, &stats_->classic.build_ns);
    reset_environment();

    s0_ = s0;
    x_solution_ = x_solution;
    tree_ = std::make_unique<ScenarioTree>(instance_, x_solution_);
    tree_->build_levels();

    if (deadline_passed()) {
        timed_out_ = true;
        last_feasible_ = false;
        solved_at_least_once_ = true;
        return -std::numeric_limits<double>::infinity();
    }

    // Regenerate level 0 deterministically and pick branch s0 (1-indexed,
    // gamma-descending -- see class comment for why this reproduces the
    // same branch regardless of which fresh tree derives it).
    const std::vector<int> level0_nodes = tree_->expand_level(0, { -1 });
    if (s0 < 1 || s0 > static_cast<int>(level0_nodes.size())) {
        throw std::out_of_range("LevelZeroSubproblem::solve: s0 out of range for level 0.");
    }
    const int root_node_index = level0_nodes[s0 - 1];

    const std::vector<std::vector<int>> subtree_levels = build_subtree(root_node_index);
    if (timed_out_) {
        last_feasible_ = false;
        solved_at_least_once_ = true;
        return -std::numeric_limits<double>::infinity();
    }

    // Whole branch collapsed into a provably zero-cost subtree.
    if (aggregated_leaves_.count(root_node_index)) {
        has_variables_ = false;
        last_feasible_ = true;
        last_objective_value_ = 0.0;
        solved_at_least_once_ = true;
        if (collect_scenarios_) collect_leaf_records(subtree_levels);
        return 0.0;
    }

    build_model(subtree_levels);

    if (has_variables_) {
        cplex_.extract(model_);
        cplex_.setParam(IloCplex::Param::Advance, 0);
        cplex_.setParam(IloCplex::Param::Threads, n_threads);
        cplex_.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, cplex_mip_gap);
        cplex_.setParam(IloCplex::Param::MIP::Tolerances::AbsMIPGap, cplex_mip_gap);
        cplex_.setParam(IloCplex::Param::MIP::Tolerances::Integrality, EPS);
        if (deadline_.has_value()) {
            const double remaining = std::chrono::duration<double>(*deadline_ - std::chrono::steady_clock::now()).count();
            cplex_.setParam(IloCplex::Param::TimeLimit, remaining > 0.0 ? remaining : 1e-3);
        }
        set_verbose(verbose_);
    }

    build_timer.reset();

    if (!has_variables_) {
        last_feasible_ = !structurally_infeasible_;
        last_objective_value_ = 0.0;
    }
    else {
        {
            std::lock_guard<std::mutex> lock(abort_mutex_);
            aborter_ = std::make_unique<IloCplex::Aborter>(env_);
            cplex_.use(*aborter_);
            if (abort_requested_.load()) aborter_->abort();
        }
        bool ok = false;
        {
            decomp::ScopedTime solve_timer(nullptr, stats_ ? &stats_->classic.solve_ns : nullptr);
            ok = cplex_.solve();
        }
        {
            std::lock_guard<std::mutex> lock(abort_mutex_);
            aborter_.reset();
        }
        if (stats_) stats_->classic.mip_solves.add();
        solved_at_least_once_ = true;

        if (abort_requested_.load()) {   // result discarded: the caller already knows x* is done
            aborted_ = true;
            last_feasible_ = false;
            return -std::numeric_limits<double>::infinity();
        }
        // Only a PROVEN optimum (LB = UB) or a proven infeasibility counts. A time-limit stop
        // (with or without incumbent) must not become a cut or a false "infeasible".
        const IloCplex::CplexStatus cs = cplex_.getCplexStatus();
        if (cs == IloCplex::AbortTimeLim || cs == IloCplex::AbortDetTimeLim ||
            (ok && cplex_.getStatus() != IloAlgorithm::Optimal)) {
            timed_out_ = true;
            last_feasible_ = false;
            return -std::numeric_limits<double>::infinity();
        }
        last_feasible_ = ok;
        last_objective_value_ = ok ? cplex_.getObjValue() : 0.0;
    }

    solved_at_least_once_ = true;

    if (collect_scenarios_ && last_feasible_) collect_leaf_records(subtree_levels);

    if (!last_feasible_) {
        return -std::numeric_limits<double>::infinity();
    }
    return last_objective_value_;
}

bool LevelZeroSubproblem::last_feasible() const {
    if (!solved_at_least_once_) {
        throw std::logic_error("LevelZeroSubproblem::last_feasible() called before solve().");
    }
    return last_feasible_;
}

double LevelZeroSubproblem::last_objective_value() const {
    if (!solved_at_least_once_) {
        throw std::logic_error("LevelZeroSubproblem::last_objective_value() called before solve().");
    }
    if (!last_feasible_) {
        throw std::logic_error("LevelZeroSubproblem::last_objective_value() called with no feasible solution available.");
    }
    return last_objective_value_;
}

void LevelZeroSubproblem::export_model(const std::string& filename) {
    if (!solved_at_least_once_) {
        throw std::logic_error("LevelZeroSubproblem::export_model called before solve().");
    }
    if (!has_variables_) {
        return;
    }
    cplex_.exportModel(filename.c_str());
}

void LevelZeroSubproblem::collect_leaf_records(const std::vector<std::vector<int>>& level_nodes) {
    const int nR = instance_.nR;

    // Effective leaves: kept last-level nodes + every collapsed (zero-cost) node.
    std::vector<int> leaves;
    if (!level_nodes.empty()) leaves = level_nodes.back();
    for (const auto& [node_index, prob] : aggregated_leaves_) {
        (void)prob;
        leaves.push_back(node_index);
    }

    // Moves of each node's own w, extracted once and shared by its leaves.
    std::unordered_map<int, std::vector<std::array<int, 3>>> node_moves;
    auto moves_of = [&](int node_index) -> const std::vector<std::array<int, 3>>&{
        auto it = node_moves.find(node_index);
        if (it != node_moves.end()) return it->second;
        std::vector<std::array<int, 3>> moves;
        auto nit = w_.find(node_index);
        if (nit != w_.end()) {
            for (const auto& [owner, row] : nit->second)
                for (const auto& [target, col] : row)
                    for (const auto& [r, var] : col)
                        if (cplex_.getValue(var) > 0.5) moves.push_back({ owner, target, r });
        }
        return node_moves.emplace(node_index, std::move(moves)).first->second;
        };

    leaf_records_.reserve(leaves.size());
    for (int leaf : leaves) {
        ClassicLeafRecord rec;
        for (int cur = leaf; cur != -1; cur = tree_->nodes()[cur].parent) {
            const auto& mv = moves_of(cur);   // collapsed / trivial nodes have no w_ entry -> no moves
            rec.moves.insert(rec.moves.end(), mv.begin(), mv.end());
        }
        rec.probability = tree_->path_probability(leaf);
        rec.gamma.assign(nR, 0);
        for (const auto& [job, value] : tree_->cumulative_gamma(leaf))
            rec.gamma[job] = static_cast<signed char>(value);
        leaf_records_.push_back(std::move(rec));
    }
}
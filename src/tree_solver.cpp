// tree_solver.cpp
// -----------------------------------------------------------------------
// See tree_solver.h for the pipeline description, the level-synchronized
// forward/backward sweep algorithm, and the derivation of why each
// Subproblem's objective already equals rho * total recourse cost from
// that node onward.
// -----------------------------------------------------------------------
#include "../include/tree_solver.h"
#include "../include/constants.h"
#include "../include/master_problem.h"
#include "../include/parallel_for.h"
#include "../include/lagrangian.h"

#include <cmath>
#include <iostream>
#include <memory>
#include <unordered_map>
#include <unordered_set>

TreeSolver::TreeSolver(const Instance& instance, ScenarioTree& tree)
    : instance_(instance), tree_(tree) {}

bool TreeSolver::level_max_demand_fits(int level_index) const {
    const LevelInfo& lvl = tree_.levels()[level_index];
    const std::vector<std::vector<double>>& x = tree_.x();
    const int nH = instance_.nH;
    const int nR = instance_.nR;

    for (int i : lvl.agents) {
        for (int h = 0; h < nH; ++h) {
            double demand = 0.0;
            for (int r = 0; r < nR; ++r) {
                if (x[i][r] > 0.5) {
                    demand += instance_.q[i][h][r];
                }
            }
            if (demand > instance_.Q[i][h] + EPS) {
                return false;
            }
        }
    }
    return true;
}

void TreeSolver::compute_suffix_safe() {
    const int num_levels = static_cast<int>(tree_.levels().size());
    suffix_safe_.assign(num_levels + 1, true);   // suffix_safe_[num_levels]: nothing beyond -> vacuously safe
    for (int L = num_levels - 1; L >= 0; --L) {
        suffix_safe_[L] = level_max_demand_fits(L) && suffix_safe_[L + 1];
    }
}

bool TreeSolver::node_within_capacity(int node_index) const {
    const ScenarioNode& node = tree_.nodes()[node_index];
    const LevelInfo& lvl = tree_.levels()[node.level_index];
    const int nH = instance_.nH;

    for (int i : lvl.agents) {
        const std::vector<double>& xi_i = node.xi.at(i);
        for (int h = 0; h < nH; ++h) {
            if (xi_i[h] > instance_.Q[i][h] + EPS) {
                return false;
            }
        }
    }
    return true;
}

void TreeSolver::build_tree() {
    const int num_levels = static_cast<int>(tree_.levels().size());
    level_nodes_.assign(num_levels, {});
    aggregated_leaves_.clear();
    if (stats_) stats_->init_levels(num_levels);   // single-threaded, before any parallel section

    if (aggregate_trivial_paths_) {
        compute_suffix_safe();
    }

    // trivial_prefix[node_index] = true iff this node AND every ancestor
    // back to the root is baseline-safe (see class comment) -- i.e. the
    // ENTIRE path from the root down to this node has been trivial so
    // far, which is what actually guarantees this node itself receives
    // zero inbound. trivial_prefix[-1] (the root, before any level) is
    // vacuously true: there is no agent before period 1 to push
    // anything into a level-0 node. Only populated/consulted when
    // aggregate_trivial_paths_ is on.
    std::unordered_map<int, bool> trivial_prefix;
    trivial_prefix[-1] = true;

    std::vector<int> frontier = { -1 };   // the root
    for (int level_index = 0; level_index < num_levels; ++level_index) {
        if (deadline_passed()) {
            timed_out_ = true;
            return;
        }
        level_nodes_[level_index] = tree_.expand_level(level_index, frontier);
        if (stats_) stats_->level(level_index).nodes_generated.add(static_cast<long long>(level_nodes_[level_index].size()));

        if (!aggregate_trivial_paths_) {
            frontier = level_nodes_[level_index];
            continue;
        }

        // Whether EVERY level strictly below this one is safe under its
        // own worst case, regardless of branch -- see class comment.
        // Nothing below the last level, so vacuously true there.
        const bool future_always_safe =
            (level_index + 1 >= num_levels) ? true : suffix_safe_[level_index + 1];

        std::vector<int> next_frontier;
        next_frontier.reserve(level_nodes_[level_index].size());

        for (int node_index : level_nodes_[level_index]) {
            const int parent = tree_.nodes()[node_index].parent;
            const bool parent_trivial = trivial_prefix.at(parent);
            const bool this_trivial = parent_trivial && node_within_capacity(node_index);
            trivial_prefix[node_index] = this_trivial;

            // Collapse (stop expanding) iff the path down to here has
            // been trivial the whole way AND every level below is
            // guaranteed trivial too, no matter how it realizes.
            // Excluded at the true last level: there is nothing left to
            // expand there anyway, so aggregating it would only cost
            // per_scenario_solutions() a duplicate-bookkeeping case for
            // zero benefit.
            if (this_trivial && future_always_safe && level_index != num_levels - 1) {
                aggregated_leaves_[node_index] = tree_.path_probability(node_index);
                if (stats_) stats_->level(level_index).nodes_aggregated.add();
            }
            else {
                next_frontier.push_back(node_index);
            }
        }

        frontier = next_frontier;
    }

    children_of_.clear();
    for (int level_index = 0; level_index + 1 < num_levels; ++level_index) {
        for (int child : level_nodes_[level_index + 1]) {
            const int parent = tree_.nodes()[child].parent;
            children_of_[parent].push_back(child);
        }
    }

    // s_of_node_: 1-indexed position within this node's own level's node
    // list. expand_level() enumerates each parent's branches
    // gamma-descending (all-1s first, all-0s last -- see
    // scenario_tree.cpp), so s=1 is "everything materializes" and
    // s=(level size) is "nothing materializes", per level.
    s_of_node_.clear();
    for (int level_index = 0; level_index < num_levels; ++level_index) {
        const std::vector<int>& nodes_at_level = level_nodes_[level_index];
        for (std::size_t pos = 0; pos < nodes_at_level.size(); ++pos) {
            s_of_node_[nodes_at_level[pos]] = static_cast<int>(pos) + 1;
        }
    }
}

TreeSolver::InboundMap TreeSolver::extract_inbound_from_solution(const SubproblemSolution& sol) const {
    InboundMap result;
    if (!sol.feasible) {
        return result;   // nothing to propagate from an infeasible solve
    }

    const int nN = instance_.nN;
    const int nR = instance_.nR;
    for (int i = 0; i < nN; ++i) {
        for (int j = 0; j < nN; ++j) {
            for (int r = 0; r < nR; ++r) {
                if (sol.w[i][j][r] > 0.5) {
                    result[j].push_back(r);
                }
            }
        }
    }
    return result;
}

TreeSolver::InboundMap TreeSolver::merge_inbound(const InboundMap& a, const InboundMap& b) const {
    InboundMap result = a;
    for (const auto& [agent, jobs] : b) {
        std::vector<int>& dest = result[agent];
        dest.insert(dest.end(), jobs.begin(), jobs.end());
    }
    return result;
}

Subproblem* TreeSolver::find_subproblem(int node_index) const {
    std::lock_guard<std::mutex> lock(sp_mutex_);
    auto it = subproblems_.find(node_index);
    return it == subproblems_.end() ? nullptr : it->second.get();
}

int TreeSolver::num_children_of(int node_index) const {
    auto it = children_of_.find(node_index);
    return it == children_of_.end() ? 0 : static_cast<int>(it->second.size());
}

TreeSolver::InboundMap TreeSolver::compute_inbound(int node_index) const {
    InboundMap result;
    int current = tree_.nodes()[node_index].parent;
    while (current != -1) {
        const Subproblem* sp = find_subproblem(current);
        if (sp != nullptr) {
            result = merge_inbound(result, extract_inbound_from_solution(sp->get_solution()));
        }
        current = tree_.nodes()[current].parent;
    }
    return result;
}

Subproblem& TreeSolver::get_or_build(int node_index, int level_index, const InboundMap& inbound) {
    const int num_children = (level_index == last_subproblem_level_) ? 0 : num_children_of(node_index);
    const SubproblemId id{ tree_.levels()[level_index].period, s_of_node_.at(node_index) };

    Subproblem* existing = find_subproblem(node_index);
    if (existing == nullptr) {
        auto sp = std::make_unique<Subproblem>(
            instance_, tree_, id, node_index, num_children, inbound, tree_.x());
        sp->build();   // CPLEX model construction happens OUTSIDE the lock
        Subproblem& ref = *sp;
        {
            std::lock_guard<std::mutex> lock(sp_mutex_);
            subproblems_[node_index] = std::move(sp);
        }
        return ref;
    }

    Subproblem& sp = *existing;

    if (sp.is_trivial()) {
        if (inbound.empty()) {
            return sp;   // nothing changed, reuse as-is
        }
        // Trivial subproblems have no capacity constraints to update
        // incrementally -- rebuild from scratch (cuts on this node's own
        // theta_t are lost; known, expected-to-be-rare limitation, see
        // tree_solver.h's class comment).
        auto fresh = std::make_unique<Subproblem>(
            instance_, tree_, id, node_index, num_children, inbound, tree_.x());
        fresh->build();
        Subproblem& ref = *fresh;
        std::unique_ptr<Subproblem> old;
        {
            std::lock_guard<std::mutex> lock(sp_mutex_);
            old = std::move(subproblems_[node_index]);
            subproblems_[node_index] = std::move(fresh);
        }
        // `old` (and its CPLEX environment) is destroyed here, outside the lock.
        return ref;
    }

    sp.update_inbound_jobs(inbound);
    return sp;
}

// Lagrangian cuts for the thetas of node_index's children (see lagrangian.h).
//
// For child c (level L): relax the problem "node c and everything below it, with every job
// revealed after level L materializing" -- agents of levels >= L, c's own gamma at level L,
// gamma = 1 deeper, the exogenous inbound from ancestors (sp.inbound_jobs()) as constants and
// THIS node's own pushes into those agents (its w variables) left symbolic. Dualizing the
// capacity rows with lambda >= 0 (LP duals) gives a bound that is linear in this node's w:
//     theta_c >= rho_hat * L(lambda | w)
// with rho_hat = path_probability(c) * prod_{jobs revealed after level L} p_r, the probability
// of that single all-ones continuation: every other continuation costs >= 0 and the all-ones
// path is a feasible point of the relaxation, so the bound is valid however w and the
// ancestors' decisions turn out. Built once per child; skipped for aggregated (zero-cost)
// children and for trivial nodes (they keep their analytic fast path).
void TreeSolver::add_lagrangian_cuts_for_children(int node_index, int level_index, Subproblem& sp) {
    if (sp.is_trivial()) {
        return;
    }
    auto kids_it = children_of_.find(node_index);
    if (kids_it == children_of_.end()) {
        return;
    }
    const std::vector<int>& kids = kids_it->second;

    const std::vector<LevelInfo>& levels = tree_.levels();
    const int num_levels = static_cast<int>(levels.size());
    const int nN = instance_.nN;
    const int nH = instance_.nH;

    std::vector<int> owner(instance_.nR, -1);
    for (const LevelInfo& lvl : levels)
        for (std::size_t k = 0; k < lvl.jobs.size(); ++k) owner[lvl.jobs[k]] = lvl.job_owner[k];

    const auto& inbound = sp.inbound_jobs();

    for (int t = 0; t < static_cast<int>(kids.size()); ++t) {
        const int child = kids[t];
        if (is_aggregated(child) || sp.lagrangian_cut_attempted(t)) {
            continue;
        }
        sp.mark_lagrangian_cut_attempted(t);

        const ScenarioNode& cn = tree_.nodes()[child];
        const int L = cn.level_index;
        const LevelInfo& lvlL = levels[L];

        std::vector<int> agents;
        for (int li = L; li < num_levels; ++li)
            for (int a : levels[li].agents) agents.push_back(a);

        // Known part: realized demand at level L (child's gamma) + exogenous inbound from ancestors.
        std::vector<std::vector<double>> known_load(nN, std::vector<double>(nH, 0.0));
        for (std::size_t k = 0; k < lvlL.jobs.size(); ++k) {
            if (cn.gamma[k] == 0) continue;
            const int r = lvlL.jobs[k], o = lvlL.job_owner[k];
            for (int h = 0; h < nH; ++h) known_load[o][h] += instance_.q[o][h][r];
        }
        std::vector<std::vector<double>> inbound_load(nN, std::vector<double>(nH, 0.0));
        for (int a : agents) {
            auto it = inbound.find(a);
            if (it == inbound.end()) continue;
            for (int r : it->second)
                for (int h = 0; h < nH; ++h) inbound_load[a][h] += instance_.q[a][h][r];
        }
        std::vector<std::vector<double>> fixed_load = known_load;
        for (int a = 0; a < nN; ++a)
            for (int h = 0; h < nH; ++h) fixed_load[a][h] += inbound_load[a][h];

        // Unknown part: every job revealed strictly after level L. Cuts only for the events of their
        // gamma that lead to reassignment cost (an agent over-assigned); all other realizations cost 0.
        std::vector<int> unknown;
        for (int li = L + 1; li < num_levels; ++li)
            for (int r : levels[li].jobs) unknown.push_back(r);

        std::vector<lagrangian::Event> reals;
        if (lagrangian_all_ones_only) {
            lagrangian::Event single;
            single.gamma.assign(unknown.size(), 1);
            // weight = product of p_r over jobs revealed strictly after level L
            single.prob = (L >= 0 && L < static_cast<int>(prod_after_.size())) ? prod_after_[L] : 1.0;
            reals.push_back(std::move(single));
        }
        else {
            reals = lagrangian::cost_events(instance_, owner, fixed_load, unknown);
        }

        for (const lagrangian::Event& rz : reals) {
            lagrangian::Model model;
            model.agents = agents;
            model.movable.assign(nN, {});
            std::vector<std::vector<double>> demand = known_load;   // realized own demand, no inbound
            for (std::size_t k = 0; k < lvlL.jobs.size(); ++k)
                if (cn.gamma[k] == 1) model.movable[lvlL.job_owner[k]].push_back(lvlL.jobs[k]);
            for (std::size_t u = 0; u < unknown.size(); ++u) {
                if (rz.gamma[u] == 0) continue;
                const int r = unknown[u], o = owner[r];
                model.movable[o].push_back(r);
                for (int h = 0; h < nH; ++h) demand[o][h] += instance_.q[o][h][r];
            }
            model.base_load.assign(nN, std::vector<double>(nH, 0.0));
            for (int a : agents)
                for (int h = 0; h < nH; ++h) model.base_load[a][h] = demand[a][h] + inbound_load[a][h];

            const lagrangian::Result res = lagrangian::solve_dual(instance_, model);
            if (!res.feasible || !res.any_positive) {
                continue;
            }

            // The inbound part of base_load is NOT in base_constant: Subproblem adds it itself
            // (and refreshes it whenever its inbound_jobs_ change).
            double base_constant = 0.0;
            for (int a : model.agents) {
                for (int h = 0; h < nH; ++h) {
                    base_constant += res.lambda[a][h] * (demand[a][h] - instance_.Q[a][h]);
                }
                for (int r : model.movable[a]) base_constant += res.best_gain[a][r];
            }

            const double rho_hat = tree_.path_probability(child) * rz.prob;
            sp.add_lagrangian_cut(t, rho_hat, res.lambda, base_constant);
            if (stats_) stats_->level(level_index).lagrangian_cuts.add();
        }
    }
}

void TreeSolver::process_forward(int level_index) {
    const bool is_leaf = (level_index == last_subproblem_level_);
    decomp::LevelStats* ls = stats_ ? &stats_->level(level_index) : nullptr;
    decomp::ScopedTime level_wall(ls ? &ls->wall_ns : nullptr, nullptr);

    // Group this level's nodes BY PARENT. All siblings of one parent are
    // processed sequentially inside a single task, because an infeasible
    // child adds a no-good cut to (and resets) that shared parent -- no
    // other task may touch it meanwhile. Nodes of level 0 have no parent
    // (parent == -1, nothing to cut), so each is its own group.
    std::vector<std::vector<int>> groups;
    {
        std::unordered_map<int, std::size_t> group_of_parent;
        for (int node_index : level_nodes_[level_index]) {
            const int parent = tree_.nodes()[node_index].parent;
            if (parent == -1) {
                groups.push_back(std::vector<int>{ node_index });
                continue;
            }
            auto it = group_of_parent.find(parent);
            if (it == group_of_parent.end()) {
                group_of_parent[parent] = groups.size();
                groups.push_back(std::vector<int>{ node_index });
            }
            else {
                groups[it->second].push_back(node_index);
            }
        }
    }

    parallel_for(static_cast<int>(groups.size()), [&](int g) {
        // Parents whose current w* has already been shown, THIS pass, to
        // make one of their children infeasible (their remaining
        // children are moot -- see the original design note in this
        // function's history). Local to the group: a parent belongs to
        // exactly one group.
        std::unordered_set<int> parents_with_new_infeasibility;

        for (int node_index : groups[g]) {
            if (deadline_passed()) {
                timed_out_ = true;
                return;
            }
            if (is_aggregated(node_index)) {
                continue;   // root of a proven fully-trivial subtree: nothing to solve
            }

            const int parent = tree_.nodes()[node_index].parent;
            if (parent != -1 && parents_with_new_infeasibility.count(parent)) {
                continue;   // sibling under an already-cut parent -- skip entirely
            }

            // No valid CURRENT parent w* (parent never built, or its last
            // solve was infeasible) -> whatever this node computes is moot.
            Subproblem* parent_sp = nullptr;
            if (parent != -1) {
                parent_sp = find_subproblem(parent);
                if (parent_sp == nullptr || !parent_sp->get_solution().feasible) {
                    continue;
                }
            }

            Subproblem* existing = find_subproblem(node_index);
            const bool parent_final = (parent == -1) || (parent_sp != nullptr && parent_sp->converged);
            if (existing != nullptr && existing->converged && parent_final) {
                continue;
            }

            decomp::ScopedTime node_cpu(nullptr, ls ? &ls->cpu_ns : nullptr);   // thread cpu of this node's work
            const InboundMap inbound = compute_inbound(node_index);
            Subproblem* sp_ptr = nullptr;
            {
                decomp::ScopedTime build_time(ls ? &ls->build_ns : nullptr, nullptr);
                sp_ptr = &get_or_build(node_index, level_index, inbound);
            }
            Subproblem& sp = *sp_ptr;

            if (use_lagrangian_cuts_ && !is_leaf) {
                add_lagrangian_cuts_for_children(node_index, level_index, sp);
            }

            if (ls) { ls->forward_solves.add(); ls->subproblem_solves.add(); }
            const bool ok = sp.solve();
            if (!ok) {
                sp.converged = false;
                if (verbose_) {
                    std::lock_guard<std::mutex> lock(io_mutex_);
                    std::cout << "\tSubproblem (" << sp.id().i << ", " << sp.id().s << ") [forward]: INFEASIBLE";
                    if (is_leaf) {
                        std::cout << " (leaf)";
                    }
                    std::cout << "\n";
                }

                // This child's infeasibility depends only on the PARENT's w*,
                // so that w* is ruled out at the parent immediately.
                // (parent == -1: the whole tree is infeasible under this x --
                // nothing to cut here; handled by the caller/master.)
                if (parent_sp != nullptr && parent_sp->get_solution().feasible) {
                    parent_sp->add_no_good_cut();
                    if (stats_) stats_->level(level_index - 1).feasibility_cuts.add();   // cut lives on the parent's level
                    parent_sp->converged = false;   // this w* is no longer trustworthy
                    parent_sp->LB = -std::numeric_limits<double>::infinity();
                    parent_sp->UB = std::numeric_limits<double>::infinity();
                    parents_with_new_infeasibility.insert(parent);
                }
                continue;
            }

            sp.LB = sp.get_objective_value();

            if (is_leaf) {
                // No recourse left, no theta_t -- this objective IS the exact cost.
                sp.UB = sp.LB;
                sp.converged = true;
                if (release_converged_environments_ && parent == -1) release_subtree(node_index);  // nT == 1 only
                //if (release_converged_environments_) {
                //    sp.release_environment();
                //}
            }
            else {
                sp.converged = false;   // children not (re)processed yet
            }

            if (verbose_) {
                std::lock_guard<std::mutex> lock(io_mutex_);
                std::cout << "\tSubproblem(" << sp.id().i << ", " << sp.id().s << ") [forward]: " << " LB = " << sp.LB;
                if (is_leaf) {
                    std::cout << ", UB = " << sp.UB << ", converged = yes (leaf)\n";
                }
                else {
                    std::cout << ", not yet checked\n";
                }
            }
        }
        });
}

void TreeSolver::process_backward(int level_index) {
    const std::vector<int>& nodes = level_nodes_[level_index];
    decomp::LevelStats* ls = stats_ ? &stats_->level(level_index) : nullptr;
    decomp::ScopedTime level_wall(ls ? &ls->wall_ns : nullptr, nullptr);

    // Nodes of one level are independent here: each one modifies only its
    // own Subproblem and reads its children (one level deeper, untouched
    // during this pass).
    parallel_for(static_cast<int>(nodes.size()), [&](int idx) {
        const int node_index = nodes[idx];

        if (deadline_passed()) {
            timed_out_ = true;
            return;
        }
        if (is_aggregated(node_index)) {
            return;   // no Subproblem exists for this node (or anything below it)
        }

        Subproblem* sp_ptr = find_subproblem(node_index);
        if (sp_ptr == nullptr) {
            return;   // never built (blocked by an infeasible ancestor) -- nothing to do yet
        }
        Subproblem& sp = *sp_ptr;

        if (sp.converged) {
            return;   // already good -- stays converged
        }
        if (!sp.get_solution().feasible) {
            return;   // terminal here; an ancestor's no-good cut is the only fix
        }

        decomp::ScopedTime node_cpu(nullptr, ls ? &ls->cpu_ns : nullptr);   // thread cpu of this node's work

        const auto w_before = sp.get_solution().w;

        static const std::vector<int> no_kids;
        auto kids_it = children_of_.find(node_index);
        const std::vector<int>& kids = (kids_it == children_of_.end()) ? no_kids : kids_it->second;
        bool any_child_unresolved = false;   // infeasible, or not built/visited yet this round

        for (int t = 0; t < static_cast<int>(kids.size()); ++t) {
            if (is_aggregated(kids[t])) {
                continue;   // proven zero-cost subtree: no cut needed, and resolved
            }
            const Subproblem* child = find_subproblem(kids[t]);
            if (child == nullptr) {
                any_child_unresolved = true;   // not visited yet this round
                continue;
            }
            if (!child->get_solution().feasible) {
                any_child_unresolved = true;
                continue;
            }
            if (!child->converged) {
                any_child_unresolved = true;
                continue;
            }
            sp.add_optimality_cut(t, child->get_objective_value(), sp.get_solution().w);
            if (ls) {
                ls->optimality_cuts.add();
            }
            else {
                any_child_unresolved = true;   // its no-good cut was already added to sp in process_forward
            }
        }

        if (ls) { ls->backward_solves.add(); ls->subproblem_solves.add(); }
        const bool ok = sp.solve();

        if (!ok) {
            // Became infeasible after this round's cuts: reset fully so
            // stale LB/UB never survive past where they stopped being valid.
            sp.converged = false;
            sp.LB = -std::numeric_limits<double>::infinity();
            sp.UB = std::numeric_limits<double>::infinity();
            if (verbose_) {
                std::lock_guard<std::mutex> lock(io_mutex_);
                std::cout << "\tSubproblem (" << sp.id().i << ", " << sp.id().s << ") [backward]: INFEASIBLE\n";
            }
            return;
        }

        sp.LB = sp.get_objective_value();

        if (any_child_unresolved) {
            // Some branch has no complete, trustworthy cost: total cost is
            // UNKNOWN. Force non-convergence and mark UB explicitly unknown.
            sp.UB = std::numeric_limits<double>::infinity();
            sp.converged = false;
        }
        else {
            double children_sum = 0.0;
            for (int child_index : kids) {
                if (is_aggregated(child_index)) {
                    continue;   // proven zero-cost
                }
                const Subproblem* child = find_subproblem(child_index);
                if (child != nullptr && child->get_solution().feasible) {
                    children_sum += child->get_objective_value();
                }
            }
            // UB from get_local_cost() (NOT LB itself): LB already contains
            // sum_t theta_t, only an ESTIMATE of these same children.
            sp.UB = sp.get_local_cost() + children_sum;
            sp.converged = std::abs(sp.UB - sp.LB) < EPS;
        }
        if (sp.converged && release_converged_environments_ &&
            tree_.nodes()[node_index].parent == -1) {
            release_subtree(node_index);
        }
        if (verbose_) {
            std::lock_guard<std::mutex> lock(io_mutex_);
            std::cout << "\tSubproblem (" << sp.id().i << ", " << sp.id().s
                << ") [backward]: LB = " << sp.LB << ", UB = " << sp.UB
                << ", converged = " << (sp.converged ? "yes" : "no") << "\n";
        }
        });
}

TreeSolver::LevelStatus TreeSolver::classify_level(int level_index) const {
    bool any_pending = false;
    bool any_infeasible = false;

    // The true last level (leaves) has nothing below it to descend into.
    // Excluded when level_index == 0 so the single-period edge case
    // (level 0 is simultaneously the only/last level) still falls
    // through to level 0's own rule below, rather than being silently
    // suppressed here.
    const bool is_true_last_level =
        level_index != 0 && level_index == static_cast<int>(level_nodes_.size()) - 1;

    for (int node_index : level_nodes_[level_index]) {
        if (is_aggregated(node_index)) {
            // Proven fully-trivial subtree: neither pending nor
            // infeasible -- effectively already converged, so it never
            // triggers a redescend and never masks other siblings.
            continue;
        }

        auto it = subproblems_.find(node_index);
        if (it == subproblems_.end()) {
            // Unvisited. Two different reasons this can happen, and only
            // one of them is real pending work:
            //   (a) genuinely never visited yet (first descent to this
            //       depth) -- real pending work, needs building/solving.
            //   (b) deliberately skipped in process_forward because its
            //       parent has no feasible subproblem right now (either
            //       missing entirely -- itself skipped for the same
            //       reason, propagating down the tree -- or infeasible).
            //       There's nothing to learn from this node until the
            //       parent produces a new w*, and that fix happens at
            //       the parent's level via ascension, never by pushing
            //       further down here.
            const int parent = tree_.nodes()[node_index].parent;
            bool blocked_by_ancestor = false;
            if (parent != -1) {
                auto parent_it = subproblems_.find(parent);
                blocked_by_ancestor = (parent_it == subproblems_.end())
                    || !parent_it->second->get_solution().feasible;
            }

            // At the true last level, an unvisited node is NEVER a
            // reason to push past it (there is no level below) --
            // regardless of why it's unvisited. This also covers the
            // narrower case of a sibling skipped THIS pass via
            // parents_with_new_infeasibility, whose parent hasn't been
            // re-solved yet (so blocked_by_ancestor alone wouldn't catch
            // it: the parent's cached solution is still "feasible",
            // just stale).
            if (!blocked_by_ancestor && !is_true_last_level) {
                any_pending = true;
            }
            continue;
        }
        const Subproblem& sp = *it->second;

        if (!sp.get_solution().feasible) {
            any_infeasible = true;
            continue;   // infeasible: terminal, never a reason to redescend
        }
        if (!sp.converged) {
            any_pending = true;
        }
    }

    if (level_index == 0) {
        // Special-cased status for level 0 ONLY: unlike any other level,
        // an infeasible node here means the WHOLE TREE is infeasible
        // under the current master x -- there's no ancestor to cut, so
        // nothing about continuing to converge OTHER level-0 branches
        // can change that conclusion. So level 0 is done (ready to hand
        // back to the master problem) the moment EITHER:
        //   (a) every node is converged or infeasible (the normal rule), OR
        //   (b) at least one node is infeasible, even if others are still
        //       pending -- no point waiting on them.
        if (any_infeasible) {
            return LevelStatus::Converged;
        }
        return any_pending ? LevelStatus::Pending : LevelStatus::Converged;
    }

    // Every other level keeps the ordinary rule, where infeasible
    // without total coverage still means Pending (a sibling under a
    // not-yet-recut parent can still matter there).
    return any_pending ? LevelStatus::Pending : LevelStatus::Converged;
}

double TreeSolver::sum_level0_bound(bool use_upper) const {
    double total = 0.0;
    for (int node_index : level_nodes_[0]) {
        if (is_aggregated(node_index)) {
            total += 0.0;   // proven fully-trivial subtree: recourse cost is exactly 0, not unknown
            continue;
        }
        auto it = subproblems_.find(node_index);
        const double contribution = (it == subproblems_.end())
            ? (use_upper ? std::numeric_limits<double>::infinity()
                : -std::numeric_limits<double>::infinity())
            : (use_upper ? it->second->UB : it->second->LB);
        total += contribution;
    }
    return total;
}

TreeSolverResult TreeSolver::solve(const MasterProblem& master, bool verbose) {
    verbose_ = verbose;
    timed_out_ = false;
    build_tree();
    if (timed_out_) {
        return TreeSolverResult{ TreeSolverStatus::TimeLimit, 0.0 };
    }
    if (use_lagrangian_cuts_) compute_prod_after();

    // Read once, up front: master must not be re-solved (which would
    // change get_solution()/LB/UB out from under this call) between
    // when the caller built `tree` from master's x and this call --
    // see the doc comment on TreeSolver::solve() in tree_solver.h.
    
    // f(x*) only: the master's objective also contains -sum(theta), which the
    // Lagrangian cuts now keep > 0, so using it here would double count recourse.
    double master_objective = 0.0;
    {
        const auto& x = tree_.x();
        for (int i = 0; i < instance_.nN; ++i)
            for (int r = 0; r < instance_.nR; ++r)
                if (x[i][r] > 0.5) master_objective += instance_.a[i][r];
    }
    const double master_lb = master.LB;
    const double master_ub = master.UB;

    const int num_levels = static_cast<int>(tree_.levels().size());
    // Every period gets a subproblem, INCLUDING the last one (period
    // nT). MasterProblem's hard capacity constraint on the last-period
    // agent only bounds its ORIGINALLY assigned jobs (x_ir); it says
    // nothing about jobs reassigned INTO it later via w_ijr from earlier
    // periods (the last-period agent is a valid later_agents_ target for
    // every earlier subproblem). So even though the last period has no
    // recourse of its own (num_children = 0, later_agents_ empty --
    // there's nowhere further to push a job), it still needs its own
    // subproblem to catch/cut inbound reassignments that would blow its
    // capacity.
    last_subproblem_level_ = num_levels - 1;

    subproblems_.clear();   // fresh tree each solve() call (a new master round implies a new x/tree)

    // Level-synchronized forward/backward sweep -- see tree_solver.h for
    // the full description of this state machine.
    int current_level = 0;
    bool descending = true;

    while (true) {
        if (timed_out_) {
            return TreeSolverResult{ TreeSolverStatus::TimeLimit, 0.0 };
        }

        if (descending) {
            process_forward(current_level);
        }
        else {
            //std::cout << "Decision: ascending \n";
            process_backward(current_level);
        }

        if (timed_out_) {
            return TreeSolverResult{ TreeSolverStatus::TimeLimit, 0.0 };
        }

        if (current_level == 0) {
            // --- Early pruning: see the class comment's "EARLY PRUNING
            // DURING THE SWEEP" section. Checked every time the sweep is
            // AT level 0 (the initial descent into it, and every
            // subsequent re-ascent), using whatever LB/UB level-0 nodes
            // currently carry -- both checks are safe at ANY point, not
            // just at convergence, since LB only grows and UB (once
            // finite) only shrinks toward the true values.
            const double Q_LB0 = sum_level0_bound(/*use_upper=*/false);
            if (Q_LB0 > -std::numeric_limits<double>::infinity()) {
                const double x_upper_bound = master_objective - Q_LB0;
                if (x_upper_bound < master_lb - gap_tolerance) {
                    if (verbose_) {
                        std::cout << "  Tree sweep pruned early: f(x*) - sum(LB) = "
                            << x_upper_bound << " cannot beat master LB = " << master_lb << "\n";
                    }
                    return TreeSolverResult{ TreeSolverStatus::PrunedByLB, 0.0 };
                }
            }

            //const double Q_UB0 = sum_level0_bound(/*use_upper=*/true);
            //if (Q_UB0 < std::numeric_limits<double>::infinity()) {
            //    const double x_lower_bound = master_objective - Q_UB0;
            //    if (x_lower_bound > master_ub + gap_tolerance) {
            //        if (verbose_) {
            //            std::cout << "  Tree sweep pruned early: f(x*) - sum(UB) = "
            //                << x_lower_bound << " exceeds master UB = " << master_ub << "\n";
            //        }
            //        return TreeSolverResult{ TreeSolverStatus::PrunedByUB, 0.0 };
            //    }
            //}
        }

        const LevelStatus status = classify_level(current_level);

        if (status == LevelStatus::Pending && current_level < last_subproblem_level_) {
            // At least one node here still needs its children
            // revisited -- (re)descend.
            descending = true;
            ++current_level;
            //std::cout << "\n\n";
        }
        else {
            // Every node here is converged or (terminally) infeasible --
            // ascend, unless we're already at level 0, in which case the
            // whole tree is done.
            if (current_level == 0) {
                break;
            }
            descending = false;
            --current_level;
            //std::cout << "\n\n";
        }
    }

    double total = 0.0;
    for (int node_index : level_nodes_[0]) {
        if (is_aggregated(node_index)) {
            continue;   // proven fully-trivial subtree: contributes exactly 0
        }
        auto it = subproblems_.find(node_index);
        if (it != subproblems_.end() && it->second->get_solution().feasible) {
            // No extra probability weighting here: each Subproblem's own
            // objective already includes its own path probability
            // recursively (see tree_solver.h for the derivation).
            total += it->second->get_objective_value();
        }
    }

    if (verbose_ && aggregate_trivial_paths_ && !aggregated_leaves_.empty()) {
        double merged_probability = 0.0;
        for (const auto& [node_index, prob] : aggregated_leaves_) {
            merged_probability += prob;
        }
        std::cout << "  [aggregate_trivial_paths] collapsed " << aggregated_leaves_.size()
            << " fully-trivial subtree(s) into single zero-cost leaves, covering "
            << merged_probability << " probability mass (no branching expanded below them).\n";
    }

    return TreeSolverResult{ TreeSolverStatus::Converged, total };
}

void TreeSolver::export_all_subproblems(const std::string& dir, const std::string& prefix) const {
    for (const auto& [node_index, sp] : subproblems_) {
        const std::string filename = dir + "/" + prefix + "sp_i" + std::to_string(sp->id().i)
            + "_s" + std::to_string(sp->id().s) + ".lp";
        sp->export_model(filename);
    }
}

std::vector<ScenarioSolution> TreeSolver::per_scenario_solutions() const {
    std::vector<ScenarioSolution> result;

    if (level_nodes_.empty() || (level_nodes_.back().empty() && aggregated_leaves_.empty())) {
        // solve() was never run, or the tree is genuinely empty. Note:
        // if EVERY level-0 node got aggregated (aggregate_trivial_paths_
        // collapsed the whole tree right at the root), level_nodes_.back()
        // can be empty even though there's real scenario info to report
        // -- aggregated_leaves_ covers that case.
        return result;
    }

    const int nN = instance_.nN;
    const int nR = instance_.nR;

    // Effective leaves = actual last-level nodes PLUS every node
    // collapsed by build_tree() (see is_aggregated()): an aggregated
    // node is itself a "leaf" for reporting purposes -- its entire
    // subtree is proven w = 0 all the way down, regardless of how any
    // deeper job materializes, so there is exactly one scenario to
    // report for it, weighted by its own path_probability() (which
    // already equals the merged probability of every un-enumerated
    // root-to-leaf path beneath it).
    std::vector<int> effective_leaves = level_nodes_.back();
    effective_leaves.reserve(effective_leaves.size() + aggregated_leaves_.size());
    for (const auto& [node_index, prob] : aggregated_leaves_) {
        effective_leaves.push_back(node_index);
    }

    result.reserve(effective_leaves.size());

    for (int leaf : effective_leaves) {
        ScenarioSolution scen;
        scen.w.assign(nN, std::vector<std::vector<double>>(nN, std::vector<double>(nR, 0.0)));

        bool path_feasible = true;
        int current = leaf;

        // Walk leaf -> root, merging each ancestor subproblem's own
        // solved w into the dense tensor. Safe to sum/OR entries: each
        // agent i is active at exactly one level along this path, so no
        // two nodes on the walk can ever both set the same (i, j, r).
        while (current != -1) {
            if (is_aggregated(current)) {
                // No Subproblem here (or anywhere below, on this leaf's
                // own descent) -- known w = 0 throughout; just continue
                // walking up toward the root.
                current = tree_.nodes()[current].parent;
                continue;
            }

            auto it = subproblems_.find(current);
            if (it == subproblems_.end() || !it->second->get_solution().feasible) {
                // A node along this path never got a feasible solve --
                // this whole scenario has no coherent w to report. This
                // shouldn't happen for a converged tree (any such
                // infeasibility should already have produced a cut
                // upstream during solve()), but skip defensively rather
                // than reporting a partial/misleading tensor.
                path_feasible = false;
                break;
            }

            const auto& w = it->second->get_solution().w;
            for (int i = 0; i < nN; ++i) {
                for (int j = 0; j < nN; ++j) {
                    for (int r = 0; r < nR; ++r) {
                        if (w[i][j][r] > 0.5) {
                            scen.w[i][j][r] = 1.0;
                        }
                    }
                }
            }

            current = tree_.nodes()[current].parent;
        }

        if (!path_feasible) {
            continue;
        }

        scen.probability = tree_.path_probability(leaf);

        // gamma[r]: this leaf's realized materialization for every job,
        // reconstructed by walking the same parent chain (cumulative_gamma
        // returns job -> 0/1 for every job revealed along the path, which
        // -- since every job in the instance is revealed at exactly one
        // level along any root-to-leaf path -- covers every job r).
        scen.gamma.assign(nR, 0);
        const std::unordered_map<int, int> gamma_map = tree_.cumulative_gamma(leaf);
        for (const auto& [job, value] : gamma_map) {
            scen.gamma[job] = value;
        }

        result.push_back(std::move(scen));
    }

    return result;
}

void TreeSolver::release_all_environments() {
    for (auto& [node_index, sp] : subproblems_) {
        if (!sp->is_environment_released()) sp->release_environment();
    }
}

void TreeSolver::release_subtree(int node_index) {
    Subproblem* sp = find_subproblem(node_index);      // null for aggregated nodes
    if (sp != nullptr && !sp->is_environment_released()) sp->release_environment();
    auto it = children_of_.find(node_index);
    if (it == children_of_.end()) return;
    for (int c : it->second) release_subtree(c);
}

void TreeSolver::compute_prod_after() {
    const std::vector<LevelInfo>& levels = tree_.levels();
    const int num_levels = static_cast<int>(levels.size());
    prod_after_.assign(num_levels, 1.0);
    for (int L = num_levels - 2; L >= 0; --L) {
        double p = 1.0;
        for (int r : levels[L + 1].jobs) p *= instance_.p[r];
        prod_after_[L] = prod_after_[L + 1] * p;
    }
}
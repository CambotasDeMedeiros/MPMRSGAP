// tree_solver.cpp
// -----------------------------------------------------------------------
// See tree_solver.h for the chunked (one level-0 branch at a time) design.
// Everything inside a chunk -- process_forward / process_backward /
// classify_level / get_or_build / the Lagrangian cuts -- is the former
// whole-tree code with `tree_`, `level_nodes_`, `children_of_`, `s_of_node_`,
// `aggregated_leaves_` and `subproblems_` replaced by the chunk's own
// copies (c.tree, c.level_nodes, ...). The one deliberate change in the
// math is the pruning bound (see publish_lb_and_check_prune).
// -----------------------------------------------------------------------
#include "../include/tree_solver.h"
#include "../include/constants.h"
#include "../include/master_problem.h"
#include "../include/parallel_for.h"
#include "../include/lagrangian.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <tuple>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace {
    // Min-cost subset of jobs covering need[h] for every h. +inf if no cover exists (exact).
    // Node limit hit -> returns 0.0 (a valid, trivial lower bound: no cut is generated).
    double min_cost_cover(const std::vector<double>& cost, const std::vector<std::vector<double>>& use,
        const std::vector<double>& need) {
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
            if (++nodes > 200000) { limit = true; return; }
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

// -----------------------------------------------------------------------
// Chunk: everything that exists only while ONE level-0 branch is solved.
// Member order matters: `subproblems` is declared after `tree`, so on
// destruction every Subproblem (and its CPLEX environment) is released
// BEFORE the ScenarioTree they reference.
// -----------------------------------------------------------------------
struct TreeSolver::Chunk {
    int branch = 0;     // 0-indexed level-0 branch
    int threads = 1;    // within-level threads available to this chunk
    int root = -1;      // node index (in `tree`) of the level-0 node

    std::unique_ptr<ScenarioTree> tree;
    std::vector<std::vector<int>> level_nodes;
    std::unordered_map<int, std::vector<int>> children_of;
    std::unordered_map<int, int> s_of_node;
    std::unordered_map<int, double> aggregated_leaves;

    mutable std::mutex sp_mutex;   // guards structural access to `subproblems`
    std::unordered_map<int, std::unique_ptr<Subproblem>> subproblems;
};

TreeSolver::TreeSolver(const Instance& instance, ScenarioTree& tree)
    : instance_(instance), tree_(tree) {}

// -----------------------------------------------------------------------
// Trivial-path helpers (read-only after solve() has computed them)
// -----------------------------------------------------------------------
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

bool TreeSolver::node_within_capacity(const Chunk& c, int node_index) const {
    const ScenarioNode& node = c.tree->nodes()[node_index];
    const LevelInfo& lvl = c.tree->levels()[node.level_index];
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

bool TreeSolver::is_aggregated(const Chunk& c, int node_index) const {
    return c.aggregated_leaves.find(node_index) != c.aggregated_leaves.end();
}

Subproblem* TreeSolver::find_subproblem(const Chunk& c, int node_index) const {
    std::lock_guard<std::mutex> lock(c.sp_mutex);
    auto it = c.subproblems.find(node_index);
    return it == c.subproblems.end() ? nullptr : it->second.get();
}

int TreeSolver::num_children_of(const Chunk& c, int node_index) const {
    auto it = c.children_of.find(node_index);
    return it == c.children_of.end() ? 0 : static_cast<int>(it->second.size());
}

// -----------------------------------------------------------------------
// Chunk tree construction: the former build_tree(), for ONE branch.
// -----------------------------------------------------------------------
void TreeSolver::build_tree(Chunk& c) {
    const int num_levels = static_cast<int>(tree_.levels().size());
    const int m = static_cast<int>(tree_.levels()[0].jobs.size());
    const long long num_branches = 1LL << m;
    const long long mask = num_branches - 1 - c.branch;   // same order expand_level(0, {-1}) enumerates

    c.tree = std::make_unique<ScenarioTree>(instance_, tree_.x());
    c.tree->build_levels();
    c.level_nodes.assign(num_levels, {});

    // trivial_prefix[node] = true iff this node AND every ancestor back to
    // the root is baseline-safe (see tree_solver.h, "TRIVIAL PATHS").
    // trivial_prefix[-1] (before any level) is vacuously true.
    std::unordered_map<int, bool> trivial_prefix;
    trivial_prefix[-1] = true;

    std::vector<int> frontier = { -1 };   // the root
    for (int level_index = 0; level_index < num_levels; ++level_index) {
        if (deadline_passed()) {
            timed_out_ = true;
            abort_ = true;
            return;
        }

        if (level_index == 0) {
            // Only THIS chunk's level-0 node, not all 2^m of them.
            c.root = c.tree->expand_branch(0, -1, mask);
            c.level_nodes[0] = { c.root };
        }
        else {
            c.level_nodes[level_index] = c.tree->expand_level(level_index, frontier);
        }
        if (stats_) stats_->level(level_index).nodes_generated.add(static_cast<long long>(c.level_nodes[level_index].size()));

        if (!aggregate_trivial_paths_) {
            frontier = c.level_nodes[level_index];
            continue;
        }

        // Whether EVERY level strictly below this one is safe under its own
        // worst case, regardless of branch. Nothing below the last level.
        const bool future_always_safe =
            (level_index + 1 >= num_levels) ? true : suffix_safe_[level_index + 1];

        std::vector<int> next_frontier;
        next_frontier.reserve(c.level_nodes[level_index].size());

        for (int node_index : c.level_nodes[level_index]) {
            const int parent = c.tree->nodes()[node_index].parent;
            const bool parent_trivial = trivial_prefix.at(parent);
            const bool this_trivial = parent_trivial && node_within_capacity(c, node_index);
            trivial_prefix[node_index] = this_trivial;

            // Collapse (stop expanding) iff the path down to here has been
            // trivial the whole way AND every level below is guaranteed
            // trivial too. Never at the true last level (nothing to expand).
            if (this_trivial && future_always_safe && level_index != num_levels - 1) {
                const double prob = c.tree->path_probability(node_index);
                c.aggregated_leaves[node_index] = prob;
                if (stats_) stats_->level(level_index).nodes_aggregated.add();
                {
                    std::lock_guard<std::mutex> lock(io_mutex_);
                    ++agg_count_;
                    agg_prob_ += prob;
                }
            }
            else {
                next_frontier.push_back(node_index);
            }
        }

        frontier = next_frontier;
    }

    c.children_of.clear();
    for (int level_index = 0; level_index + 1 < num_levels; ++level_index) {
        for (int child : c.level_nodes[level_index + 1]) {
            const int parent = c.tree->nodes()[child].parent;
            c.children_of[parent].push_back(child);
        }
    }

    // s_of_node: 1-indexed position inside the chunk's own level list. At
    // level 0 it is the branch number (identical to the old numbering);
    // deeper it is local to the chunk (s = 1 is still "everything
    // materializes" under the chunk's first parent, per expand_level order).
    c.s_of_node.clear();
    c.s_of_node[c.root] = c.branch + 1;
    for (int level_index = 1; level_index < num_levels; ++level_index) {
        const std::vector<int>& nodes_at_level = c.level_nodes[level_index];
        for (std::size_t pos = 0; pos < nodes_at_level.size(); ++pos) {
            c.s_of_node[nodes_at_level[pos]] = static_cast<int>(pos) + 1;
        }
    }
}

// -----------------------------------------------------------------------
// Inbound bookkeeping (unchanged logic)
// -----------------------------------------------------------------------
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

TreeSolver::InboundMap TreeSolver::compute_inbound(const Chunk& c, int node_index) const {
    InboundMap result;
    int current = c.tree->nodes()[node_index].parent;
    while (current != -1) {
        const Subproblem* sp = find_subproblem(c, current);
        if (sp != nullptr) {
            result = merge_inbound(result, extract_inbound_from_solution(sp->get_solution()));
        }
        current = c.tree->nodes()[current].parent;
    }
    return result;
}

Subproblem& TreeSolver::get_or_build(Chunk& c, int node_index, int level_index, const InboundMap& inbound) {
    const int num_children = (level_index == last_subproblem_level_) ? 0 : num_children_of(c, node_index);
    const SubproblemId id{ c.tree->levels()[level_index].period, c.s_of_node.at(node_index) };

    Subproblem* existing = find_subproblem(c, node_index);
    if (existing == nullptr) {
        auto sp = std::make_unique<Subproblem>(
            instance_, *c.tree, id, node_index, num_children, inbound, tree_.x());
        sp->build();   // CPLEX model construction happens OUTSIDE the lock
        Subproblem& ref = *sp;
        {
            std::lock_guard<std::mutex> lock(c.sp_mutex);
            c.subproblems[node_index] = std::move(sp);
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
        // theta_t are lost; known, expected-to-be-rare limitation).
        auto fresh = std::make_unique<Subproblem>(
            instance_, *c.tree, id, node_index, num_children, inbound, tree_.x());
        fresh->build();
        Subproblem& ref = *fresh;
        std::unique_ptr<Subproblem> old;
        {
            std::lock_guard<std::mutex> lock(c.sp_mutex);
            old = std::move(c.subproblems[node_index]);
            c.subproblems[node_index] = std::move(fresh);
        }
        // `old` (and its CPLEX environment) is destroyed here, outside the lock.
        return ref;
    }

    sp.update_inbound_jobs(inbound);
    return sp;
}

// -----------------------------------------------------------------------
// Lagrangian cuts for the thetas of node_index's children (see lagrangian.h).
//
// For child ch (level L): relax the problem "node ch and everything below it, with every job
// revealed after level L materializing" -- agents of levels >= L, ch's own gamma at level L,
// gamma = 1 deeper, the exogenous inbound from ancestors (sp.inbound_jobs()) as constants and
// THIS node's own pushes into those agents (its w variables) left symbolic. Dualizing the
// capacity rows with lambda >= 0 (LP duals) gives a bound that is linear in this node's w:
//     theta_ch >= rho_hat * L(lambda | w)
// with rho_hat = path_probability(ch) * prod_{jobs revealed after level L} p_r. Built once per
// child; skipped for aggregated (zero-cost) children and for trivial nodes.
// (Body identical to the previous whole-tree version.)
// -----------------------------------------------------------------------
void TreeSolver::add_lagrangian_cuts_for_children(Chunk& c, int node_index, int level_index, Subproblem& sp) {
    if (sp.is_trivial()) {
        return;
    }
    auto kids_it = c.children_of.find(node_index);
    if (kids_it == c.children_of.end()) {
        return;
    }
    const std::vector<int>& kids = kids_it->second;

    const std::vector<LevelInfo>& levels = c.tree->levels();
    const int num_levels = static_cast<int>(levels.size());
    const int nN = instance_.nN;
    const int nH = instance_.nH;

    std::vector<int> owner(instance_.nR, -1);
    for (const LevelInfo& lvl : levels)
        for (std::size_t k = 0; k < lvl.jobs.size(); ++k) owner[lvl.jobs[k]] = lvl.job_owner[k];

    const auto& inbound = sp.inbound_jobs();

    for (int t = 0; t < static_cast<int>(kids.size()); ++t) {
        const int child = kids[t];
        if (is_aggregated(c, child) || sp.lagrangian_cut_attempted(t)) {
            continue;
        }
        sp.mark_lagrangian_cut_attempted(t);

        const ScenarioNode& cn = c.tree->nodes()[child];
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

        // Unknown part: every job revealed strictly after level L.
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

        std::vector<Subproblem::LagrangianEventCut> pending;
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

            const double rho_hat = c.tree->path_probability(child) * rz.prob;
            pending.push_back({ rho_hat, res.lambda, base_constant });
            }
        if (!pending.empty()) {
            sp.add_lagrangian_event_cuts(t, pending);
            if (stats_) stats_->level(level_index).lagrangian_cuts.add(static_cast<long long>(pending.size()));
        }
    }
}

// -----------------------------------------------------------------------
// Forward / backward passes (same logic, chunk-local data)
// -----------------------------------------------------------------------
void TreeSolver::process_forward(Chunk& c, int level_index) {
    const bool is_leaf = (level_index == last_subproblem_level_);
    decomp::LevelStats* ls = stats_ ? &stats_->level(level_index) : nullptr;
    decomp::ScopedTime level_wall(ls ? &ls->wall_ns : nullptr, nullptr);

    // Group this level's nodes BY PARENT. All siblings of one parent are
    // processed sequentially inside a single task, because an infeasible
    // child adds a no-good cut to (and resets) that shared parent -- no
    // other task may touch it meanwhile. The level-0 node has no parent
    // (parent == -1, nothing to cut), so it is its own group.
    std::vector<std::vector<int>> groups;
    {
        std::unordered_map<int, std::size_t> group_of_parent;
        for (int node_index : c.level_nodes[level_index]) {
            const int parent = c.tree->nodes()[node_index].parent;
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
        // make one of their children infeasible (their remaining children
        // are moot). Local to the group: a parent belongs to one group.
        std::unordered_set<int> parents_with_new_infeasibility;

        for (int node_index : groups[g]) {
            if (abort_ || deadline_passed()) {
                if (!abort_) { timed_out_ = true; abort_ = true; }
                return;
            }
            if (is_aggregated(c, node_index)) {
                continue;   // root of a proven fully-trivial subtree: nothing to solve
            }

            const int parent = c.tree->nodes()[node_index].parent;
            if (parent != -1 && parents_with_new_infeasibility.count(parent)) {
                continue;   // sibling under an already-cut parent -- skip entirely
            }

            // No valid CURRENT parent w* (parent never built, or its last
            // solve was infeasible) -> whatever this node computes is moot.
            Subproblem* parent_sp = nullptr;
            if (parent != -1) {
                parent_sp = find_subproblem(c, parent);
                if (parent_sp == nullptr || !parent_sp->get_solution().feasible) {
                    continue;
                }
            }

            Subproblem* existing = find_subproblem(c, node_index);
            const bool parent_final = (parent == -1) || (parent_sp != nullptr && parent_sp->converged);
            if (existing != nullptr && existing->converged && parent_final) {
                continue;
            }

            decomp::ScopedTime node_cpu(nullptr, ls ? &ls->cpu_ns : nullptr);   // thread cpu of this node's work
            const InboundMap inbound = compute_inbound(c, node_index);
            Subproblem* sp_ptr = nullptr;
            {
                decomp::ScopedTime build_time(ls ? &ls->build_ns : nullptr, nullptr);
                sp_ptr = &get_or_build(c, node_index, level_index, inbound);
            }
            Subproblem& sp = *sp_ptr;

            if (use_lagrangian_cuts_ && !is_leaf) {
                add_lagrangian_cuts_for_children(c, node_index, level_index, sp);
            }

            if (ls) { ls->forward_solves.add(); ls->subproblem_solves.add(); }
            //const bool ok = sp.solve();
            bool ok = sp.solve();
            if (ok && overassignment_cuts && !is_leaf) {
                for (int pass = 0; pass < maximum_over_assignment_passes && ok; ++pass) {
                    if (!add_overassignment_cuts_for_children(c, node_index, level_index, sp)) break;
                    if (ls) ls->subproblem_solves.add();
                    ok = sp.solve();
                }
            }
            if (!ok) {
                sp.converged = false;
                if (verbose_) {
                    std::lock_guard<std::mutex> lock(io_mutex_);
                    std::cout << "\tSubproblem (" << sp.id().i << ", " << sp.id().s << ") [forward, branch "
                        << c.branch + 1 << "]: INFEASIBLE";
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
            }
            else {
                sp.converged = false;   // children not (re)processed yet
            }

            if (verbose_) {
                std::lock_guard<std::mutex> lock(io_mutex_);
                std::cout << "\tSubproblem(" << sp.id().i << ", " << sp.id().s << ") [forward, branch "
                    << c.branch + 1 << "]: LB = " << sp.LB;
                if (is_leaf) {
                    std::cout << ", UB = " << sp.UB << ", converged = yes (leaf)\n";
                }
                else {
                    std::cout << ", not yet checked\n";
                }
            }
        }
        }, c.threads);
}

void TreeSolver::process_backward(Chunk& c, int level_index) {
    const std::vector<int>& nodes = c.level_nodes[level_index];
    decomp::LevelStats* ls = stats_ ? &stats_->level(level_index) : nullptr;
    decomp::ScopedTime level_wall(ls ? &ls->wall_ns : nullptr, nullptr);

    // Nodes of one level are independent here: each one modifies only its
    // own Subproblem and reads its children (one level deeper, untouched
    // during this pass).
    parallel_for(static_cast<int>(nodes.size()), [&](int idx) {
        const int node_index = nodes[idx];

        if (abort_ || deadline_passed()) {
            if (!abort_) { timed_out_ = true; abort_ = true; }
            return;
        }
        if (is_aggregated(c, node_index)) {
            return;   // no Subproblem exists for this node (or anything below it)
        }

        Subproblem* sp_ptr = find_subproblem(c, node_index);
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

        static const std::vector<int> no_kids;
        auto kids_it = c.children_of.find(node_index);
        const std::vector<int>& kids = (kids_it == c.children_of.end()) ? no_kids : kids_it->second;
        bool any_child_unresolved = false;   // infeasible, or not built/visited yet this round

        for (int t = 0; t < static_cast<int>(kids.size()); ++t) {
            if (is_aggregated(c, kids[t])) {
                continue;   // proven zero-cost subtree: no cut needed, and resolved
            }
            const Subproblem* child = find_subproblem(c, kids[t]);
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
        }

        double children_sum = 0.0;
        for (int child_index : kids) {
            if (is_aggregated(c, child_index)) {
                continue;   // proven zero-cost
            }
            const Subproblem* child = find_subproblem(c, child_index);
            if (child != nullptr && child->get_solution().feasible) {
                children_sum += child->get_objective_value();
            }
        }
        // UB from get_local_cost() (NOT LB itself): LB already contains
        // sum_t theta_t, only an ESTIMATE of these same children.
        sp.UB = std::min(sp.get_local_cost() + children_sum, sp.UB);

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
                std::cout << "\tSubproblem (" << sp.id().i << ", " << sp.id().s << ") [backward, branch "
                    << c.branch + 1 << "]: INFEASIBLE\n";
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
            sp.converged = std::abs(sp.UB - sp.LB) < EPS;
        }
        if (verbose_) {
            std::lock_guard<std::mutex> lock(io_mutex_);
            std::cout << "\tSubproblem (" << sp.id().i << ", " << sp.id().s << ") [backward, branch "
                << c.branch + 1 << "]: LB = " << sp.LB << ", UB = " << sp.UB
                << ", converged = " << (sp.converged ? "yes" : "no") << "\n";
        }
        }, c.threads);
}

TreeSolver::LevelStatus TreeSolver::classify_level(const Chunk& c, int level_index) const {
    bool any_pending = false;
    bool any_infeasible = false;

    // The true last level (leaves) has nothing below it to descend into.
    // Excluded when level_index == 0 so the single-period edge case still
    // falls through to level 0's own rule below.
    const bool is_true_last_level =
        level_index != 0 && level_index == static_cast<int>(c.level_nodes.size()) - 1;

    for (int node_index : c.level_nodes[level_index]) {
        if (is_aggregated(c, node_index)) {
            // Proven fully-trivial subtree: neither pending nor infeasible.
            continue;
        }

        auto it = c.subproblems.find(node_index);
        if (it == c.subproblems.end()) {
            // Unvisited: either genuinely never visited yet (real pending
            // work), or deliberately skipped because its parent has no
            // feasible subproblem right now (nothing to learn here until
            // the parent produces a new w*). At the true last level an
            // unvisited node is never a reason to push past it.
            const int parent = c.tree->nodes()[node_index].parent;
            bool blocked_by_ancestor = false;
            if (parent != -1) {
                auto parent_it = c.subproblems.find(parent);
                blocked_by_ancestor = (parent_it == c.subproblems.end())
                    || !parent_it->second->get_solution().feasible;
            }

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
        // Level 0 only: an infeasible node here means the WHOLE branch (and
        // with it x*) is infeasible -- no ancestor to cut. Done as soon as
        // EITHER everything is converged/infeasible, OR any node is infeasible.
        if (any_infeasible) {
            return LevelStatus::Converged;
        }
        return any_pending ? LevelStatus::Pending : LevelStatus::Converged;
    }

    return any_pending ? LevelStatus::Pending : LevelStatus::Converged;
}

// -----------------------------------------------------------------------
// Pruning
//
// Q_LB0 = sum over ALL branches of the best LB seen for that branch's root
// (0 for a branch with nothing yet -- recourse costs are >= 0, so this is a
// valid lower bound). f(x*) - Q_LB0 is then an upper bound on the objective
// attainable at x*; once it drops below master.LB - gap_tolerance, x* cannot
// beat the incumbent and every chunk is told to stop.
// -----------------------------------------------------------------------
bool TreeSolver::publish_lb_and_check_prune(Chunk& c) {
    const Subproblem* root = find_subproblem(c, c.root);
    double q_lb0 = 0.0;
    {
        std::lock_guard<std::mutex> lock(bound_mutex_);
        if (root != nullptr && std::isfinite(root->LB)) {
            lb0_[c.branch] = std::max(lb0_[c.branch], root->LB);   // LB only ever grows
        }
        for (double v : lb0_) q_lb0 += v;
    }

    const double x_upper_bound = master_objective_ - q_lb0;
    if (x_upper_bound < master_lb_ - gap_tolerance) {
        if (verbose_) {
            std::lock_guard<std::mutex> lock(io_mutex_);
            std::cout << "  Tree sweep pruned early: f(x*) - sum(LB) = "
                << x_upper_bound << " cannot beat master LB = " << master_lb_ << "\n";
        }
        pruned_ = true;
        abort_ = true;
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------
// The level-synchronized sweep of ONE chunk. Returns true iff it ran to
// completion (false: aborted by time limit / pruning / another chunk's
// infeasibility).
// -----------------------------------------------------------------------
bool TreeSolver::run_sweep(Chunk& c) {
    int current_level = 0;
    bool descending = true;

    while (true) {
        if (abort_ || timed_out_) {
            return false;
        }

        if (descending) {
            process_forward(c, current_level);
        }
        else {
            process_backward(c, current_level);
        }

        if (abort_ || timed_out_) {
            return false;
        }

        if (current_level == 0) {
            // Early pruning is checked every time the sweep is AT level 0
            // (initial descent into it and every re-ascent) -- both bounds
            // are valid at any point, not just at convergence.
            if (!publish_lb_and_check_prune(c)) {
                return false;
            }
        }

        const LevelStatus status = classify_level(c, current_level);

        if (status == LevelStatus::Pending && current_level < last_subproblem_level_) {
            // At least one node here still needs its children revisited.
            descending = true;
            ++current_level;
        }
        else {
            // Everything here is converged or (terminally) infeasible --
            // ascend, unless already at level 0: the chunk is done.
            if (current_level == 0) {
                break;
            }
            descending = false;
            --current_level;
        }
    }
    return true;
}

// -----------------------------------------------------------------------
// Compact leaf records, taken while the chunk is still alive
// -----------------------------------------------------------------------
void TreeSolver::collect_leaf_records(Chunk& c) {
    const int nN = instance_.nN;
    const int nR = instance_.nR;

    // Effective leaves = last-level nodes PLUS every collapsed node (an
    // aggregated node is itself a leaf for reporting: its whole subtree has
    // w = 0, so there is one scenario, weighted by its own path probability).
    std::vector<int> effective_leaves = c.level_nodes.back();
    effective_leaves.reserve(effective_leaves.size() + c.aggregated_leaves.size());
    for (const auto& [node_index, prob] : c.aggregated_leaves) {
        (void)prob;
        effective_leaves.push_back(node_index);
    }

    // moves of every node's own w, extracted once and shared by its leaves
    std::unordered_map<int, std::vector<std::array<int, 3>>> node_moves;
    auto moves_of = [&](int node_index) -> const std::vector<std::array<int, 3>>&{
        auto it = node_moves.find(node_index);
        if (it != node_moves.end()) return it->second;
        std::vector<std::array<int, 3>> moves;
        const Subproblem* sp = find_subproblem(c, node_index);
        const auto& w = sp->get_solution().w;
        for (int i = 0; i < nN; ++i)
            for (int j = 0; j < nN; ++j)
                for (int r = 0; r < nR; ++r)
                    if (w[i][j][r] > 0.5) moves.push_back({ i, j, r });
        return node_moves.emplace(node_index, std::move(moves)).first->second;
        };

    std::vector<LeafRecord>& out = leaf_records_[c.branch];
    out.reserve(effective_leaves.size());

    for (int leaf : effective_leaves) {
        LeafRecord rec;
        bool path_feasible = true;
        int current = leaf;

        // Walk leaf -> root merging each ancestor's own w (an agent is
        // active at exactly one level of a path, so entries never collide).
        while (current != -1) {
            if (is_aggregated(c, current)) {
                current = c.tree->nodes()[current].parent;
                continue;   // known w = 0 here
            }
            const Subproblem* sp = find_subproblem(c, current);
            if (sp == nullptr || !sp->get_solution().feasible) {
                path_feasible = false;
                break;
            }
            const auto& mv = moves_of(current);
            rec.moves.insert(rec.moves.end(), mv.begin(), mv.end());
            current = c.tree->nodes()[current].parent;
        }
        if (!path_feasible) {
            continue;
        }

        rec.probability = c.tree->path_probability(leaf);
        rec.gamma.assign(nR, 0);
        for (const auto& [job, value] : c.tree->cumulative_gamma(leaf)) {
            rec.gamma[job] = static_cast<signed char>(value);
        }
        out.push_back(std::move(rec));
    }
}

void TreeSolver::export_chunk(Chunk& c) const {
    if (export_dir_.empty()) {
        return;
    }
    for (const auto& [node_index, sp] : c.subproblems) {
        (void)node_index;
        const std::string filename = export_dir_ + "/" + export_prefix_ + "b" + std::to_string(c.branch + 1)
            + "_sp_i" + std::to_string(sp->id().i) + "_s" + std::to_string(sp->id().s) + ".lp";
        sp->export_model(filename);
    }
}

// -----------------------------------------------------------------------
// One chunk, start to finish. The Chunk (tree, Subproblems, CPLEX
// environments) is freed when this function returns.
// -----------------------------------------------------------------------
void TreeSolver::solve_branch(int branch, int threads) {
    if (abort_) {
        return;   // time limit, pruning, or another branch already proved x* infeasible
    }

    Chunk c;
    c.branch = branch;
    c.threads = threads;

    TreeBranchResult& res = branch_results_[branch];
    res.s0 = branch + 1;

    build_tree(c);
    if (abort_ || timed_out_) {
        return;
    }
    res.gamma = c.tree->nodes()[c.root].gamma;

    if (is_aggregated(c, c.root)) {
        // The whole branch is a proven zero-cost subtree: nothing to build.
        res.evaluated = true;
        res.aggregated = true;
        res.feasible = true;
        res.objective_value = 0.0;
        if (collect_scenarios_) collect_leaf_records(c);
        return;
    }

    if (!run_sweep(c)) {
        return;   // aborted; solve() decides the status from the shared flags
    }

    export_chunk(c);

    // Same rule as the old runner's scan over every subproblem.
    bool infeasible = false;
    for (const auto& [node_index, sp] : c.subproblems) {
        (void)node_index;
        if (!sp->get_solution().feasible) {
            infeasible = true;
            break;
        }
    }

    res.evaluated = true;
    if (infeasible) {
        res.feasible = false;
        any_infeasible_ = true;
        abort_ = true;   // x* is infeasible: no point finishing the other branches
        return;
    }

    const Subproblem* root = find_subproblem(c, c.root);
    // Each Subproblem's objective already equals rho * total recourse cost
    // from that node onward (see the derivation in the original header).
    res.feasible = true;
    res.objective_value = root->get_objective_value();
    if (collect_scenarios_) collect_leaf_records(c);

    // After solving this branch to optimality, check the sweep rule:
    // f(x*) - sum(LBs of branches solved so far) < master.LB?
    // If yes, x* is proven to be dominated even without solving remaining branches.
    if (!publish_lb_and_check_prune(c)) {
        // x* is dominated. Don't bother with remaining branches;
        // abort_ and pruned_ flags are already set, solve() will return PrunedByLB
        return;
    }
}

// -----------------------------------------------------------------------
// Entry point
// -----------------------------------------------------------------------
TreeSolverResult TreeSolver::solve(const MasterProblem& master, bool verbose) {
    verbose_ = verbose;
    timed_out_ = false;
    abort_ = false;
    any_infeasible_ = false;
    pruned_ = false;
    agg_count_ = 0;
    agg_prob_ = 0.0;

    const int num_levels = static_cast<int>(tree_.levels().size());
    // Every period gets a subproblem, INCLUDING the last one: the master's
    // capacity constraint on the last-period agent only bounds its
    // originally assigned jobs, not jobs reassigned INTO it later.
    last_subproblem_level_ = num_levels - 1;

    if (stats_) stats_->init_levels(num_levels);   // single-threaded, before any parallel section
    if (aggregate_trivial_paths_) compute_suffix_safe();
    if (use_lagrangian_cuts_) compute_prod_after();

    // f(x*) only: the master's objective also contains -sum(theta), which the
    // Lagrangian cuts keep > 0, so using it would double count recourse.
    master_objective_ = 0.0;
    {
        const auto& x = tree_.x();
        for (int i = 0; i < instance_.nN; ++i)
            for (int r = 0; r < instance_.nR; ++r)
                if (x[i][r] > 0.5) master_objective_ += instance_.a[i][r];
    }
    master_lb_ = master.LB;

    const int m = static_cast<int>(tree_.levels()[0].jobs.size());
    if (m > 20) {
        throw std::runtime_error("TreeSolver: " + std::to_string(m) + " jobs revealed at level 0 -> 2^m level-0 branches overflow.");
    }
    const int num_branches = 1 << m;

    branch_results_.assign(num_branches, TreeBranchResult{});
    lb0_.assign(num_branches, 0.0);
    leaf_records_.clear();
    if (collect_scenarios_) leaf_records_.resize(num_branches);

    // Thread budget: `outer` branches at once, each with `inner` threads for
    // its own within-level parallelism; outer * inner <= total.
    const int total_threads = std::max(1, worker_threads);
    const int outer = std::min(total_threads, num_branches);
    const int inner = std::max(1, total_threads / outer);

    parallel_for(num_branches, [&](int b) { solve_branch(b, inner); }, outer);

    if (timed_out_) {
        return TreeSolverResult{ TreeSolverStatus::TimeLimit, 0.0, false };
    }
    if (any_infeasible_) {
        return TreeSolverResult{ TreeSolverStatus::Converged, 0.0, true };
    }
    if (pruned_) {
        return TreeSolverResult{ TreeSolverStatus::PrunedByLB, 0.0, false };
    }

    double total = 0.0;
    for (const TreeBranchResult& r : branch_results_) {
        if (r.evaluated && r.feasible) {
            total += r.objective_value;   // already rho-weighted: no extra weighting
        }
    }

    if (verbose_ && aggregate_trivial_paths_ && agg_count_ > 0) {
        std::cout << "  [aggregate_trivial_paths] collapsed " << agg_count_
            << " fully-trivial subtree(s) into single zero-cost leaves, covering "
            << agg_prob_ << " probability mass (no branching expanded below them).\n";
    }

    return TreeSolverResult{ TreeSolverStatus::Converged, total, false };
}

std::vector<ScenarioSolution> TreeSolver::per_scenario_solutions() const {
    std::vector<ScenarioSolution> result;
    if (leaf_records_.empty()) {
        return result;   // collect_scenarios was off, or solve() never ran
    }

    const int nN = instance_.nN;
    const int nR = instance_.nR;

    std::size_t total = 0;
    for (const auto& branch_records : leaf_records_) total += branch_records.size();
    result.reserve(total);

    for (const auto& branch_records : leaf_records_) {
        for (const LeafRecord& rec : branch_records) {
            ScenarioSolution scen;
            scen.w.assign(nN, std::vector<std::vector<double>>(nN, std::vector<double>(nR, 0.0)));
            for (const auto& mv : rec.moves) {
                scen.w[mv[0]][mv[1]][mv[2]] = 1.0;
            }
            scen.probability = rec.probability;
            scen.gamma.assign(rec.gamma.begin(), rec.gamma.end());
            result.push_back(std::move(scen));
        }
    }
    return result;
}

bool TreeSolver::add_overassignment_cuts_for_children(Chunk& c, int node_index, int level_index, Subproblem& sp) {
    if (sp.is_trivial() || !sp.get_solution().feasible) return false;
    auto kids_it = c.children_of.find(node_index);
    if (kids_it == c.children_of.end()) return false;
    const std::vector<int>& kids = kids_it->second;

    const std::vector<LevelInfo>& levels = c.tree->levels();
    const int num_levels = static_cast<int>(levels.size());
    const int nN = instance_.nN, nR = instance_.nR, nH = instance_.nH;
    const double inf = std::numeric_limits<double>::infinity();
    const auto& w = sp.get_solution().w;
    bool added = false;

    auto count = [&](bool created) {
        if (created && stats_) stats_->level(level_index).overassign_cuts.add();
        return created;
        };

    for (int t = 0; t < static_cast<int>(kids.size()); ++t) {
        const int child = kids[t];
        if (is_aggregated(c, child)) continue;
        const ScenarioNode& cn = c.tree->nodes()[child];
        const LevelInfo& lvl = levels[cn.level_index];
        const double rho = c.tree->path_probability(child);

        for (int i : lvl.agents) {
            std::vector<int> pushed;                       // jobs this node pushes into i
            for (int k = 0; k < nN; ++k)
                if (k != i)
                    for (int r = 0; r < nR; ++r)
                        if (w[k][i][r] > 0.5) pushed.push_back(r);
            if (pushed.empty()) continue;

            std::vector<int> targets;                      // eligible targets of i at the child
            for (int j : lvl.agents) if (j != i) targets.push_back(j);
            for (int li = cn.level_index + 1; li < num_levels; ++li)
                for (int a : levels[li].agents) targets.push_back(a);

            // movable jobs: i's own jobs at the child's level that materialize there
            std::vector<double> cost;
            std::vector<std::vector<double>> use;
            for (std::size_t k = 0; k < lvl.jobs.size(); ++k) {
                if (lvl.job_owner[k] != i || cn.gamma[k] == 0 || targets.empty()) continue;
                const int r = lvl.jobs[k];
                double cmin = inf;
                for (int j : targets) cmin = std::min(cmin, static_cast<double>(instance_.c[i][j][r]));
                cost.push_back(cmin);
                std::vector<double> u(nH);
                for (int h = 0; h < nH; ++h) u[h] = instance_.q[i][h][r];
                use.push_back(std::move(u));
            }

            const std::vector<double>& xi_i = cn.xi.at(i);
            auto penalty = [&](const std::vector<int>& I) -> double {
                std::vector<double> need(nH, 0.0);
                bool any = false;
                for (int h = 0; h < nH; ++h) {
                    double load = xi_i[h];                 // exogenous inbound deliberately omitted (E = empty)
                    for (int r : I) load += instance_.q[i][h][r];
                    need[h] = std::max(0.0, load - instance_.Q[i][h]);
                    if (need[h] > EPS) any = true;
                }
                if (!any) return 0.0;
                return min_cost_cover(cost, use, need);
                };

            const double P = penalty(pushed);
            if (P <= 0.0) continue;

            std::vector<int> minimal = pushed;             // greedy: drop jobs while the status is preserved
            if (std::isinf(P)) {
                for (int r : pushed) {
                    std::vector<int> trial;
                    for (int s : minimal) if (s != r) trial.push_back(s);
                    if (std::isinf(penalty(trial))) minimal = std::move(trial);
                }
                added |= count(sp.add_inbound_infeasibility_cut(i, minimal));
                continue;
            }
            added |= count(sp.add_inbound_penalty_cut(t, i, pushed, rho * P));
            for (int r : pushed) {
                std::vector<int> trial;
                for (int s : minimal) if (s != r) trial.push_back(s);
                if (penalty(trial) > 0.0) minimal = std::move(trial);
            }
            if (minimal.size() < pushed.size())
                added |= count(sp.add_inbound_penalty_cut(t, i, minimal, rho * penalty(minimal)));
        }
    }
    return added;
}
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

#include <cmath>
#include <iostream>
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

TreeSolver::InboundMap TreeSolver::compute_inbound(int node_index) const {
    InboundMap result;
    int current = tree_.nodes()[node_index].parent;
    while (current != -1) {
        auto it = subproblems_.find(current);
        if (it != subproblems_.end()) {
            result = merge_inbound(result, extract_inbound_from_solution(it->second->get_solution()));
        }
        current = tree_.nodes()[current].parent;
    }
    return result;
}

Subproblem& TreeSolver::get_or_build(int node_index, int level_index, const InboundMap& inbound) {
    const int num_children = (level_index == last_subproblem_level_)
        ? 0
        : static_cast<int>(children_of_[node_index].size());
    const SubproblemId id{ tree_.levels()[level_index].period, s_of_node_.at(node_index) };

    auto it = subproblems_.find(node_index);
    if (it == subproblems_.end()) {
        auto sp = std::make_unique<Subproblem>(
            instance_, tree_, id, node_index, num_children, inbound, tree_.x());
        sp->build();
        Subproblem& ref = *sp;
        subproblems_[node_index] = std::move(sp);
        return ref;
    }

    Subproblem& sp = *it->second;

    if (sp.is_trivial()) {
        if (inbound.empty()) {
            return sp;   // nothing changed, reuse as-is
        }
        // Trivial subproblems have no capacity constraints to update
        // incrementally (see subproblem.h/update_inbound_jobs doc) --
        // rebuild from scratch. Any cuts already on this node's own
        // theta_t are lost here; flagged as a known, expected-to-be-rare
        // limitation in tree_solver.h's class comment.
        auto fresh = std::make_unique<Subproblem>(
            instance_, tree_, id, node_index, num_children, inbound, tree_.x());
        fresh->build();
        Subproblem& ref = *fresh;
        subproblems_[node_index] = std::move(fresh);
        return ref;
    }

    sp.update_inbound_jobs(inbound);
    return sp;
}

void TreeSolver::process_forward(int level_index) {
    const bool is_leaf = (level_index == last_subproblem_level_);

    // Parents whose current w* has already been shown, THIS pass, to
    // make one of their children infeasible. Once that happens, a
    // no-good cut ruling out that w* is added to the parent immediately
    // -- so any REMAINING sibling under that same parent is moot: no
    // matter what it reports, the parent's w* is being cut away and will
    // need to be re-solved before any of its children matter again.
    std::unordered_set<int> parents_with_new_infeasibility;

    for (int node_index : level_nodes_[level_index]) {
        if (deadline_passed()) {
            timed_out_ = true;
            return;
        }
        if (is_aggregated(node_index)) {
            // Root of a proven fully-trivial subtree -- no Subproblem
            // was ever built for it and none of its (unenumerated)
            // descendants exist. Nothing to solve; treated as an
            // already-converged, zero-cost leaf everywhere else.
            continue;
        }

        const int parent = tree_.nodes()[node_index].parent;
        if (parent != -1 && parents_with_new_infeasibility.count(parent)) {
            continue;   // sibling under an already-cut parent -- skip entirely, no build/solve
        }

        // Same "nothing new to learn here" principle as skipping an
        // already-converged node below, applied to the infeasible case:
        // if this node's parent has no subproblem at all (never built,
        // or itself skipped for this exact same reason -- the check
        // propagates transitively down the tree) or its parent's last
        // solve was infeasible, there is no valid CURRENT parent w* to
        // derive this node's inbound_jobs from. Whatever this node
        // would compute is moot anyway: the parent's w* that would have
        // produced it is already slated to change (a no-good cut rules
        // it out wherever that infeasibility was first discovered), so
        // building/solving this node now just gets thrown away the
        // moment the parent re-solves. Skip the whole subtree beneath an
        // infeasible node until its parent actually becomes feasible
        // again with a new w*.
        if (parent != -1) {
            auto parent_it = subproblems_.find(parent);
            if (parent_it == subproblems_.end() || !parent_it->second->get_solution().feasible) {
                continue;
            }
        }

        auto existing = subproblems_.find(node_index);
        if (existing != subproblems_.end() && existing->second->converged) {
            continue;   // already converged -- skip re-solving entirely
        }

        const InboundMap inbound = compute_inbound(node_index);
        Subproblem& sp = get_or_build(node_index, level_index, inbound);

        bool ok = sp.solve();
        if (!ok) {
            sp.converged = false;
            if (verbose_) {
                std::cout << "\tSubproblem (" << sp.id().i << ", " << sp.id().s << ") [forward]: INFEASIBLE";
                if (is_leaf) {
                    std::cout << " (leaf)";
                }
                std::cout << "\n";
            }

            // This child's infeasibility depends only on which jobs the
            // PARENT pushed where (its w*), not on anything else -- so
            // that w* can never work for this child and must be ruled
            // out at the parent immediately, regardless of what any
            // other sibling under it would report.
            if (parent != -1) {
                auto parent_it = subproblems_.find(parent);
                if (parent_it != subproblems_.end() && parent_it->second->get_solution().feasible) {
                    parent_it->second->add_no_good_cut();
                    parent_it->second->converged = false;   // this w* is no longer trustworthy
                    parent_it->second->LB = -std::numeric_limits<double>::infinity();;
                    parent_it->second->UB = std::numeric_limits<double>::infinity();;
                    parents_with_new_infeasibility.insert(parent);
                }
            }
            // parent == -1 means node_index is itself at level 0: an
            // infeasible level-0 node means the WHOLE TREE is infeasible
            // under the current master solution x -- there is no
            // Subproblem "parent" here to cut; that would instead be a
            // feasibility cut on MASTER's x, which is outside
            // TreeSolver's scope (it only ever sees x, not the
            // MasterProblem object). Not handled automatically here --
            // flagged as a known follow-up.
            continue;
        }

        sp.LB = sp.get_objective_value();

        if (is_leaf) {
            // No recourse left, no theta_t at all -- this solve's
            // objective already IS the exact cost.
            sp.UB = sp.LB;
            sp.converged = true;
            if (release_converged_environments_) {
                sp.release_environment();
            }
            if (sp.converged && release_converged_environments_) {
                sp.release_environment();
            }
        }
        else {
            // Can't know yet -- this level's children haven't been
            // (re)processed this round, so there's nothing to compare
            // this solve's theta_t estimates against.
            sp.converged = false;
        }

        if (verbose_) {
            std::cout << "\tSubproblem(" << sp.id().i << ", " << sp.id().s << ") [forward]: " << " LB = " << sp.LB;
            if (is_leaf) {
                std::cout << ", UB = " << sp.UB << ", converged = yes (leaf)\n";
            }
            else {
                std::cout << ", not yet checked\n";
            }
        }
    }
}

void TreeSolver::process_backward(int level_index) {
    for (int node_index : level_nodes_[level_index]) {
        if (deadline_passed()) {
            timed_out_ = true;
            return;
        }
        if (is_aggregated(node_index)) {
            // No Subproblem exists for this node (or anything below
            // it) -- nothing to re-solve or cut here.
            continue;
        }

        auto sp_it = subproblems_.find(node_index);
        if (sp_it == subproblems_.end()) {
            // Never built -- blocked by an infeasible ancestor at the time
            // process_forward ran on this level (see classify_level's
            // blocked_by_ancestor handling). Nothing to backward-process
            // yet; it'll get built once the ancestor becomes feasible
            // again and this level is redescended into.
            continue;
        }

        Subproblem& sp = *subproblems_.at(node_index);   // must already exist (built in a forward pass)

        if (sp.converged) {
            continue;   // already good -- skip re-solving, stays converged
        }
        if (!sp.get_solution().feasible) {
            // Infeasible: terminal from this level's point of view. Its
            // only possible fix is an ancestor picking a different w*
            // upstream, which already triggered add_no_good_cut() (and
            // an immediate LB/UB/converged reset) wherever this was
            // first discovered, back in process_forward. Nothing here
            // could change that conclusion, so skip entirely.
            continue;
        }

        const std::vector<int>& kids = children_of_[node_index];
        bool any_child_unresolved = false;   // infeasible, or not built/visited yet this round

        for (int t = 0; t < static_cast<int>(kids.size()); ++t) {
            if (is_aggregated(kids[t])) {
                // Proven fully-trivial subtree: its true optimal value
                // is exactly 0, already matching theta_t's own default
                // lower bound of 0 -- no cut needed, and it's resolved
                // (not "unresolved"), so leave any_child_unresolved
                // alone here.
                continue;
            }
            auto child_it = subproblems_.find(kids[t]);
            if (child_it == subproblems_.end()) {
                any_child_unresolved = true;   // not visited yet this round -- unknown
                continue;
            }
            if (child_it->second->get_solution().feasible) {
                sp.add_optimality_cut(t, child_it->second->get_objective_value(), child_it->second->get_solution().w);
            }
            else {
                any_child_unresolved = true;
                // No optimality cut derivable from an infeasible child.
                // The no-good cut ruling out the w* that produced this
                // was already added directly to sp back in
                // process_forward, the moment this was discovered.
            }
        }

        bool ok = sp.solve();

        if (!ok) {
            // Became infeasible after adding this round's cuts. Reset
            // fully (not just converged) -- same principle as
            // process_forward's infeasible branch: stale LB/UB must
            // never survive past the point where they stopped being
            // trustworthy.
            sp.converged = false;
            sp.LB = -std::numeric_limits<double>::infinity();
            sp.UB = std::numeric_limits<double>::infinity();
            if (verbose_) {
                std::cout << "\tSubproblem (" << sp.id().i << ", " << sp.id().s << ") [backward]: INFEASIBLE\n";
            }
            continue;
        }

        // --- Bookkeeping: settled fully, in one block, before any print ---
        sp.LB = sp.get_objective_value();

        if (any_child_unresolved) {
            // At least one branch under this node's CURRENT w* has no
            // complete, trustworthy cost -- either genuinely infeasible
            // for this w*, or simply not (re)solved yet. This node's
            // true total cost is therefore UNKNOWN, never "whatever the
            // feasible children happen to sum to." Force
            // non-convergence regardless of any numeric coincidence
            // between LB and a partial sum, and mark UB explicitly
            // unknown so nothing downstream mistakes it for a real
            // bound.
            sp.UB = std::numeric_limits<double>::infinity();
            sp.converged = false;
        }
        else {
            double children_sum = 0.0;
            for (int child_index : kids) {
                if (is_aggregated(child_index)) {
                    continue;   // proven zero-cost -- contributes nothing
                }
                auto child_it = subproblems_.find(child_index);
                if (child_it != subproblems_.end() && child_it->second->get_solution().feasible) {
                    children_sum += child_it->second->get_objective_value();
                }
            }
            // UB built from get_local_cost() (NOT LB itself) to avoid
            // double-counting: LB already contains sum_t theta_t, which
            // is itself just an ESTIMATE of the same children being
            // summed here from their real solved values.
            sp.UB = sp.get_local_cost() + children_sum;
            sp.converged = std::abs(sp.UB - sp.LB) < EPS;
        }

        if (sp.converged && release_converged_environments_) {
            sp.release_environment();
        }

        // --- Report: reads only already-finalized fields ---
        if (verbose_) {
            std::cout << "\tSubproblem (" << sp.id().i << ", " << sp.id().s
                << ") [backward]: LB = " << sp.LB << ", UB = " << sp.UB
                << ", converged = " << (sp.converged ? "yes" : "no") << "\n";
        }
    }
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

    // Read once, up front: master must not be re-solved (which would
    // change get_solution()/LB/UB out from under this call) between
    // when the caller built `tree` from master's x and this call --
    // see the doc comment on this overload in tree_solver.h.
    const double master_objective = master.get_solution().objective_value;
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
            //std::cout << "Decision: descending \n";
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
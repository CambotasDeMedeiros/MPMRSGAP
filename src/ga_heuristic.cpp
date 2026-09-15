// ga_recourse.cpp
// -----------------------------------------------------------------------
// See ga_recourse.h for the design rationale (non-anticipativity via
// per-node solving, "infinite" target capacity, trivial-node skipping,
// the rho-weighted total-cost identity, and the bounded-backtracking /
// penalty-fallback mechanism for structurally infeasible nodes).
// -----------------------------------------------------------------------
#include "../include/ga_heuristic.h"
#include "../include/constants.h"

#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace ga_recourse {

    // ------------------------------------------------------------------
    // GA building blocks -- same structure as ga.cpp/ga.h, adapted to
    // this namespace's Instance/Solution and taking an explicit RNG
    // (instead of a global one) so many small instances can be solved
    // independently/reproducibly, one per scenario-tree node.
    // ------------------------------------------------------------------

    bool is_feasible(const Instance& inst, const Solution& sol) {
        std::vector<std::vector<double>> used(inst.m, std::vector<double>(inst.k, 0.0));
        for (int j = 0; j < inst.n; ++j) {
            const int a = sol.assign[j];
            if (a < 0 || a >= inst.m) return false;
            for (int h = 0; h < inst.k; ++h) used[a][h] += inst.use[a][j][h];
        }
        for (int a = 0; a < inst.m; ++a)
            for (int h = 0; h < inst.k; ++h)
                if (used[a][h] > inst.cap[a][h] + EPS) return false;
        return true;
    }

    double calculate_penalty(const Instance& inst, const Solution& sol, double penalty_factor) {
        std::vector<std::vector<double>> used(inst.m, std::vector<double>(inst.k, 0.0));
        for (int j = 0; j < inst.n; ++j) {
            const int a = sol.assign[j];
            for (int h = 0; h < inst.k; ++h) used[a][h] += inst.use[a][j][h];
        }
        double penalty = 0.0;
        for (int a = 0; a < inst.m; ++a) {
            for (int h = 0; h < inst.k; ++h) {
                const double violation = used[a][h] - inst.cap[a][h];
                if (violation > 0.0) penalty += violation;
            }
        }
        return penalty_factor * penalty;
    }

    Solution semi_greedy(const Instance& inst, std::mt19937_64& rng, double alpha) {
        Solution sol;
        sol.assign.assign(inst.n, -1);
        sol.cost = 0.0;

        std::vector<std::vector<double>> remaining = inst.cap;

        for (int j = 0; j < inst.n; ++j) {
            std::vector<std::pair<double, int>> candidates;   // (cost, agent), feasible only
            int least_violation_agent = -1;
            double least_violation = std::numeric_limits<double>::infinity();

            for (int a = 0; a < inst.m; ++a) {
                bool feasible = true;
                double violation = 0.0;
                for (int h = 0; h < inst.k; ++h) {
                    const double excess = inst.use[a][j][h] - remaining[a][h];
                    if (excess > 0.0) { feasible = false; violation += excess; }
                }
                if (feasible) candidates.emplace_back(inst.cost[a][j], a);
                if (violation < least_violation) { least_violation = violation; least_violation_agent = a; }
            }

            int chosen;
            if (!candidates.empty()) {
                double best = std::numeric_limits<double>::infinity();
                double worst = -std::numeric_limits<double>::infinity();
                for (const auto& c : candidates) { best = std::min(best, c.first); worst = std::max(worst, c.first); }
                const double threshold = best + alpha * (worst - best);

                std::vector<int> rcl;
                for (const auto& c : candidates) if (c.first <= threshold) rcl.push_back(c.second);

                std::uniform_int_distribution<int> pick(0, static_cast<int>(rcl.size()) - 1);
                chosen = rcl[pick(rng)];
            }
            else {
                chosen = least_violation_agent;
            }

            sol.assign[j] = chosen;
            sol.cost += inst.cost[chosen][j];
            for (int h = 0; h < inst.k; ++h) remaining[chosen][h] -= inst.use[chosen][j][h];
        }

        sol.cost += calculate_penalty(inst, sol);
        return sol;
    }

    Solution random_construct(const Instance& inst, std::mt19937_64& rng) {
        Solution sol;
        sol.assign.assign(inst.n, -1);
        sol.cost = 0.0;

        std::vector<std::vector<double>> remaining = inst.cap;

        for (int j = 0; j < inst.n; ++j) {
            std::vector<int> feasible;
            int least_violation_agent = -1;
            double least_violation = std::numeric_limits<double>::infinity();

            for (int a = 0; a < inst.m; ++a) {
                bool ok = true;
                double violation = 0.0;
                for (int h = 0; h < inst.k; ++h) {
                    const double excess = inst.use[a][j][h] - remaining[a][h];
                    if (excess > 0.0) { ok = false; violation += excess; }
                }
                if (ok) feasible.push_back(a);
                if (violation < least_violation) { least_violation = violation; least_violation_agent = a; }
            }

            int chosen;
            if (!feasible.empty()) {
                std::uniform_int_distribution<int> dist(0, static_cast<int>(feasible.size()) - 1);
                chosen = feasible[dist(rng)];
            }
            else {
                chosen = least_violation_agent;
            }

            sol.assign[j] = chosen;
            sol.cost += inst.cost[chosen][j];
            for (int h = 0; h < inst.k; ++h) remaining[chosen][h] -= inst.use[chosen][j][h];
        }

        sol.cost += calculate_penalty(inst, sol);
        return sol;
    }

    void shift_local_search(const Instance& inst, Solution& sol, int max_passes) {
        std::vector<std::vector<double>> remaining = inst.cap;
        for (int j = 0; j < inst.n; ++j) {
            const int a = sol.assign[j];
            for (int h = 0; h < inst.k; ++h) remaining[a][h] -= inst.use[a][j][h];
        }

        for (int pass = 0; pass < max_passes; ++pass) {
            bool improved = false;

            for (int j = 0; j < inst.n; ++j) {
                const int old_agent = sol.assign[j];
                int best_agent = -1;
                double best_delta = -EPS;   // only accept strictly improving moves

                for (int a = 0; a < inst.m; ++a) {
                    if (a == old_agent) continue;

                    bool feasible = true;
                    for (int h = 0; h < inst.k; ++h) {
                        if (inst.use[a][j][h] > remaining[a][h]) { feasible = false; break; }
                    }
                    if (!feasible) continue;

                    const double delta = inst.cost[a][j] - inst.cost[old_agent][j];
                    if (delta < best_delta) { best_delta = delta; best_agent = a; }
                }

                if (best_agent != -1) {
                    for (int h = 0; h < inst.k; ++h) {
                        remaining[old_agent][h] += inst.use[old_agent][j][h];
                        remaining[best_agent][h] -= inst.use[best_agent][j][h];
                    }
                    sol.assign[j] = best_agent;
                    sol.cost += best_delta;
                    improved = true;
                }
            }

            if (!improved) break;
        }
    }

    void swap_local_search(const Instance& inst, Solution& sol, int max_passes) {
        std::vector<std::vector<double>> remaining = inst.cap;
        for (int j = 0; j < inst.n; ++j) {
            const int a = sol.assign[j];
            for (int h = 0; h < inst.k; ++h) remaining[a][h] -= inst.use[a][j][h];
        }

        for (int pass = 0; pass < max_passes; ++pass) {
            bool improved = false;

            for (int j1 = 0; j1 < inst.n; ++j1) {
                const int a1 = sol.assign[j1];
                int best_partner = -1;
                double best_delta = -EPS;

                for (int j2 = 0; j2 < inst.n; ++j2) {
                    if (j2 == j1) continue;
                    const int a2 = sol.assign[j2];
                    if (a2 == a1) continue;

                    bool feasible = true;
                    for (int h = 0; h < inst.k; ++h) {
                        const double new_a1 = remaining[a1][h] + inst.use[a1][j1][h] - inst.use[a1][j2][h];
                        const double new_a2 = remaining[a2][h] + inst.use[a2][j2][h] - inst.use[a2][j1][h];
                        if (new_a1 < 0.0 || new_a2 < 0.0) { feasible = false; break; }
                    }
                    if (!feasible) continue;

                    const double delta = (inst.cost[a1][j2] + inst.cost[a2][j1])
                        - (inst.cost[a1][j1] + inst.cost[a2][j2]);
                    if (delta < best_delta) { best_delta = delta; best_partner = j2; }
                }

                if (best_partner != -1) {
                    const int j2 = best_partner;
                    const int a2 = sol.assign[j2];
                    for (int h = 0; h < inst.k; ++h) {
                        remaining[a1][h] += inst.use[a1][j1][h] - inst.use[a1][j2][h];
                        remaining[a2][h] += inst.use[a2][j2][h] - inst.use[a2][j1][h];
                    }
                    sol.assign[j1] = a2;
                    sol.assign[j2] = a1;
                    sol.cost += best_delta;
                    improved = true;
                }
            }

            if (!improved) break;
        }
    }

    Solution uniform_crossover(const Instance& inst, const Solution& p1, const Solution& p2, std::mt19937_64& rng) {
        Solution child;
        child.assign.resize(inst.n);
        std::bernoulli_distribution choose_first(0.5);
        for (int j = 0; j < inst.n; ++j) {
            child.assign[j] = choose_first(rng) ? p1.assign[j] : p2.assign[j];
        }
        return child;
    }

    void mutate(const Instance& inst, Solution& sol, std::mt19937_64& rng, double mutation_rate) {
        std::uniform_real_distribution<double> chance(0.0, 1.0);
        std::uniform_int_distribution<int> job_dist(0, inst.n - 1);
        std::uniform_int_distribution<int> agent_dist(0, inst.m - 1);

        if (chance(rng) < mutation_rate) {
            const int job = job_dist(rng);
            sol.assign[job] = agent_dist(rng);
            sol.cost = 0.0;   // invalid until repair()/cost recompute
        }
    }

    void repair(const Instance& inst, Solution& sol, std::mt19937_64& rng) {
        std::vector<std::vector<double>> remaining = inst.cap;
        for (int j = 0; j < inst.n; ++j) {
            const int a = sol.assign[j];
            for (int h = 0; h < inst.k; ++h) remaining[a][h] -= inst.use[a][j][h];
        }

        bool changed = true;
        while (changed) {
            changed = false;

            for (int agent = 0; agent < inst.m; ++agent) {
                bool overloaded = false;
                for (int h = 0; h < inst.k; ++h) {
                    if (remaining[agent][h] < 0.0) { overloaded = true; break; }
                }
                if (!overloaded) continue;

                for (int j = 0; j < inst.n && overloaded; ++j) {
                    if (sol.assign[j] != agent) continue;

                    for (int h = 0; h < inst.k; ++h) remaining[agent][h] += inst.use[agent][j][h];

                    int best_agent = -1;
                    double best_cost = std::numeric_limits<double>::infinity();
                    for (int other = 0; other < inst.m; ++other) {
                        if (other == agent) continue;
                        bool feasible = true;
                        for (int h = 0; h < inst.k; ++h) {
                            if (remaining[other][h] < inst.use[other][j][h]) { feasible = false; break; }
                        }
                        if (feasible && inst.cost[other][j] < best_cost) {
                            best_cost = inst.cost[other][j];
                            best_agent = other;
                        }
                    }

                    if (best_agent != -1) {
                        sol.assign[j] = best_agent;
                        for (int h = 0; h < inst.k; ++h) remaining[best_agent][h] -= inst.use[best_agent][j][h];
                        changed = true;

                        overloaded = false;
                        for (int h = 0; h < inst.k; ++h) {
                            if (remaining[agent][h] < 0.0) { overloaded = true; break; }
                        }
                    }
                    else {
                        for (int h = 0; h < inst.k; ++h) remaining[agent][h] -= inst.use[agent][j][h];
                    }
                }
            }
        }

        sol.cost = 0.0;
        for (int j = 0; j < inst.n; ++j) sol.cost += inst.cost[sol.assign[j]][j];

        if (is_feasible(inst, sol)) {
            std::uniform_real_distribution<double> coin(0.0, 1.0);
            bool improved_this_round = true;
            while (improved_this_round) {
                const double before = sol.cost;
                if (coin(rng) < 0.5) shift_local_search(inst, sol);
                else swap_local_search(inst, sol);
                improved_this_round = (sol.cost < before - 1e-9);
            }
        }
        else {
            sol.cost += calculate_penalty(inst, sol);
        }
    }

    Solution solve(const Instance& inst, std::mt19937_64& rng,
        int population_size, int generations, double mutation_rate) {

        std::vector<Solution> pop;
        pop.reserve(static_cast<std::size_t>(population_size) * 2);
        for (int i = 0; i < population_size; ++i) pop.push_back(random_construct(inst, rng));
        for (int i = 0; i < population_size; ++i) pop.push_back(semi_greedy(inst, rng));

        auto by_cost = [](const Solution& a, const Solution& b) { return a.cost < b.cost; };
        std::sort(pop.begin(), pop.end(), by_cost);

        auto tournament = [&](const std::vector<Solution>& p) -> const Solution& {
            std::uniform_int_distribution<int> pick(0, static_cast<int>(p.size()) - 1);
            int best = pick(rng);
            for (int t = 1; t < 4; ++t) {
                const int challenger = pick(rng);
                if (p[challenger].cost < p[best].cost) best = challenger;
            }
            return p[best];
            };

        for (int gen = 0; gen < generations; ++gen) {
            const Solution& p1 = tournament(pop);
            const Solution& p2 = tournament(pop);

            Solution child = uniform_crossover(inst, p1, p2, rng);
            mutate(inst, child, rng, mutation_rate);
            repair(inst, child, rng);

            pop.push_back(std::move(child));
            std::sort(pop.begin(), pop.end(), by_cost);
            if (static_cast<int>(pop.size()) > population_size) pop.resize(population_size);
        }

        return pop.front();
    }

    // ------------------------------------------------------------------
    // RecourseEstimator: forward-only, node-by-node sweep, with bounded
    // backtracking + penalty fallback for structurally infeasible nodes
    // (see ga_heuristic.h's file header).
    // ------------------------------------------------------------------

    RecourseEstimator::RecourseEstimator(const ::Instance& instance, ScenarioTree& tree)
        : instance_(instance), tree_(tree) {}

    bool RecourseEstimator::level_max_demand_fits(int level_index) const {
        const LevelInfo& lvl = tree_.levels()[level_index];
        const std::vector<std::vector<double>>& x = tree_.x();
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

    void RecourseEstimator::compute_suffix_safe() {
        const int num_levels = static_cast<int>(tree_.levels().size());
        suffix_safe_.assign(num_levels + 1, true);   // suffix_safe_[num_levels]: nothing beyond -> vacuously safe
        for (int L = num_levels - 1; L >= 0; --L) {
            suffix_safe_[L] = level_max_demand_fits(L) && suffix_safe_[L + 1];
        }
    }

    bool RecourseEstimator::node_within_capacity(int node_index) const {
        const ScenarioNode& node = tree_.nodes()[node_index];
        const LevelInfo& lvl = tree_.levels()[node.level_index];
        const int nH = instance_.nH;

        for (int i : lvl.agents) {
            const std::vector<double>& xi_i = node.xi.at(i);
            for (int h = 0; h < nH; ++h) {
                if (xi_i[h] > instance_.Q[i][h] + EPS) return false;
            }
        }
        return true;
    }

    std::vector<std::vector<int>> RecourseEstimator::build_tree() {
        const int num_levels = static_cast<int>(tree_.levels().size());
        aggregated_leaves_.clear();

        if (aggregate_trivial_paths_) {
            compute_suffix_safe();
        }

        // trivial_prefix[node] = true iff this node AND every ancestor
        // back to the root is baseline-safe -- i.e. the ENTIRE path from
        // the root down to this node has been trivial so far, which is
        // what actually guarantees this node itself receives zero
        // inbound (see ga_recourse.h's SCENARIO SELECTION section, and
        // TreeSolver::build_tree()'s identical reasoning).
        // trivial_prefix[-1] (the root) is vacuously true.
        std::unordered_map<int, bool> trivial_prefix;
        trivial_prefix[-1] = true;

        std::vector<std::vector<int>> level_nodes(num_levels);
        std::vector<int> frontier = { -1 };   // the root

        for (int level_index = 0; level_index < num_levels; ++level_index) {
            std::vector<int> children = tree_.expand_level(level_index, frontier);

            if (!aggregate_trivial_paths_) {
                level_nodes[level_index] = children;
                frontier = children;
                continue;
            }

            const bool future_always_safe =
                (level_index + 1 >= num_levels) ? true : suffix_safe_[level_index + 1];

            std::vector<int> kept;
            kept.reserve(children.size());

            for (int node_index : children) {
                const int parent = tree_.nodes()[node_index].parent;
                const bool parent_trivial = trivial_prefix.at(parent);
                const bool this_trivial = parent_trivial && node_within_capacity(node_index);
                trivial_prefix[node_index] = this_trivial;

                if (this_trivial && future_always_safe && level_index != num_levels - 1) {
                    // Provably zero decisions from here to every leaf
                    // beneath this node -- collapse instead of expanding.
                    aggregated_leaves_[node_index] = tree_.path_probability(node_index);
                }
                else {
                    kept.push_back(node_index);
                }
            }

            level_nodes[level_index] = kept;
            frontier = kept;
        }

        return level_nodes;
    }

    std::vector<int> RecourseEstimator::identify_scenarios(std::unordered_map<int, double>* aggregated_trivial) {
        tree_.build_levels();
        const std::vector<std::vector<int>> level_nodes = build_tree();

        if (aggregated_trivial) {
            *aggregated_trivial = aggregated_leaves_;
        }
        return level_nodes.empty() ? std::vector<int>{} : level_nodes.back();
    }

    RecourseEstimator::InboundMap RecourseEstimator::compute_inbound(
        int node_index, const std::unordered_map<int, InboundMap>& outbound_by_node) const {

        InboundMap result;
        int current = tree_.nodes()[node_index].parent;
        while (current != -1) {
            auto it = outbound_by_node.find(current);
            if (it != outbound_by_node.end()) {
                for (const auto& [agent, jobs] : it->second) {
                    std::vector<int>& dest = result[agent];
                    dest.insert(dest.end(), jobs.begin(), jobs.end());
                }
            }
            current = tree_.nodes()[current].parent;
        }
        return result;
    }

    std::pair<int, int> RecourseEstimator::find_culprit(int node_index,
        const std::unordered_map<int, InboundMap>& outbound_by_node) const {

        const ScenarioNode& node = tree_.nodes()[node_index];
        const LevelInfo& lvl = tree_.levels()[node.level_index];
        if (lvl.agents.empty()) {
            return { -1, -1 };
        }
        // Same one-agent-per-level assumption used everywhere else in
        // this class (build_node_instance() throws otherwise).
        const int owner = lvl.agents[0];

        int current = node.parent;
        while (current != -1) {
            auto it = outbound_by_node.find(current);
            if (it != outbound_by_node.end()) {
                auto target_it = it->second.find(owner);
                if (target_it != it->second.end() && !target_it->second.empty()) {
                    // Nearest ancestor that pushed SOMETHING into this
                    // node's owner agent. Blame its first such job --
                    // an arbitrary but deterministic choice; forbidding
                    // any one offending (job, target) pair is enough to
                    // force that ancestor's local GA to reconsider on
                    // the next retry (its capacity bookkeeping will
                    // naturally find another job to push instead, if
                    // one exists).
                    return { current, target_it->second.front() };
                }
            }
            current = tree_.nodes()[current].parent;
        }
        return { -1, -1 };   // no ancestor ever pushed into this node's owner
    }

    RecourseEstimator::NodeBuild RecourseEstimator::build_node_instance(
        int node_index, const InboundMap& inbound,
        const std::vector<std::pair<int, int>>& forbidden) const {

        const ScenarioNode& node = tree_.nodes()[node_index];
        const LevelInfo& lvl = tree_.levels()[node.level_index];

        if (lvl.agents.size() > 1) {
            throw std::logic_error("ga_recourse::RecourseEstimator assumes exactly one agent "
                "per period (same assumption as Subproblem); level " + std::to_string(node.level_index)
                + " (period " + std::to_string(lvl.period) + ") has " + std::to_string(lvl.agents.size())
                + " agents.");
        }

        NodeBuild result;

        if (lvl.agents.empty()) {
            // Nothing active at this period at all -- vacuously trivial.
            result.kind = NodeKind::Trivial;
            return result;
        }

        const int owner = lvl.agents[0];
        const int nH = instance_.nH;

        std::vector<int> later_agents;
        for (std::size_t li = static_cast<std::size_t>(node.level_index) + 1; li < tree_.levels().size(); ++li) {
            if (!tree_.levels()[li].agents.empty()) later_agents.push_back(tree_.levels()[li].agents[0]);
        }

        std::vector<int> materialized_jobs;
        for (std::size_t kk = 0; kk < lvl.jobs.size(); ++kk) {
            if (node.gamma[kk] == 1) materialized_jobs.push_back(lvl.jobs[kk]);
        }

        const std::vector<double>& xi_owner = node.xi.at(owner);

        std::vector<double> inbound_usage(nH, 0.0);
        auto inbound_it = inbound.find(owner);
        if (inbound_it != inbound.end()) {
            for (int r : inbound_it->second)
                for (int h = 0; h < nH; ++h)
                    inbound_usage[h] += instance_.q[owner][h][r];
        }

        bool trivial = true;
        for (int h = 0; h < nH; ++h) {
            if (xi_owner[h] + inbound_usage[h] > instance_.Q[owner][h] + EPS) { trivial = false; break; }
        }

        if (trivial) {
            result.kind = NodeKind::Trivial;
            return result;
        }

        if (materialized_jobs.empty() || later_agents.empty()) {
            // Over capacity, but nothing of this node's OWN jobs left to
            // shed (everything over the limit is either fixed inbound --
            // never eligible for a second reallocation, same as
            // Subproblem -- or there's simply nowhere later to push to).
            // No LOCAL policy can fix this (backtracking one ancestor's
            // choice is the caller's -- solve()'s -- job, not this
            // function's; see file header).
            result.kind = NodeKind::Infeasible;
            return result;
        }

        Instance& gi = result.instance;
        result.kind = NodeKind::NeedsGA;

        gi.owner = owner;
        gi.target_agent = later_agents;
        gi.job_id = materialized_jobs;
        gi.n = static_cast<int>(materialized_jobs.size());
        gi.m = 1 + static_cast<int>(later_agents.size());
        gi.k = nH;

        gi.cap.assign(gi.m, std::vector<double>(nH, 0.0));
        for (int h = 0; h < nH; ++h) gi.cap[0][h] = instance_.Q[owner][h] - inbound_usage[h];
        for (int a = 1; a < gi.m; ++a) gi.cap[a].assign(nH, std::numeric_limits<double>::infinity());

        gi.use.assign(gi.m, std::vector<std::vector<double>>(gi.n, std::vector<double>(nH, 0.0)));
        gi.cost.assign(gi.m, std::vector<double>(gi.n, 0.0));

        for (int j = 0; j < gi.n; ++j) {
            const int r = materialized_jobs[j];
            for (int h = 0; h < nH; ++h) gi.use[0][j][h] = instance_.q[owner][h][r];
            gi.cost[0][j] = 0.0;   // staying with the owner is free

            for (int a = 1; a < gi.m; ++a) {
                const int target = later_agents[a - 1];
                gi.cost[a][j] = instance_.c[owner][target][r];
                // use[a][j] stays 0 by default: target capacity is
                // checked later, at the target's OWN node -- never here
                // (see file header) -- UNLESS this exact (job, target)
                // pair has been forbidden by a backtrack (see below).
            }
        }

        // Apply forbidden (job, target) pairs: encode as effectively
        // infinite resource usage for that slot, so is_feasible()/
        // calculate_penalty()/semi_greedy()/repair() all reject it
        // exactly like a real capacity violation, with no change to any
        // of the GA machinery itself. cap[a] for a >= 1 is already
        // +infinity, so the usage itself must be +infinity too (a large
        // finite number would never be "infeasible" against an infinite
        // cap).
        if (!forbidden.empty()) {
            for (int j = 0; j < gi.n; ++j) {
                const int r = materialized_jobs[j];
                for (int a = 1; a < gi.m; ++a) {
                    const int target = later_agents[a - 1];
                    for (const auto& [forbidden_job, forbidden_target] : forbidden) {
                        if (forbidden_job == r && forbidden_target == target) {
                            for (int h = 0; h < nH; ++h) {
                                gi.use[a][j][h] = std::numeric_limits<double>::infinity();
                            }
                            break;
                        }
                    }
                }
            }
        }

        return result;
    }

    double RecourseEstimator::solve(int ga_population_size, int ga_generations,
        std::uint64_t random_seed, bool verbose) {

        tree_.build_levels();

        // Fresh bounded-backtracking state for this solve() call (see
        // file header -- these must never leak across separate solve()
        // calls, e.g. for a different x, or a repeated evaluation).
        forbidden_pairs_.clear();
        backtrack_attempts_.clear();
        total_backtracks_ = 0;
        num_penalized_nodes_ = 0;
        accrued_penalty_ = 0.0;

        const std::vector<std::vector<int>> level_nodes = build_tree();
        const int num_levels = static_cast<int>(level_nodes.size());

        if (verbose && aggregate_trivial_paths_ && !aggregated_leaves_.empty()) {
            double merged_probability = 0.0;
            for (const auto& [node_index, prob] : aggregated_leaves_) merged_probability += prob;
            std::cout << "  [ga_recourse] collapsed " << aggregated_leaves_.size()
                << " fully-trivial subtree(s), covering " << merged_probability
                << " probability mass -- no GA needed there.\n";
        }

        bool restart;
        double total = 0.0;
        bool hard_infeasible = false;   // true infeasibility: no ancestor left to blame, or hit at level 0

        do {
            restart = false;
            total = 0.0;
            num_ga_solves_ = 0;
            std::mt19937_64 rng(random_seed);   // same seed every retry -> reproducible given a forbidden-pair history
            std::unordered_map<int, InboundMap> outbound_by_node;

            for (int level_index = 0; level_index < num_levels && !restart; ++level_index) {
                for (int node_index : level_nodes[level_index]) {
                    const InboundMap inbound = compute_inbound(node_index, outbound_by_node);

                    auto forbidden_it = forbidden_pairs_.find(node_index);
                    static const std::vector<std::pair<int, int>> kNoForbidden;
                    const std::vector<std::pair<int, int>>& forbidden =
                        (forbidden_it != forbidden_pairs_.end()) ? forbidden_it->second : kNoForbidden;

                    NodeBuild build = build_node_instance(node_index, inbound, forbidden);

                    if (build.kind == NodeKind::Infeasible) {
                        const auto [culprit, culprit_job] = find_culprit(node_index, outbound_by_node);

                        const bool have_culprit = (culprit != -1);
                        const bool culprit_budget_left = have_culprit
                            && backtrack_attempts_[culprit] < max_backtrack_attempts_per_node_;
                        const bool total_budget_left = total_backtracks_ < max_total_backtracks_;

                        if (have_culprit && culprit_budget_left && total_budget_left) {
                            const LevelInfo& lvl = tree_.levels()[tree_.nodes()[node_index].level_index];
                            const int owner = lvl.agents[0];   // node_index's own owner agent (target of the push)

                            forbidden_pairs_[culprit].push_back({ culprit_job, owner });
                            ++backtrack_attempts_[culprit];
                            ++total_backtracks_;

                            if (verbose) {
                                std::cout << "  [ga_recourse] node " << node_index
                                    << " structurally infeasible -> forbidding job " << culprit_job
                                    << " -> agent " << owner << " at ancestor node " << culprit
                                    << " (attempt " << backtrack_attempts_[culprit]
                                    << "/" << max_backtrack_attempts_per_node_
                                    << ", total " << total_backtracks_ << "/" << max_total_backtracks_ << ")\n";
                            }

                            restart = true;   // re-run the whole sweep with the new exclusion in effect
                            break;
                        }

                        // Backtracking exhausted or unavailable (no
                        // culprit found at all). A level-0 node has no
                        // ancestor whose decision could ever be blamed
                        // -- mirrors TreeSolver::classify_level's
                        // level-0 special case, where an infeasible
                        // level-0 node means the WHOLE TREE (hence this
                        // whole x) is infeasible, full stop.
                        if (tree_.nodes()[node_index].parent == -1 || !have_culprit) {
                            hard_infeasible = true;
                            if (verbose) {
                                std::cout << "  [ga_recourse] node " << node_index
                                    << " structurally infeasible with no ancestor left to blame "
                                    "(or at the tree root) -> reporting x as infeasible.\n";
                            }
                            restart = false;
                            break;
                        }

                        // A culprit exists but its own retry budget (or
                        // the whole-solve budget) is exhausted: don't
                        // fail the whole x over one stubborn node.
                        // Charge a large, path-probability-weighted
                        // penalty instead (mirrors calculate_penalty()'s
                        // own spirit, promoted to the cross-node level)
                        // and continue the sweep treating this node as a
                        // zero-decision leaf.
                        constexpr double kInfeasibilityPenaltyPerUnit = 1e6;
                        const double penalty_here = tree_.path_probability(node_index) * kInfeasibilityPenaltyPerUnit;
                        accrued_penalty_ += penalty_here;
                        ++num_penalized_nodes_;

                        if (verbose) {
                            std::cout << "  [ga_recourse] node " << node_index
                                << " still infeasible after exhausting its backtracking budget -> "
                                "penalizing (+" << penalty_here << ") instead of failing the whole x.\n";
                        }
                        continue;   // local_cost 0 for this node; nothing pushed onward from it
                    }

                    double local_cost = 0.0;
                    if (build.kind == NodeKind::NeedsGA) {
                        const Solution sol = ga_recourse::solve(build.instance, rng, ga_population_size, ga_generations);
                        local_cost = sol.cost;
                        ++num_ga_solves_;

                        InboundMap out;
                        for (int j = 0; j < build.instance.n; ++j) {
                            const int a = sol.assign[j];
                            if (a > 0) {
                                const int target = build.instance.target_agent[a - 1];
                                out[target].push_back(build.instance.job_id[j]);
                            }
                        }
                        outbound_by_node[node_index] = std::move(out);

                        if (verbose) {
                            std::cout << "  [ga_recourse] node " << node_index << ": local cost = " << local_cost << "\n";
                        }
                    }
                    // NodeKind::Trivial: local_cost stays 0, nothing pushed.

                    total += tree_.path_probability(node_index) * local_cost;
                }
            }
        } while (restart && !hard_infeasible);

        if (hard_infeasible) {
            return -std::numeric_limits<double>::infinity();
        }
        return total + accrued_penalty_;
    }

} // namespace ga_recourse
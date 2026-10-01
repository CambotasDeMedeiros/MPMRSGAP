// scenario_tree.cpp
// -----------------------------------------------------------------------
// See scenario_tree.h to see why this exists.
// -----------------------------------------------------------------------
#include "../include/scenario_tree.h".
#include "../include/constants.h"

ScenarioTree::ScenarioTree(const Instance& instance, const std::vector<std::vector<double>>& x)
    : instance_(instance), x_(x) {}

void ScenarioTree::build_levels() {
    const int nN = instance_.nN;
    const int nT = instance_.nT;

    levels_.clear();
    levels_.resize(nT);

    for (int level_index = 0; level_index < nT; ++level_index) {
        const int period = level_index + 1;   // periods are 1..nT
        LevelInfo& lvl = levels_[level_index];
        lvl.period = period;

        // Agents active at this period, ascending.
        for (int i = 0; i < nN; ++i) {
            if (instance_.t[i] == period) {
                lvl.agents.push_back(i);
            }
        }

        // Jobs revealed at this level: union, over this level's agents,
        // of the jobs assigned to them by X. Job sets are disjoint across
        // agents (assignment constraint sum_i x_ir = 1), so no dedup
        // logic is required beyond iterating each agent's own row.
        for (int i : lvl.agents) {
            for (int r = 0; r < instance_.nR; ++r) {
                if (x_[i][r] > 0.5) {
                    lvl.jobs.push_back(r);
                    lvl.job_owner.push_back(i);
                }
            }
        }
    }

    built_ = true;
}

double ScenarioTree::path_probability(int node_index) const {
    if (node_index == -1) {
        return 1.0;   // the tree's root: nothing revealed yet
    }
    const ScenarioNode& node = nodes_[node_index];
    return node.rho * node.pi;
}

int ScenarioTree::make_child(int level_index, int parent_index, double parent_path_prob, long long mask) {
    const LevelInfo& lvl = levels_[level_index];
    const int m = static_cast<int>(lvl.jobs.size());
    const int nH = instance_.nH;

    ScenarioNode child;
    child.level_index = level_index;
    child.parent = parent_index;
    child.gamma.resize(m);

    // xi starts at zero for every agent active at this level.
    for (int agent : lvl.agents) {
        child.xi[agent] = std::vector<double>(nH, 0.0);
    }

    double pi = 1.0;
    for (int k = 0; k < m; ++k) {
        const int r = lvl.jobs[k];
        const int owner = lvl.job_owner[k];
        const int gamma_r = static_cast<int>((mask >> k) & 1LL);
        child.gamma[k] = gamma_r;

        const double p_r = instance_.p[r];
        pi *= gamma_r ? p_r : (1.0 - p_r);

        if (gamma_r == 1) {
            for (int h = 0; h < nH; ++h) {
                child.xi[owner][h] += instance_.q[owner][h][r];
            }
        }
    }

    child.pi = pi;
    child.rho = parent_path_prob;   // probability of everything BEFORE this level

    nodes_.push_back(std::move(child));
    return static_cast<int>(nodes_.size()) - 1;
}

std::vector<int> ScenarioTree::expand_level(int level_index, const std::vector<int>& parents) {
    if (!built_) {
        throw std::logic_error("ScenarioTree::expand_level called before build_levels().");
    }
    if (level_index < 0 || level_index >= static_cast<int>(levels_.size())) {
        throw std::out_of_range("ScenarioTree::expand_level: level_index out of range.");
    }

    const LevelInfo& lvl = levels_[level_index];
    const int m = static_cast<int>(lvl.jobs.size());

    if (m > 20) {
        std::cerr << "Warning: level " << level_index << " (period " << lvl.period
            << ") has " << m << " revealed jobs -> 2^" << m
            << " branches per parent. This is the combinatorial blow-up"
            << " that the fast-forward heuristic is meant to control;"
            << " consider reducing the parent frontier before calling"
            << " expand_level on a level this large.\n";
    }

    const long long num_branches = 1LL << m;   // 2^m; m is small in practice (guarded above)

    std::vector<int> new_children;
    new_children.reserve(parents.size() * static_cast<std::size_t>(num_branches));

    for (int parent_index : parents) {
        const double parent_path_prob = path_probability(parent_index);

        // Enumerate branches from gamma = all 1s (mask = num_branches-1)
        // down to gamma = all 0s (mask = 0), so the FIRST child created
        // for a given parent is the "everything materializes" branch and
        // the LAST is "nothing materializes" -- this ordering is what
        // TreeSolver uses to number subproblems within a level (s = 1
        // for all-ones, s = num_branches for all-zeros; see tree_solver.cpp).
        for (long long mask = num_branches - 1; mask >= 0; --mask) {
            new_children.push_back(make_child(level_index, parent_index, parent_path_prob, mask));
        }
    }

    return new_children;
}

int ScenarioTree::expand_branch(int level_index, int parent_index, long long mask) {
    if (!built_) {
        throw std::logic_error("ScenarioTree::expand_branch called before build_levels().");
    }
    if (level_index < 0 || level_index >= static_cast<int>(levels_.size())) {
        throw std::out_of_range("ScenarioTree::expand_branch: level_index out of range.");
    }
    const long long num_branches = 1LL << levels_[level_index].jobs.size();
    if (mask < 0 || mask >= num_branches) {
        throw std::out_of_range("ScenarioTree::expand_branch: mask out of range.");
    }
    return make_child(level_index, parent_index, path_probability(parent_index), mask);
}

std::vector<int> ScenarioTree::generate_all_scenarios() {
    if (!built_) {
        throw std::logic_error("ScenarioTree::generate_all_scenarios called before build_levels().");
    }

    std::vector<int> frontier = { -1 };   // the root, before any level is revealed
    for (int level_index = 0; level_index < static_cast<int>(levels_.size()); ++level_index) {
        frontier = expand_level(level_index, frontier);
    }
    return frontier;   // leaf nodes, i.e. full scenarios
}

std::unordered_map<int, std::vector<double>> ScenarioTree::cumulative_xi(int node_index) const {
    std::unordered_map<int, std::vector<double>> result;

    int current = node_index;
    while (current != -1) {
        const ScenarioNode& node = nodes_[current];
        for (const auto& [agent, values] : node.xi) {
            // Agents are only ever active at a single level, so no key
            // ever appears twice while walking up the parent chain.
            result[agent] = values;
        }
        current = node.parent;
    }

    return result;
}

std::unordered_map<int, int> ScenarioTree::cumulative_gamma(int node_index) const {
    std::unordered_map<int, int> result;

    int current = node_index;
    while (current != -1) {
        const ScenarioNode& node = nodes_[current];
        const LevelInfo& lvl = levels_[node.level_index];
        for (std::size_t k = 0; k < lvl.jobs.size(); ++k) {
            result[lvl.jobs[k]] = node.gamma[k];
        }
        current = node.parent;
    }

    return result;
}
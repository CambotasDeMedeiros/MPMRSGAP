// scenario_tree.h
// -----------------------------------------------------------------------
// Scenario tree generator for the GAP-U subproblem: given a fixed master
// solution X (x_ir), builds the tree of job-materialization scenarios
// revealed period by period, and computes the per-branch parameters
// gamma, pi, rho, and xi_i^h needed by the (future) level-by-level
// subproblem solver / fast-forward reduction heuristic.
//
// MODEL (please confirm this reading matches your intent):
//   - There are nT levels, one per period value ell = 1..nT (0-indexed as
//     level_index = 0..nT-1 in this code, i.e. level_index = ell - 1).
//   - Level `ell` groups every agent i with t_i == ell. The jobs revealed
//     at this level are the union, over those agents, of the jobs the
//     master assigned them (x_ir = 1). Since a job is assigned to exactly
//     one agent, these per-agent job sets never overlap, even for agents
//     sharing a level.
//   - At level `ell`, every joint realization gamma in {0,1}^|R_ell| of
//     that level's revealed jobs is enumerated as one branch (R_ell =
//     the jobs revealed at that level, across all its agents).
//   - For a given branch (a fixed gamma over R_ell) and an agent i active
//     at that level:
//       xi_i^h = sum_r q_ir^h * x_ir * gamma_r
//              = sum_{r : x_ir = 1} q_ir^h * gamma_r
//     xi is computed per agent (ScenarioNode::xi is keyed by agent) from
//     agent i's own assigned jobs only, even if i shares its level with
//     other agents.
//     Probability, by contrast, is NOT stored per agent: ScenarioNode::pi
//     is a single scalar for the whole branch, computed as the product of
//     the Bernoulli term p_r^gamma_r * (1-p_r)^(1-gamma_r) over EVERY job
//     revealed at this level (across every agent sharing it). Since each
//     level's jobs are disjoint across its agents, this is numerically
//     identical to prod_i pi_i (the product of each agent's own
//     per-agent probability) -- there's just no need to store the
//     per-agent factors separately, since nothing downstream reads them
//     at that granularity.
//   - rho for level_index L = product of pi_j over every level j < L
//     along this path (pi_j here meaning that level's own total branch
//     probability, i.e. the product of pi_i over every agent i active at
//     level j -- equivalently, the product of the Bernoulli terms over
//     every job revealed at level j). With 0-indexed levels, rho for the
//     very first level (L = 0) is an empty product, i.e. rho = 1.
//   - Periods with no active agent, or agents with no assigned jobs,
//     still occupy a level slot (so every instance has exactly nT
//     levels) but contribute a single trivial branch (empty gamma,
//     pi = 1).
//
// WHY LEVEL BY LEVEL, NOT ALL AT ONCE:
//   Full enumeration is 2^(total number of assigned jobs) leaves in the
//   worst case. expand_level() is the atomic building block: it expands
//   a given *set* of parent nodes by exactly one level. This is what
//   lets a future fast-forward-heuristic step reduce the frontier
//   between levels (expand level L for only a selected subset of level
//   L-1's nodes) instead of paying the full combinatorial cost upfront.
//   generate_all_scenarios() is provided as a brute-force convenience --
//   useful to validate pi/rho/xi/gamma on small test instances -- but is
//   not intended for production use once instances are non-trivial.
//
// ASSUMPTION: Instance (include/read_instance.h) exposes the same public
// fields used elsewhere in this project: nN, nR, nH, nT, t, p, a, Q, q, c
// (see master_problem.cpp for the same assumption). If your Instance
// differs, the field accesses in scenario_tree.cpp need matching edits.
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"

#include <unordered_map>
#include <vector>

// One period-level of the scenario tree: the agents that start at this
// period, and the jobs the master assigned to any of them (i.e. whose
// materialization uncertainty becomes known once this period arrives).
struct LevelInfo {
    int period = 0;                // the period value this level corresponds to (1..nT)
    std::vector<int> agents;       // agent indices i with t_i == period, ascending
    std::vector<int> jobs;         // R_ell: job indices revealed at this level, ascending
    std::vector<int> job_owner;    // job_owner[k] = the agent (global index) owning jobs[k]
};

// One node of the scenario tree: a particular realization (gamma) of the
// jobs revealed at level_index, conditioned on the path taken through
// all previous levels (parent).
struct ScenarioNode {
    int level_index = -1;   // index into ScenarioTree::levels() (0-based)
    int parent = -1;        // index of the parent node in ScenarioTree::nodes(); -1 for a root's child
    std::vector<int> gamma; // gamma[k] in {0,1}, aligned with levels()[level_index].jobs

    double pi = 1.0;    // this level's own branch probability (product of
    // Bernoulli terms over every job revealed at this level)
    double rho = 1.0;   // cumulative probability of everything BEFORE this level
    // (product of every ancestor level's own pi, along this path)

// xi[i][h] = resource h actually consumed by agent i's materialized
// jobs under this node's realization, for every agent i active at
// this level (levels()[level_index].agents).
    std::unordered_map<int, std::vector<double>> xi;
};

class ScenarioTree {
public:
    ScenarioTree(const Instance& instance, const std::vector<std::vector<double>>& x);

    // Groups agents/jobs by period, in increasing period order. Must be
    // called once, before expand_level() / generate_all_scenarios().
    void build_levels();

    const std::vector<LevelInfo>& levels() const { return levels_; }
    const std::vector<ScenarioNode>& nodes() const { return nodes_; }

    // The master solution X this tree was built from. Exposed so that
    // downstream consumers (TreeSolver, Subproblem) can read the SAME x
    // the tree itself used to compute jobs_/gamma_by_job/xi, instead of
    // having callers thread a second, possibly-inconsistent copy of x
    // through separately.
    const std::vector<std::vector<double>>& x() const { return x_; }

    // Expands every node listed in `parents` (indices into nodes(); use
    // -1 to mean "the tree's root", i.e. before any level has been
    // revealed) one level further -- level `level_index` -- enumerating
    // all 2^|jobs| gamma combinations per parent and appending the
    // resulting children to nodes(). Returns the indices of the newly
    // created children, so a caller can select a subset of them (e.g.
    // via a fast-forward reduction step) before the next expand_level()
    // call.
    std::vector<int> expand_level(int level_index, const std::vector<int>& parents);

    // Creates ONLY the child of parent_index (-1 = root) whose realization of this level's jobs
    // is the bitmask `mask` (the same masks expand_level() enumerates, from 2^m - 1 down to 0),
    // and returns its node index. Lets classic LBBD materialize just its own level-0 branch
    // instead of all 2^m of them per branch.
    int expand_branch(int level_index, int parent_index, long long mask);

    // Brute-force construction of the FULL tree (every branch at every
    // level, no reduction in between). Convenience for small instances /
    // validating the pi/rho/xi/gamma calculations; NOT intended for
    // production use once instances are large (leaf count is
    // 2^(number of assigned jobs) in the worst case). Returns the
    // indices of the leaf nodes (nodes at the last level).
    std::vector<int> generate_all_scenarios();

    // Reconstructs the merged xi map covering every agent processed from
    // the root down to and including `node_index`, by walking the parent
    // chain. xi itself is only stored per-node for the agents that
    // become active exactly at that node's level; this accessor is the
    // convenient "give me everything so far" view.
    std::unordered_map<int, std::vector<double>> cumulative_xi(int node_index) const;

    // Reconstructs the realized gamma_r for every job revealed from the
    // root down to and including `node_index` (job index -> 0/1),
    // again by walking the parent chain.
    std::unordered_map<int, int> cumulative_gamma(int node_index) const;

    // Full path probability (rho * pi) at a given node -- the
    // probability of the entire scenario realized from the root down to
    // and including this node. node_index == -1 (the tree's root, before
    // any level) has path probability 1 by convention.
    double path_probability(int node_index) const;

private:
    const Instance& instance_;
    const std::vector<std::vector<double>>& x_;

    std::vector<LevelInfo> levels_;
    std::vector<ScenarioNode> nodes_;

    bool built_ = false;

    int make_child(int level_index, int parent_index, double parent_path_prob, long long mask);
};
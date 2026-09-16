// ga_recourse.h
// -----------------------------------------------------------------------
// Genetic-algorithm-based, NON-ANTICIPATIVE estimator of the total
// expected recourse cost Q(x) for a fixed master solution x, built with
// the same population-based machinery as ga.cpp/ga.h (semi-greedy +
// random construction, tournament selection, uniform crossover,
// mutation, shift/swap local search, grow-then-shrink population cycle)
// -- just applied to a much smaller, LOCAL reallocation problem solved
// once per scenario-tree NODE, instead of one shot over the whole
// (classic, single-period) GAP.
//
// WHY PER NODE, NOT PER LEAF SCENARIO (this is the non-anticipativity
// requirement):
//   A root-to-leaf scenario tells you everything that ever happens, at
//   every period. Solving the recourse against a full leaf in one shot
//   (the way RelaxedSubproblem's "everything materializes" model does --
//   see relaxed_subproblem.h) implicitly lets an EARLY agent's
//   reallocation decision depend on what a LATER agent's own
//   uncertainty resolves to. That is exactly what non-anticipativity
//   forbids: agent i must decide what to do with its own realized jobs
//   using only what is known once period i arrives -- its OWN
//   materialized jobs, and whatever earlier agents have already pushed
//   into it -- never anything about how period i+1, i+2, ... turn out.
//
//   This is enforced here structurally, not via an extra constraint:
//   the tree is walked forward, level by level (exactly like
//   TreeSolver::process_forward), and exactly ONE local GA instance is
//   built and solved per NODE (per branch point), using only:
//     - that node's own realized demand (ScenarioNode::xi), and
//     - inbound jobs already decided by STRICTLY EARLIER nodes on the
//       same root-to-node path (never a sibling branch, never a
//       descendant).
//   The resulting decision is then reused, UNCHANGED, by every leaf
//   scenario that happens to pass through that node -- two scenarios
//   that only diverge AFTER this node are therefore guaranteed to see
//   the exact same reallocation up to here, exactly as a real,
//   non-anticipative policy must behave. A leaf-by-leaf GA could not
//   offer this guarantee without extra bookkeeping to force agreement
//   across scenarios sharing a prefix; solving node-by-node makes it
//   automatic.
//
// WHY A NODE'S TARGET AGENTS GET "INFINITE" CAPACITY IN THE LOCAL MODEL:
//   Exactly like Subproblem::build()'s own capacity constraint (2),
//   only the CURRENT node's own agent's capacity is checked here. A
//   later agent's real capacity is verified later, when THAT agent's
//   own node is processed (by then, its xi plus everything that has
//   arrived by then is fully known). Pretending we could check it now
//   would require knowing what else will be pushed there from other
//   branches, or how the target's OWN future materializes -- exactly
//   the future information this node is not entitled to yet.
//
// TRIVIAL NODES ("if nothing is overassigned, don't create it"):
//   If a node's own realized demand, PLUS whatever has already arrived
//   as inbound, already fits its agent's capacity, there is nothing to
//   reallocate: local cost is exactly 0 and no GA instance is ever
//   built for that node (mirrors Subproblem::trivial_).
//
// STRUCTURAL INFEASIBILITY:
//   If a node is over capacity but has no materialized jobs of its own
//   left to shed (everything over the limit arrived as inbound, which
//   -- like Subproblem -- is never eligible for a SECOND reallocation)
//   or has no later agent at all to push to, no policy can fix it: this
//   mirrors Subproblem's structurally_infeasible_/capacity_is_degenerate_
//   case, and is reported back as infeasibility of the whole x, not
//   estimated at 0.
//
// TOTAL COST:
//   total = sum over EVERY node visited of
//           ScenarioTree::path_probability(node) * local_cost(node)
//   This is the same rho-weighted-sum identity tree_solver.h derives for
//   the exact method (see its "WHY THE OBJECTIVE = rho *
//   total_recourse_cost" section) -- it only relies on how probability
//   decomposes over the tree, not on how each node's own decision was
//   computed, so it holds unchanged for a heuristic (GA-decided) node
//   policy too.
//
// ASSUMPTION (same as Subproblem/master_problem.h): exactly one agent
// per period. Throws if a level has more than one active agent.
//
// SCENARIO (ROOT-TO-LEAF PATH) SELECTION -- "only the paths where SOME
// agent is overassigned actually need a GA":
//   A root-to-leaf path where every agent along it fits its own capacity
//   the whole way (no inbound ever needed, because nothing was ever
//   pushed) has ZERO reallocation decisions to make, hence 0 recourse
//   cost -- this holds for the path regardless of how any of ITS OWN
//   uncertainty resolves further down, provided nothing downstream could
//   EVER force an overassignment either. build_tree() below identifies
//   this in advance, BEFORE ever expanding that far, using the exact
//   same two-part argument TreeSolver's aggregate_trivial_paths uses
//   (see tree_solver.h's "OPTIONAL: AGGREGATING FULLY-TRIVIAL
//   ROOT-TO-LEAF PATHS" section):
//     (a) "trivial so far": this node's own realized demand fits
//         capacity AND every ancestor back to the root was ALSO
//         baseline-safe (so this node provably has zero inbound -- see
//         node_within_capacity()/trivial_prefix_ below), and
//     (b) "safe no matter what happens next": every level strictly
//         below this one fits capacity even under ITS OWN worst case
//         (every job at that level materializing) -- a fact about x and
//         Q alone, independent of which branch is examined (see
//         suffix_safe_/level_max_demand_fits() below).
//   Whenever BOTH hold, the entire subtree beneath this node is
//   collapsed into one zero-cost, zero-decision leaf -- merging every
//   (unenumerated) root-to-leaf path passing through it -- and is never
//   expanded, never solved by the GA, and never even visited by
//   ScenarioTree::expand_level(). Only paths that pass through at least
//   one node where this test fails (i.e. where an overassignment is
//   possible) are ever expanded down to where the GA is actually
//   needed. Nodes that fail only (a) or only (b) are still expanded and
//   individually checked (they might yet turn out trivial once inbound
//   is known exactly -- see build_node_instance()), but a fully proven
//   subtree never pays for that per-node bookkeeping at all.
//
// LIMITATION: within a non-aggregated portion of the tree, full
// level-by-level enumeration (ScenarioTree::expand_level) is still used,
// same combinatorial growth as the exact method restricted to that
// portion.
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"
#include "../include/scenario_tree.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <unordered_map>
#include <vector>

namespace ga_recourse {

    // One node's local reallocation problem: materialized jobs owned by
    // the node's single active agent ("owner", agent slot 0) can either
    // stay (slot 0) or move to one of the strictly-later agents
    // (slots 1..m-1). See the file header for why later agents get
    // unlimited capacity here.
    struct Instance {
        int m = 0;   // 1 (owner) + number of later agents considered
        int n = 0;   // number of materialized jobs at this node
        int k = 0;   // number of resource types (== ::Instance::nH)

        std::vector<std::vector<double>> cap;                 // cap[agent][h]
        std::vector<std::vector<std::vector<double>>> use;    // use[agent][job][h]
        std::vector<std::vector<double>> cost;                // cost[agent][job]

        std::vector<int> job_id;         // job_id[job] = real job index r
        std::vector<int> target_agent;   // target_agent[a-1] = real agent id for slot a (a >= 1)
        int owner = -1;                  // real agent id for slot 0
    };

    struct Solution {
        std::vector<int> assign;   // assign[job] in [0, m)
        double cost = 0.0;
    };

    // --- GA building blocks (same structure as ga.cpp/ga.h) -----------
    bool is_feasible(const Instance& inst, const Solution& sol);
    double calculate_penalty(const Instance& inst, const Solution& sol, double penalty_factor = 1e6);
    Solution semi_greedy(const Instance& inst, std::mt19937_64& rng, double alpha = 0.3);
    Solution random_construct(const Instance& inst, std::mt19937_64& rng);
    void shift_local_search(const Instance& inst, Solution& sol, int max_passes = 20);
    void swap_local_search(const Instance& inst, Solution& sol, int max_passes = 20);
    void repair(const Instance& inst, Solution& sol, std::mt19937_64& rng);
    Solution uniform_crossover(const Instance& inst, const Solution& p1, const Solution& p2, std::mt19937_64& rng);
    void mutate(const Instance& inst, Solution& sol, std::mt19937_64& rng, double mutation_rate);

    // Runs the SAME outer algorithm as ga.cpp's gaMRGAP(), structurally:
    //   - initial population = population_size random + population_size
    //     semi-greedy solutions (2*population_size, not pre-trimmed --
    //     see the .cpp for why);
    //   - each of `generations` outer rounds runs an adaptive number of
    //     grow-then-shrink refinement cycles (m, mirroring
    //     mateAndMutateCycle: breed until the population doubles, then
    //     breed-and-shrink back down to its starting size), then "feeds"
    //     in k*population_size fresh candidates;
    //   - m and k both start at 1 and grow every growth_period
    //     generations, capped at max_m/max_k;
    //   - solutions cut during any shrink step are captured into a local
    //     excluded-solutions pool (capped at max_excluded) instead of
    //     discarded outright;
    //   - once threshold_for_worse consecutive rounds pass with no
    //     improvement, the feed step draws from that pool instead of pure
    //     random construction (reintroducing prior diversity rather than
    //     blind restarting);
    //   - the run stops early after stop_after_stagnation consecutive
    //     non-improving rounds, or when time_limit_seconds elapses
    //     (<= 0.0 = unlimited, i.e. `generations` is the only budget,
    //     matching the original behavior before these parameters existed).
    //
    // DELIBERATE DIFFERENCES FROM ga.cpp (not bugs -- see the .cpp's
    // anonymous-namespace comment for the reasoning):
    //   - rng is passed in, not a process-global std::mt19937 -- this is
    //     called once per scenario-tree node and needs to be reproducible
    //     from RecourseEstimator::solve()'s own random_seed;
    //   - the excluded-solutions pool is local to this call, not a global
    //     std::vector<Solution> -- a global pool would leak solutions
    //     across unrelated nodes/instances and rule out ever
    //     parallelizing node solves (see README's "Future work");
    //   - repair()'s shift-vs-swap coin flip uses a proper
    //     uniform_real_distribution against rng, not ga.cpp's
    //     `double p = rand(); if (p < 0.5)` (which -- since rand()
    //     returns an int typically >> 1 -- fires almost never, so
    //     ga.cpp's repair() calls swapLocalSearch almost every time and
    //     shiftLocalSearch almost never; this was not reproduced here);
    //   - is_feasible()/calculate_penalty() use the project-wide EPS
    //     tolerance (constants.h) instead of an exact "> cap" comparison.
    //
    // Trailing parameters all have defaults chosen as a middle ground
    // between the two current call sites (mrgap_ga.cpp's whole-instance
    // solve, population/generations closer to ga.cpp's own n=50/
    // maxOuterGen=400; and RecourseEstimator's per-node solve, much
    // smaller) -- callers with a strong preference either way can pass
    // their own tuned values without touching the ones already using the
    // defaults.
    Solution solve(const Instance& inst, std::mt19937_64& rng,
        int population_size = 20, int generations = 30, double mutation_rate = 0.2,
        double decrease_rate = 0.02, int growth_period = 10, int max_m = 5, int max_k = 3,
        int stop_after_stagnation = 100, int threshold_for_worse = 50,
        std::size_t max_excluded = 50, double time_limit_seconds = 0.0);

    // --- Node-by-node, forward-only tree walk --------------------------
    // Forward-only, non-anticipative estimate of Q(x). Wraps an
    // already-constructed ScenarioTree (build_levels() must have been
    // called) for a fixed master solution x.
    class RecourseEstimator {
    public:
        RecourseEstimator(const ::Instance& instance, ScenarioTree& tree);

        // On by default (unlike TreeSolver's aggregate_trivial_paths_,
        // which defaults off): for THIS heuristic use case, skipping
        // scenarios that provably never need a decision is the entire
        // point -- see the file header's "SCENARIO SELECTION" section.
        // Must be set before solve() to take effect for that call.
        void set_aggregate_trivial_paths(bool value) { aggregate_trivial_paths_ = value; }
        bool aggregate_trivial_paths() const { return aggregate_trivial_paths_; }

        // node_index -> path_probability() for every node collapsed into
        // a single zero-cost, zero-decision leaf by the most recent
        // solve() -- i.e. the root of a fully-trivial subtree, in the
        // sense of the file header's SCENARIO SELECTION section. Empty
        // if aggregate_trivial_paths() is false, or nothing qualified.
        // Summing the values shows how much probability mass never
        // needed a GA at all.
        const std::unordered_map<int, double>& aggregated_leaves() const { return aggregated_leaves_; }

        // Number of real GA instances actually solved by the most
        // recent solve() call -- i.e. nodes that were neither
        // aggregated away nor individually trivial once their exact
        // inbound was known. This is the count of "scenarios (or
        // scenario segments) where some agent is actually overassigned"
        // the class comment refers to.
        int num_ga_solves() const { return num_ga_solves_; }

        // Runs the sweep and returns the rho-weighted total recourse
        // cost estimate, or -infinity if some node is structurally
        // infeasible under x regardless of policy (see file header).
        // random_seed makes the whole run reproducible: every node's GA
        // draws from the same engine, consumed as the sweep proceeds.
        double solve(int ga_population_size = 20, int ga_generations = 30,
            std::uint64_t random_seed = 12345, bool verbose = false);

        // Inspection-only convenience: enumerates and returns the
        // root-to-leaf SCENARIOS a subsequent solve() call would need to
        // touch (i.e. those NOT part of a fully-trivial, provably
        // zero-cost collapsed subtree -- see the file header's SCENARIO
        // SELECTION section), without actually running any GA. If
        // aggregated_trivial is non-null, it is filled with
        // node_index -> path_probability() for every collapsed subtree.
        //
        // NOTE: this performs its OWN tree_.build_levels() +
        // expand_level() pass, appending fresh nodes to the underlying
        // ScenarioTree (which never clears nodes() between passes -- see
        // scenario_tree.h). Calling this and then solve() on the SAME
        // ScenarioTree therefore rebuilds the tree twice, and the node
        // indices returned here will NOT match the ones solve() uses
        // internally. Use this for a quick preview/sanity-check (e.g.
        // "how many scenarios actually need a GA, out of how many
        // leaves"), and use solve(..., verbose=true) if you want the
        // same information alongside the actual computed cost.
        std::vector<int> identify_scenarios(std::unordered_map<int, double>* aggregated_trivial = nullptr);

    private:
        using InboundMap = std::unordered_map<int, std::vector<int>>;

        enum class NodeKind { Trivial, NeedsGA, Infeasible };
        struct NodeBuild {
            NodeKind kind = NodeKind::Trivial;
            Instance instance;   // valid only when kind == NeedsGA
        };

        const ::Instance& instance_;
        ScenarioTree& tree_;

        bool aggregate_trivial_paths_ = true;
        std::vector<bool> suffix_safe_;                    // see level_max_demand_fits()/compute_suffix_safe()
        std::unordered_map<int, double> aggregated_leaves_;
        int num_ga_solves_ = 0;

        // True iff, treating EVERY job owned by this level's agent(s) as
        // materializing simultaneously (the worst case, independent of
        // any actual branch), that agent's capacity still holds. A
        // property of x and Q alone -- computed once per level, reused
        // for every node at it. (Identical in spirit to TreeSolver's own
        // level_max_demand_fits().)
        bool level_max_demand_fits(int level_index) const;

        // Fills suffix_safe_[L] = level_max_demand_fits(L) &&
        // suffix_safe_[L+1] via a single backward scan (suffix_safe_ has
        // one extra trailing slot, vacuously true, for "nothing beyond
        // the last level").
        void compute_suffix_safe();

        // True iff this node's OWN realized demand (ScenarioNode::xi --
        // this exact branch's gamma, NO inbound) already fits capacity
        // for every agent active at its level. Does NOT by itself prove
        // zero inbound; see trivial_prefix in the .cpp for why the
        // prefix back to the root must also be checked.
        bool node_within_capacity(int node_index) const;

        // Enumerates the tree level by level (ScenarioTree::expand_level),
        // collapsing every node build_tree() can prove is the root of a
        // fully-trivial subtree (see file header) into aggregated_leaves_
        // instead of expanding it further. Returns, per level, the node
        // indices that were NOT collapsed (i.e. still need per-node
        // processing -- either individually trivial, in need of a GA
        // solve, or infeasible; decided later by build_node_instance()).
        std::vector<std::vector<int>> build_tree();

        InboundMap compute_inbound(int node_index,
            const std::unordered_map<int, InboundMap>& outbound_by_node) const;

        NodeBuild build_node_instance(int node_index, const InboundMap& inbound) const;
    };

} // namespace ga_recourse

struct GAHeuristicParams {
    int ga_population_size = 20;
    int ga_generations = 30;
    std::uint64_t ga_random_seed = 12345;
    bool ga_aggregate_trivial_paths = true;   // forwarded to RecourseEstimator::set_aggregate_trivial_paths
};
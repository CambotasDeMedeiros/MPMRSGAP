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
// STRUCTURAL INFEASIBILITY, AND WHY IT'S NOT ALWAYS A DEAD END:
//   If a node is over capacity but has no materialized jobs of its own
//   left to shed (everything over the limit arrived as inbound, which
//   -- like Subproblem -- is never eligible for a SECOND reallocation)
//   or has no later agent at all to push to, no LOCAL policy at this
//   node can fix it.
//
//   Unlike the exact method (Subproblem/TreeSolver), this class does
//   NOT solve a joint MIP with cuts feeding back automatically -- each
//   node's local GA is solved independently, forward-only. So a node
//   found structurally infeasible here is frequently just a symptom of
//   *which ancestor pushed what inbound*, not a proof that no
//   non-anticipative policy exists for this x at all: a DIFFERENT
//   choice by the ancestor that produced the offending inbound could
//   easily avoid the overflow.
//
//   BOUNDED BACKTRACKING (mirrors, in spirit, Subproblem's no-good-cut
//   escalation to its parent -- see subproblem.h/tree_solver.h -- but
//   implemented here as a simple forbidden-move list instead of a MIP
//   cut, since there is no CPLEX model to add a row to):
//     1. When node n is found structurally infeasible, walk n's
//        ancestor chain to find the nearest ancestor whose own solved
//        local GA pushed a job into n's owner agent (see find_culprit()
//        in the .cpp). That ancestor's choice is blamed for n's
//        infeasibility.
//     2. That specific (job, target agent) pair is added to the
//        culprit's own forbidden-pairs set (forbidden_pairs_), and the
//        WHOLE forward sweep for this solve() call is restarted from
//        the root, with every node's build_node_instance() now honoring
//        the accumulated forbidden pairs (build_node_instance() encodes
//        "forbidden" as effectively infinite resource usage for that
//        (job, target) pair in the local GA model -- see the .cpp --
//        so ordinary GA feasibility/penalty logic naturally avoids it,
//        no changes needed to the GA machinery itself).
//     3. Each culprit node gets a small, bounded number of such retries
//        (GAHeuristicParams::max_backtrack_attempts_per_node), and the
//        whole solve() call has an overall retry budget
//        (GAHeuristicParams::max_total_backtracks), so this always
//        terminates.
//     4. If a node is STILL infeasible after its culprit's retry budget
//        is exhausted (or no culprit could be identified -- e.g. the
//        node's own baseline demand alone already exceeds capacity, an
//        even rarer case given the master's own capacity constraints):
//          - If the node is at level 0 (no ancestor to blame at all,
//            mirroring TreeSolver::classify_level's level-0 special
//            case), the WHOLE x is reported infeasible (-infinity),
//            exactly as before.
//          - Otherwise, the sweep does NOT fail the whole x outright.
//            Instead a large, path-probability-weighted PENALTY is
//            added to the total (mirroring calculate_penalty()'s own
//            spirit, just promoted to the cross-node level), the node
//            is treated as a zero-decision leaf, and the sweep
//            continues. This keeps a merely-marginal x usable by the
//            outer heuristic loop (heuristic_runner.h) instead of
//            discarding it entirely the moment one node's local GA
//            choice turns out to be a poor fit.
//
// TOTAL COST:
//   total = sum over EVERY node visited of
//           ScenarioTree::path_probability(node) * local_cost(node)
//           + (path_probability-weighted penalty terms, if any -- see
//             above)
//   This is the same rho-weighted-sum identity tree_solver.h derives for
//   the exact method (see its "WHY THE OBJECTIVE = rho *
//   total_recourse_cost" section) -- it only relies on how probability
//   decomposes over the tree, not on how each node's own decision was
//   computed, so it holds unchanged for a heuristic (GA-decided) node
//   policy too, and unchanged again with a penalty term folded in the
//   same way.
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

#include <cstdint>
#include <optional>
#include <random>
#include <unordered_map>
#include <utility>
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

    // Runs a compact grow/shrink GA cycle (same spirit as ga.cpp's
    // gaMRGAP() outer loop, minus file logging / exclusion pools -- this
    // is meant to be called many times, once per non-trivial node) and
    // returns the best feasible-or-least-penalized solution found.
    Solution solve(const Instance& inst, std::mt19937_64& rng,
        int population_size = 20, int generations = 30, double mutation_rate = 0.2);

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

        // Bounded-backtracking knobs -- see file header's "BOUNDED
        // BACKTRACKING" section. Must be set before solve() to take
        // effect for that call. Defaults match GAHeuristicParams's own
        // defaults, so a caller that never touches these gets the same
        // bounded-retry behavior automatically.
        void set_max_backtrack_attempts_per_node(int value) { max_backtrack_attempts_per_node_ = value; }
        int max_backtrack_attempts_per_node() const { return max_backtrack_attempts_per_node_; }
        void set_max_total_backtracks(int value) { max_total_backtracks_ = value; }
        int max_total_backtracks() const { return max_total_backtracks_; }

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

        // Diagnostics for the bounded-backtracking mechanism, valid
        // after the most recent solve() call. See file header.
        //   num_backtracks()       : total forbidden-pair retries fired
        //                            (i.e. how many times the whole
        //                            sweep had to restart because SOME
        //                            node's local GA choice needed to be
        //                            forbidden upstream).
        //   num_penalized_nodes()  : nodes that were STILL infeasible
        //                            after their culprit's retry budget
        //                            was exhausted, and were therefore
        //                            penalized instead of failing the
        //                            whole x (see file header).
        //   accrued_penalty()      : the total path-probability-weighted
        //                            penalty folded into the most recent
        //                            solve()'s returned value. 0.0 if no
        //                            node was ever penalized.
        int num_backtracks() const { return total_backtracks_; }
        int num_penalized_nodes() const { return num_penalized_nodes_; }
        double accrued_penalty() const { return accrued_penalty_; }

        // Runs the sweep and returns the rho-weighted total recourse
        // cost estimate (INCLUDING any accrued penalty -- see file
        // header), or -infinity if some node is structurally infeasible
        // under x with no ancestor left to blame and no backtracking
        // budget remaining (see file header's BOUNDED BACKTRACKING
        // section for exactly when this still happens). random_seed
        // makes the whole run reproducible: every node's GA draws from
        // the same engine, consumed as the sweep proceeds -- restarted
        // fresh (same seed) at the start of every backtrack retry, so a
        // repeated solve() call with the same seed and forbidden-pair
        // history is itself reproducible.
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

        // --- Bounded-backtracking state (see file header) -------------
        int max_backtrack_attempts_per_node_ = 3;
        int max_total_backtracks_ = 50;

        // node_index -> (job_id, target_agent) pairs this node's local
        // GA must treat as structurally infeasible. Accumulated across
        // backtrack attempts WITHIN one solve() call; cleared at the
        // start of every solve().
        std::unordered_map<int, std::vector<std::pair<int, int>>> forbidden_pairs_;

        // culprit node_index -> number of forbidden pairs added to it so
        // far this solve() call (i.e. retries already spent blaming this
        // node specifically).
        std::unordered_map<int, int> backtrack_attempts_;

        int total_backtracks_ = 0;       // whole-solve() retry budget consumed so far
        int num_penalized_nodes_ = 0;    // nodes penalized instead of failing outright
        double accrued_penalty_ = 0.0;   // total penalty folded into the last solve()'s return value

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

        // forbidden : (job_id, target_agent) pairs that must be treated
        // as structurally impossible in THIS node's local model (see
        // file header's BOUNDED BACKTRACKING section) -- encoded as
        // effectively infinite resource usage for that (job, target)
        // slot, so ordinary GA feasibility/penalty logic naturally
        // avoids it without any change to the GA machinery itself.
        NodeBuild build_node_instance(int node_index, const InboundMap& inbound,
            const std::vector<std::pair<int, int>>& forbidden) const;

        // Walks node_index's ancestor chain (nearest first) looking for
        // the most recent ancestor whose already-computed outbound
        // decision (outbound_by_node) pushed a job into node_index's own
        // owner agent -- i.e. the ancestor decision responsible for
        // node_index's structural infeasibility. Returns
        // {ancestor_node_index, job_id} of the (somewhat arbitrarily
        // chosen -- see .cpp) offending job, or {-1, -1} if no such
        // ancestor exists (node_index's own level has no active agent,
        // or truly nothing was ever pushed here -- see file header for
        // why this should be rare given the master's own capacity
        // constraints).
        std::pair<int, int> find_culprit(int node_index,
            const std::unordered_map<int, InboundMap>& outbound_by_node) const;
    };

} // namespace ga_recourse

struct GAHeuristicParams {
    int ga_population_size = 10;
    int ga_generations = 50;
    std::uint64_t ga_random_seed = 12345;
    bool ga_aggregate_trivial_paths = true;   // forwarded to RecourseEstimator::set_aggregate_trivial_paths

    // Bounded-backtracking knobs, forwarded to
    // RecourseEstimator::set_max_backtrack_attempts_per_node() /
    // set_max_total_backtracks() -- see ga_heuristic.h's file header
    // "BOUNDED BACKTRACKING" section for what these bound.
    int ga_max_backtrack_attempts_per_node = 10;
    int ga_max_total_backtracks = 100;
};
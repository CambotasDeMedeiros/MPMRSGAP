// ga_heuristic.h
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
//   only current-level agents' capacity (own and peers') is checked here; 
//   later agents' capacity is deferred. A later agent's real capacity is 
//   verified later, when THAT agent's own node is processed (by then, 
//   its xi plus everything that has arrived by then is fully known).
//   Pretending we could check it now would require knowing what 
//   else will be pushed there from other branches, or how the target's
//   OWN future materializes -- exactly the future information this node 
//   is not entitled to yet.
//
// TRIVIAL NODES ("if nothing is overassigned, don't create it"):
//   If a node's own realized demand, PLUS whatever has already arrived
//   as inbound, already fits its agent's capacity, there is nothing to
//   reallocate: local cost is exactly 0 and no GA instance is ever
//   built for that node (mirrors Subproblem::trivial_).
//
// STRUCTURAL INFEASIBILITY AND BOUNDED BACKTRACKING:
//   If a node is over capacity but has no materialized jobs of its own
//   left to shed (everything over the limit arrived as inbound, which
//   -- like Subproblem -- is never eligible for a SECOND reallocation)
//   or has no same-period peer and no later agent to push to, no LOCAL policy at THAT
//   node can fix it. Rather than failing the whole x outright the
//   moment this is discovered, solve() blames the nearest ancestor
//   whose CURRENT decision actually pushed a job into this node's
//   owner (see find_culprit()) and asks that ancestor to try a
//   different one of its own already-computed candidate solutions
//   instead -- see "NODE-LEVEL SOLUTION MEMORY / BOUNDED BACKTRACKING"
//   below. Only when there is no ancestor to blame at all (the node is
//   at level 0, or nothing was ever pushed into it -- its own realized
//   demand alone is already over capacity) is the whole x reported
//   infeasible (-infinity), same as before this mechanism existed.
//
//   A SECOND, related case is now also routed through this same
//   mechanism: a node classified NeedsGA (i.e. a real reallocation
//   target -- a same-period peer or a later agent -- provably exists)
//   whose local GA nonetheless returns its best candidate still
//   capacity-infeasible (only penalized, per ga_recourse::solve()'s own
//   calculate_penalty()). solve() checks is_feasible() on the chosen
//   candidate before accepting it; if it fails, this is treated exactly
//   like a structural infeasibility and backtracked the same way. The
//   one difference: find_culprit() can legitimately find no ancestor
//   responsible (the overload isn't from exogenous inbound at all, just
//   a GA that hasn't found the reallocation it's known to have room
//   for) -- in that case solve() blames the node ITSELF (self-blame
//   fallback), penalizing and re-ranking its own candidate pool exactly
//   as it would an ancestor's, and eventually triggering a full fresh
//   GA resolve for it once ga_max_backtrack_attempts_per_node distinct
//   candidates have each been tried. This is the actual fix for "the GA
//   just didn't find it yet", rather than silently accepting an
//   inflated, capacity-violating candidate into the total.
//
// NODE-LEVEL SOLUTION MEMORY / BOUNDED BACKTRACKING:
//   Each node's local GA solve doesn't just return ONE best assignment
//   -- solve() keeps a whole ranked CandidatePool of distinct
//   alternatives for it (via ga_recourse::solve()'s top_solutions_out
//   parameter), so a later node's infeasibility can be answered by
//   picking the blamed node's next-best DIFFERENT candidate, instead of
//   either failing the whole x outright or paying for a brand-new GA
//   run every single time this happens:
//     1. The blamed ("culprit") node's CURRENTLY active candidate is
//        marked bad: a fixed penalty (kNodePenaltyFactor) is added to
//        its own cost and remembered (penalties_), so every future pool
//        built for that node -- including a later full regeneration --
//        re-applies it. This is a DEMOTION, not an exclusion: a
//        penalized candidate can still end up chosen again if nothing
//        better is ever found, but then it visibly carries that large
//        cost into the total, discouraging (not forbidding) the search
//        from reusing this x.
//     2. The pool is re-sorted; its new best entry (rank 0) becomes the
//        culprit's active choice, and the WHOLE forward sweep restarts
//        from the root -- cheaply, since every node's pool computed so
//        far is memoized and simply re-selected without another GA
//        call, EXCEPT for the culprit's own proper descendants (their
//        inbound may now differ, since the culprit's outbound may have
//        changed) -- those pools are invalidated and rebuilt fresh on
//        the next attempt.
//     3. Once GAHeuristicParams::ga_max_backtrack_attempts_per_node
//        distinct candidates at one node have each been tried and
//        penalized this way (the "top 5", by default), that node's pool
//        is thrown away and regenerated from scratch via a fresh GA run
//        (a "full resolve") instead of continuing to cycle through an
//        exhausted pool -- existing penalties are still re-applied to
//        the new pool, so previously-blamed assignments stay demoted
//        even across a regeneration.
//     4. GAHeuristicParams::ga_max_total_backtracks bounds the OVERALL
//        number of backtrack events across one solve() call,
//        guaranteeing termination: if exceeded, x is reported
//        infeasible (-infinity), same as a node with no ancestor to
//        blame.
//   All of this state (candidate_pools_, current_choice_, penalties_,
//   num_backtracks_, accrued_penalty_) is local to one solve() call --
//   cleared at its start, never carried over to the next call (e.g. the
//   next round's different x in heuristic_runner.cpp).
//
// PARALLELISM (see parallel_for.h, worker_threads in constants.h):
//   Within one tree level, every node's inbound depends only on
//   STRICTLY EARLIER levels, so solve() handles a level in three phases:
//     A. (serial)   compute each node's inbound and local instance, and
//                   find the first structurally infeasible node, if any;
//     B. (parallel) run the GA for every node that needs a fresh pool
//                   (only nodes BEFORE the first infeasible one);
//     C. (serial)   in node order, pick each node's active candidate,
//                   record its outbound, and accumulate the total --
//                   exactly the same bookkeeping as the sequential sweep.
//   Each parallel GA uses its own rng seeded from (one base seed drawn
//   from the caller's rng, node index, backtrack count), so the result
//   is identical for ANY thread count. (It is not identical to the
//   pre-parallel code's results, which shared one rng stream.)
//
// TOTAL COST:
//   total = sum over EVERY node visited of
//           ScenarioTree::path_probability(node) * local_cost(node)
//   This is the same rho-weighted-sum identity tree_solver.h derives for
//   the exact method (see its "WHY THE OBJECTIVE = rho *
//   total_recourse_cost" section) -- it only relies on how probability
//   decomposes over the tree, not on how each node's own decision was
//   computed, so it holds unchanged for a heuristic (GA-decided) node
//   policy too, penalized candidates included (a penalty is just an
//   inflated local_cost at the node it was applied to).
//
// MULTIPLE AGENTS PER PERIOD: supported. A level's agents are both
// owners of their own jobs and real, capacity-checked PEER targets for
// each other's jobs (bidirectional, same period); every agent at a
// strictly later level is a one-directional, capacity-deferred target.
// See build_node_instance() and Subproblem's own generalization notes.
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
#include "../include/tree_solver.h"   // ScenarioSolution (per-scenario w/gamma snapshot)

#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <unordered_map>
#include <chrono>
#include <vector>

// Tuning parameters for RecourseEstimator::solve() and every
// ga_recourse::solve() call it makes. Declared BEFORE namespace
// ga_recourse because RecourseEstimator holds one by value.
//
// CONSISTENCY NOTES (keep these true when editing the defaults):
//   - ga_stop_after_stagnation and ga_threshold_for_worse count
//     consecutive non-improving outer generations, so both must be
//     < ga_generations or they can never fire; ga_threshold_for_worse
//     should also be < ga_stop_after_stagnation, or the "feed from the
//     excluded pool" phase never gets a chance to run before stopping.
//   - m and k grow as 1 + generation / ga_growth_period, so they reach
//     at most 1 + (ga_generations - 1) / ga_growth_period; ga_max_m /
//     ga_max_k above that are never reached.
struct GAHeuristicParams {
    int ga_population_size = 20;
    int ga_generations = 30;
    double ga_mutation_rate = 0.2;
    double ga_decrease_rate = 0.02;
    int ga_growth_period = 6;               // m reaches 1 + 29/6 = 5 (== ga_max_m), k is capped at ga_max_k
    int ga_max_m = 5;
    int ga_max_k = 3;
    int ga_stop_after_stagnation = 12;      // < ga_generations, so early stopping can fire
    int ga_threshold_for_worse = 6;         // < ga_stop_after_stagnation, so the excluded-pool feed can fire
    std::size_t ga_max_excluded = 50;

    bool ga_aggregate_trivial_paths = true;
    int ga_max_backtrack_attempts_per_node = 3;
    int ga_max_total_backtracks = 50;
};

namespace ga_recourse {

    // One node's local reallocation problem: materialized jobs owned by the node's current-level agents
    // (the first #agents slots, real capacity, same-period peers can trade) can stay, move to a same-period
    // peer, or move to an agent at a strictly later level (remaining slots, capacity deferred). 
    // See build_node_instance() in ga_heuristic.cpp.
    struct Instance {
        int m = 0;   // number of candidate slots. For RecourseEstimator's per-node model:
                     // (# current-level agents -- each both a real owner-of-record for its
                     // own jobs AND a real, capacity-checked peer target for every OTHER
                     // current-level agent's jobs) + (# agents at every strictly later level,
                     // one-directional, capacity-DEFERRED targets -- see file header). For
                     // mrgap_ga.cpp's whole-instance use, m = nN, one slot per real agent.
        int n = 0;   // number of materialized jobs at this node
        int k = 0;   // number of resource types (== ::Instance::nH)

        std::vector<std::vector<double>> cap;                 // cap[agent][h]
        std::vector<std::vector<std::vector<double>>> use;    // use[agent][job][h]
        std::vector<std::vector<double>> cost;                // cost[agent][job]

        // job_id[job]    = real job index r.
        // job_owner[job] = real agent id job_id[job] belongs to in the master solution x
        //                  (its "home" slot -- cost 0 there, real capacity already counted
        //                  via that agent's own xi).
        // agent_id[slot] = real agent id local slot `slot` represents (peer or later --
        //                  RecourseEstimator distinguishes them only via cap/use, not here).
        // All three left empty/unused by mrgap_ga.cpp (slot == real agent id, 1:1 already).
        std::vector<int> job_id;
        std::vector<int> job_owner;
        std::vector<int> agent_id;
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
    // top_solutions_out / top_solutions_count (NEW): when
    // top_solutions_out is non-null, it is filled with up to
    // top_solutions_count DISTINCT (by assignment; cheapest instance of
    // each duplicate kept) solutions drawn from the SAME final
    // population used to pick the single returned best, sorted ascending
    // by cost -- i.e. (*top_solutions_out)[0] always equals the returned
    // Solution when top_solutions_count >= 1. This is what lets a caller
    // (RecourseEstimator's node-level candidate pool -- see this file's
    // "NODE-LEVEL SOLUTION MEMORY" section) fall back to a genuinely
    // different alternative without paying for another full GA run.
    // Left at nullptr (default), this call behaves byte-for-byte as
    // before this parameter existed.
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
        std::size_t max_excluded = 50, double time_limit_seconds = 0.0,
        std::vector<Solution>* top_solutions_out = nullptr, std::size_t top_solutions_count = 3);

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
        // recent solve() call -- every FRESH population build (a
        // node's first visit, or a "full resolve" triggered by bounded
        // backtracking -- see the file header) counts once; simply
        // re-selecting an already-computed candidate from an existing
        // pool does NOT.
        int num_ga_solves() const { return num_ga_solves_; }

        // Number of backtrack EVENTS (one node's child found infeasible,
        // triggering a penalize-and-retry step at the blamed ancestor --
        // see the file header's "NODE-LEVEL SOLUTION MEMORY" section)
        // during the most recent solve() call.
        int num_backtracks() const { return num_backtracks_; }

        // Number of distinct (node, candidate assignment) pairs
        // penalized across every node touched by the most recent
        // solve() call (i.e. the total size of the penalties_ memory --
        // see the file header). A high count relative to the tree's own
        // size is a signal that this x is landing close to infeasible.
        int num_penalized_solutions() const;

        // Total penalty mass (num_penalized_solutions() * kNodePenaltyFactor,
        // computed incrementally) added across every DISTINCT (node,
        // candidate) pair penalized during the most recent solve() call.
        // Does not, by itself, mean the returned total is unreliable --
        // a penalized candidate only actually contributes this cost to
        // the returned total if it ends up chosen as some node's final
        // active solution (see the file header).
        double accrued_penalty() const { return accrued_penalty_; }

        // Runs the sweep and returns the rho-weighted total recourse
        // cost estimate, or -infinity if the backtracking mechanism
        // above (see the file header's "NODE-LEVEL SOLUTION MEMORY /
        // BOUNDED BACKTRACKING" section) could not find any way to make
        // x feasible -- either because some infeasible node has no
        // ancestor left to blame, or because max_total_backtracks was
        // exhausted first. The run is reproducible through the caller's rng
        // (one base seed is drawn, per-node seeds are derived from it). 
        // Tuning comes from GAHeuristicParams, including 
        // ga_max_backtrack_attempts_per_node and ga_max_total_backtracks; 
        // there are no separate random_seed / max_* parameters.
        //
        // max_backtrack_attempts_per_node: how many of a blamed node's
        // own distinct candidate solutions are tried (penalize, re-rank,
        // retry the sweep) before that node's pool is thrown away and
        // regenerated from scratch via a fresh GA run (a "full
        // resolve"). Mirrors GAHeuristicParams::ga_max_backtrack_attempts_per_node.
        //
        // max_total_backtracks: hard cap on the total number of
        // backtrack events across the whole call, guaranteeing
        // termination. Mirrors GAHeuristicParams::ga_max_total_backtracks.
        double solve(std::mt19937_64& rng, const GAHeuristicParams& params, bool verbose = false);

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

        // Optional wall-clock deadline, mirroring TreeSolver::set_deadline()
        // (tree_solver.h). Polled at the top of every forward-sweep attempt
        // and before each node's build/GA-solve inside solve(); also forwarded
        // (as remaining time) into every ga_recourse::solve() call this makes,
        // so one slow node-level GA run can't itself blow far past it either.
        void set_deadline(std::chrono::steady_clock::time_point deadline) { deadline_ = deadline; }

        // True iff the most recent solve() call returned early because the
        // deadline passed, rather than because x was proven infeasible under
        // the TRUE recourse model. Both cases return -infinity from solve()
        // itself, so this is the only way to tell them apart -- callers must
        // NOT cache a timed-out result as a proven infeasibility.
        bool timed_out() const { return timed_out_; }

        // Per-scenario snapshot of the reallocation decisions taken by the most recent
        // solve() that returned a finite cost: one ScenarioSolution per root-to-leaf
        // scenario (probability, dense gamma, dense w), where w[i][j][r] = 1 iff the GA's
        // chosen policy moved job r from agent i to agent j at some node on that path.
        // A collapsed (aggregated) trivial subtree yields ONE leaf with w == 0 (gamma only
        // populated down to the level where it was collapsed). Plain data: it stays valid
        // after this estimator/tree are destroyed. Empty if the last solve() was infeasible
        // or timed out. Call it BEFORE this estimator or its ScenarioTree go out of scope.
        std::vector<ScenarioSolution> per_scenario_solutions() const;

    private:
        using InboundMap = std::unordered_map<int, std::vector<int>>;

        enum class NodeKind { Trivial, NeedsGA, Infeasible };
        struct NodeBuild {
            NodeKind kind = NodeKind::Trivial;
            Instance instance;   // valid only when kind == NeedsGA
            int infeasible_agent = -1;  // valid only when kind == Infeasible: the real agent id
                                        // whose own demand + exogenous inbound exceeds capacity
                                        // with no local fix possible (see find_culprit())
        };

        // Snapshot of the params passed to the current solve() call --
        // read by regenerate_pool() so every GA run this call makes uses
        // the SAME tuning, instead of the previous hardcoded literals.
        GAHeuristicParams params_;

        // --- NODE-LEVEL SOLUTION MEMORY (see file header) -------------------

        // One node's memoized GA output: a ranked (ascending, possibly
        // penalized, cost) pool of distinct candidate solutions, plus
        // enough bookkeeping to know when to re-rank vs. regenerate it.
        struct CandidatePool {
            Instance gi;                        // this node's own local reallocation instance -- fixed as long as this node's inbound doesn't change; cached so a "full resolve" doesn't need the caller to reconstruct it
            std::vector<Solution> candidates;   // ascending by (possibly penalized) cost, deduplicated by assignment -- see ga_recourse::solve()'s top_solutions_out parameter
            std::size_t active_index = 0;       // index into candidates currently in use as this node's chosen decision
            int attempts = 0;                   // distinct active_index values tried since this pool was last (re)generated -- compared against max_backtrack_attempts_per_node in solve()
        };

        // Hash functor for a Solution's assign vector, so it can key
        // penalties_ (std::vector has no default std::hash
        // specialization). Same order-sensitive combine used elsewhere
        // in this project (see sa_heuristic.h's OwnerOfHash) -- fine
        // here since assign[job] is always positional.
        struct VectorIntHash {
            std::size_t operator()(const std::vector<int>& v) const noexcept {
                std::size_t seed = v.size();
                for (int x : v) {
                    seed ^= static_cast<std::size_t>(x) + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2); // boost-style hash_combine, order sensitive
                }
                return seed;
            }
        };

        // Fixed penalty added to a blamed candidate's own cost the first
        // time it's marked bad (see the file header) -- matches
        // ga_recourse::solve()'s own internal penalty_factor magnitude
        // (see the .cpp's calculate_penalty() default), so a penalized
        // node-level candidate and a capacity-infeasible whole-instance
        // GA solution are penalized on the same order of magnitude.
        static constexpr double kNodePenaltyFactor = 1e6;

        const ::Instance& instance_;
        ScenarioTree& tree_;

        bool aggregate_trivial_paths_ = true;
        std::vector<bool> suffix_safe_;                    // see level_max_demand_fits()/compute_suffix_safe()
        std::unordered_map<int, double> aggregated_leaves_;
        int num_ga_solves_ = 0;

        // --- Per-scenario output bookkeeping (see per_scenario_solutions()) ---
        // node_index -> the (owner, target, job) reallocations chosen at that node in the
        // FINAL, fully feasible forward sweep of the most recent solve().
        struct NodeMove { int owner; int target; int job; };
        std::unordered_map<int, std::vector<NodeMove>> node_moves_;
        std::vector<int> final_leaves_;    // last-level kept nodes of the most recent solve()
        bool have_solution_ = false;       // true iff the most recent solve() returned a finite cost

        // node_index -> its current candidate pool, populated the first
        // time this node is visited during a solve() call and kept (or
        // regenerated -- see the backtrack step in solve()) for the
        // remainder of that call. Cleared at the start of every solve().
        std::unordered_map<int, CandidatePool> candidate_pools_;

        // node_index -> the Solution actually chosen for it during the
        // most recently completed pass over it in the current sweep
        // attempt (i.e. candidate_pools_[node].candidates[active_index]
        // at the moment it was last used). Kept so a backtrack step can
        // look up exactly which assignment to blame at the culprit node.
        std::unordered_map<int, Solution> current_choice_;

        // node_index -> {assignment -> penalty}. An assignment appearing
        // here for a node means: choosing it at that node has, at some
        // point during this solve() call, led to a downstream node being
        // structurally infeasible. Every candidate pool (freshly built
        // or regenerated) for that node has this penalty added to that
        // exact assignment's cost (see apply_penalties_and_sort()), so
        // it naturally sinks toward the bottom of the ranking --
        // DISCOURAGED, not excluded (see the file header). Persists for
        // the entire solve() call; never cleared by a backtrack.
        std::unordered_map<int, std::unordered_map<std::vector<int>, double, VectorIntHash>> penalties_;

        int num_backtracks_ = 0;
        double accrued_penalty_ = 0.0;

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

        // --- NODE-LEVEL SOLUTION MEMORY helpers -----------------------------

        // Adds any stored penalty (penalties_[node_index][s.assign]) to
        // each solution's own cost, in place, then re-sorts `candidates`
        // ascending by the resulting (possibly-penalized) cost. Called
        // every time a node's pool is (re)built, so a previously-blamed
        // assignment stays demoted even across a full regeneration.
        void apply_penalties_and_sort(int node_index, std::vector<Solution>& candidates) const;

        // Runs a fresh ga_recourse::solve() for `gi` (a "full resolve"
        // -- see file header), keeps up to `top_k` distinct candidates,
        // applies penalties_[node_index], and stores the result into
        // `pool` (also caching `gi` itself, so a LATER regeneration of
        // this same node doesn't need the caller to reconstruct it).
        // Increments num_ga_solves_.
        void regenerate_pool(int node_index, const Instance& gi, std::mt19937_64& rng,
            int top_k, CandidatePool& pool);

        // The GA part of regenerate_pool(), WITHOUT touching any member
        // that changes (num_ga_solves_): reads only params_, penalties_
        // and the deadline, so several calls -- each with its own rng and
        // its own `pool` -- can run concurrently (see the level-parallel
        // phase in solve()).
        void build_pool(int node_index, const Instance& gi, std::mt19937_64& rng,
            int top_k, CandidatePool& pool) const;

        // True iff node_index is a strict descendant of ancestor (walks
        // the parent chain via tree_.nodes()[...].parent).
        bool is_descendant_of(int node_index, int ancestor) const;

        // Finds the nearest strict ancestor of infeasible_node whose
        // CURRENTLY active outbound decision (outbound_by_node) pushes
        // at least one job into infeasible_node's own owning agent --
        // the node to blame for infeasible_node's infeasibility (see
        // file header). Returns -1 if no such ancestor exists
        // (infeasible_node is at level 0, or nothing was ever pushed
        // into it -- the latter meaning the infeasibility is intrinsic
        // to its own realized demand alone, with no one to blame).
        int find_culprit(int infeasible_node, int infeasible_agent,
            const std::unordered_map<int, InboundMap>& outbound_by_node) const;

        std::optional<std::chrono::steady_clock::time_point> deadline_;
        bool timed_out_ = false;

        bool deadline_passed() const {
            return deadline_.has_value() && std::chrono::steady_clock::now() >= *deadline_;
        }

        // Seconds remaining until deadline_, or 0.0 ("unlimited", matching
        // ga_recourse::solve()'s own time_limit_seconds convention) if no
        // deadline was ever set.
        double remaining_seconds() const;
    };

} // namespace ga_recourse

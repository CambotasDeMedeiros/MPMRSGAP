// ga_heuristic.cpp
// -----------------------------------------------------------------------
// See ga_heuristic.h for the design rationale (non-anticipativity via
// per-node solving, "infinite" target capacity, trivial-node skipping,
// the rho-weighted total-cost identity, and -- new in this revision --
// node-level solution memory / bounded backtracking).
// -----------------------------------------------------------------------
#include "../include/ga_heuristic.h"
#include "../include/constants.h"
#include "../include/parallel_for.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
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

    // ------------------------------------------------------------------
    // Population-management helpers mirroring ga.cpp's own free functions
    // (constructPopulation[Excluded], select/addExcluded, mateAndMutate/
    // mateAndMutateCycle), adapted to take rng and an excluded-solutions
    // pool as EXPLICIT parameters instead of ga.cpp's global
    // std::mt19937 rng / global excludedSolutions vector. Kept file-local
    // (anonymous namespace): solve() below is the only public entry
    // point, exactly as before -- these are implementation details of
    // it, not separately useful to a caller the way the building blocks
    // above (semi_greedy, mutate, repair, ...) are.
    //
    // WHY NOT GLOBAL STATE, LIKE ga.cpp: ga.cpp's excludedSolutions is a
    // single process-wide pool shared across every call to gaMRGAP().
    // Here, solve() is invoked once per scenario-tree NODE (see
    // RecourseEstimator::solve()), often many times per tree and
    // interleaved across many different x* candidates in the outer
    // Nested-LBBD or SA/GA heuristic loop -- a global pool would leak
    // solutions from one node's local reallocation problem into a
    // completely unrelated node's, and would rule out ever parallelizing
    // node solves (flagged as future work in the README). A local,
    // per-call pool keeps every solve() call self-contained and
    // reproducible from its own rng seed alone, at the cost of never
    // reusing diversity across nodes/rounds -- exactly the trade-off
    // already made for rng itself.
    // ------------------------------------------------------------------
    namespace {

        bool is_same_solution(const Solution& a, const Solution& b) {
            return a.assign == b.assign;
        }

        // Inserts s into excluded_pool (kept sorted ascending by cost,
        // capped at max_excluded), deduplicating against an existing
        // entry with the identical assignment (keeping whichever is
        // cheaper) -- same logic as ga.cpp's addExcluded(), just against
        // an explicit pool instead of the global excludedSolutions.
        void add_excluded(std::vector<Solution>& excluded_pool, Solution s, std::size_t max_excluded) {
            auto cost_less = [](const Solution& a, const Solution& b) { return a.cost < b.cost; };

            auto dup = std::find_if(excluded_pool.begin(), excluded_pool.end(),
                [&](const Solution& e) { return is_same_solution(e, s); });
            if (dup != excluded_pool.end()) {
                if (s.cost < dup->cost) {
                    *dup = std::move(s);
                    std::sort(excluded_pool.begin(), excluded_pool.end(), cost_less);
                }
                return;
            }

            if (excluded_pool.size() < max_excluded) {
                auto pos = std::lower_bound(excluded_pool.begin(), excluded_pool.end(), s, cost_less);
                excluded_pool.insert(pos, std::move(s));
            }
            else if (!excluded_pool.empty() && s.cost < excluded_pool.back().cost) {
                excluded_pool.pop_back();
                auto pos = std::lower_bound(excluded_pool.begin(), excluded_pool.end(), s, cost_less);
                excluded_pool.insert(pos, std::move(s));
            }
        }

        // Truncates pop to target_size (or just sorts it, if it's already
        // that size or smaller), feeding every solution cut off the top
        // into excluded_pool -- provided it isn't itself penalty-laden
        // (cost >= penalty_factor, i.e. still capacity-infeasible), same
        // "only keep what's actually useful diversity" rule as ga.cpp's
        // select().
        std::vector<Solution> select_and_capture(std::vector<Solution> pop, int target_size,
            std::vector<Solution>& excluded_pool, double penalty_factor, std::size_t max_excluded) {
            auto cost_less = [](const Solution& a, const Solution& b) { return a.cost < b.cost; };

            if (static_cast<int>(pop.size()) > target_size) {
                std::partial_sort(pop.begin(), pop.begin() + target_size, pop.end(), cost_less);
                for (auto it = pop.begin() + target_size; it != pop.end(); ++it) {
                    if (it->cost < penalty_factor) {
                        add_excluded(excluded_pool, std::move(*it), max_excluded);
                    }
                }
                pop.resize(target_size);
            }
            else {
                std::sort(pop.begin(), pop.end(), cost_less);
            }
            return pop;
        }

        std::vector<Solution> construct_population(const Instance& inst, std::mt19937_64& rng, int size) {
            std::vector<Solution> pop;
            pop.reserve(static_cast<std::size_t>(size) * 2);
            for (int i = 0; i < size; ++i) pop.push_back(random_construct(inst, rng));
            for (int i = 0; i < size; ++i) pop.push_back(semi_greedy(inst, rng));
            return pop;
        }

        // Mirrors ga.cpp's constructPopulationExcluded(): mostly fresh
        // random/semi-greedy solutions, topped up with a shuffled sample
        // of previously-excluded ones -- used as the "feed" step once the
        // search has been stagnant for a while, to reintroduce diversity
        // instead of just throwing more blind random search at it.
        std::vector<Solution> construct_population_excluded(const Instance& inst, std::mt19937_64& rng,
            int size, const std::vector<Solution>& excluded_pool) {
            std::vector<Solution> pop;
            pop.reserve(static_cast<std::size_t>(size) * 2);

            const int available = static_cast<int>(excluded_pool.size());
            const int m = std::min(available, static_cast<int>(1.5 * size));
            const int n = (2 * size - m) / 2;
            const int remainder = 2 * size - (2 * n + m);

            for (int i = 0; i < n; ++i) pop.push_back(random_construct(inst, rng));
            for (int i = 0; i < n; ++i) pop.push_back(semi_greedy(inst, rng));
            if (remainder > 0) pop.push_back(random_construct(inst, rng));

            std::vector<int> indices(available);
            std::iota(indices.begin(), indices.end(), 0);
            std::shuffle(indices.begin(), indices.end(), rng);
            for (int i = 0; i < m; ++i) {
                pop.push_back(excluded_pool[indices[i]]);
            }
            return pop;
        }

        const Solution& tournament_pick(const std::vector<Solution>& pop, std::mt19937_64& rng, int tournament_size = 4) {
            std::uniform_int_distribution<int> pick(0, static_cast<int>(pop.size()) - 1);
            int best = pick(rng);
            for (int t = 1; t < tournament_size; ++t) {
                const int challenger = pick(rng);
                if (pop[challenger].cost < pop[best].cost) best = challenger;
            }
            return pop[best];
        }

        // One child, bred from two tournament-picked parents -- mirrors
        // ga.cpp's mateAndMutate(), minus the "next = pop" copy (the
        // caller already owns pop and just appends the returned child
        // itself).
        Solution mate_and_mutate_step(const std::vector<Solution>& pop, const Instance& inst,
            std::mt19937_64& rng, double mutation_rate) {
            const Solution& p1 = tournament_pick(pop, rng);
            const Solution& p2 = tournament_pick(pop, rng);
            Solution child = uniform_crossover(inst, p1, p2, rng);
            mutate(inst, child, rng, mutation_rate);
            repair(inst, child, rng);
            return child;
        }

        // Grow-then-shrink cycle -- mirrors ga.cpp's mateAndMutateCycle()
        // exactly: a divergent phase breeds children (uncut) until the
        // population has doubled, then a convergent phase keeps breeding
        // while shrinking back down to the starting size, a small
        // decrease_rate fraction at a time (at least 2 per step), feeding
        // every solution cut along the way into excluded_pool.
        std::vector<Solution> mate_and_mutate_cycle(std::vector<Solution> P, const Instance& inst,
            std::mt19937_64& rng, double mutation_rate, double decrease_rate,
            std::vector<Solution>& excluded_pool, double penalty_factor, std::size_t max_excluded) {
            const int starter_size = static_cast<int>(P.size());

            while (static_cast<int>(P.size()) < 2 * starter_size) {
                P.push_back(mate_and_mutate_step(P, inst, rng, mutation_rate));
            }

            while (static_cast<int>(P.size()) > starter_size) {
                P.push_back(mate_and_mutate_step(P, inst, rng, mutation_rate));
                const int new_size = static_cast<int>(P.size())
                    - std::max(static_cast<int>(std::ceil(P.size() * decrease_rate)), 2);
                P = select_and_capture(P, new_size, excluded_pool, penalty_factor, max_excluded);
            }

            return P;
        }

    } // namespace

    Solution solve(const Instance& inst, std::mt19937_64& rng,
        int population_size, int generations, double mutation_rate,
        double decrease_rate, int growth_period, int max_m, int max_k,
        int stop_after_stagnation, int threshold_for_worse,
        std::size_t max_excluded, double time_limit_seconds,
        std::vector<Solution>* top_solutions_out, std::size_t top_solutions_count) {

        const double penalty_factor = 1e6;   // matches calculate_penalty()'s own default

        const auto t0 = std::chrono::steady_clock::now();
        auto elapsed_seconds = [&]() {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            };

        // Initial population: population_size random + population_size
        // semi-greedy, size 2*population_size -- deliberately NOT trimmed
        // down to population_size here, mirroring ga.cpp's gaMRGAP()
        // (whose own equivalent `P = select(P, n);` right after
        // construction is left commented out). The first
        // mate_and_mutate_cycle() call below treats whatever size it's
        // handed as its own "starter size" to grow from and shrink back
        // to, so this is a real behavioral choice, not an oversight.
        std::vector<Solution> P = construct_population(inst, rng, population_size);

        // Local pool of decent-but-cut solutions, fed by every trim below
        // (select_and_capture / mate_and_mutate_cycle) and consulted only
        // once the search has gone stagnant for a while -- see the
        // anonymous-namespace comment above for why this is per-call
        // rather than ga.cpp's global excludedSolutions.
        std::vector<Solution> excluded_pool;

        double best_ever = std::min_element(P.begin(), P.end(),
            [](const Solution& a, const Solution& b) { return a.cost < b.cost; })->cost;
        int no_improvement_streak = 0;

        // Sticky, one-way switch, exactly mirroring ga.cpp's own
        // `if (k > 1) decreaseRate = 0.01;` (which reassigns the OUTER
        // decreaseRate variable, not just this generation's local copy) --
        // once k first exceeds 1, every later generation's convergent
        // phase shrinks by this smaller step for the rest of the run.
        double effective_decrease_rate = decrease_rate;

        for (int outer_gen = 0; outer_gen < generations; ++outer_gen) {
            if (time_limit_seconds > 0.0 && elapsed_seconds() >= time_limit_seconds) {
                break;
            }

            // m and k both start at 1 and grow with time (capped),
            // exactly mirroring gaMRGAP()'s own "sourdough starter"
            // schedule: bigger, less frequent feedings as the run
            // matures.
            int m = 1 + outer_gen / growth_period;
            int k = 1 + outer_gen / growth_period;
            if (k > 1) {
                effective_decrease_rate = std::min(effective_decrease_rate, 0.01);
            }
            m = std::min(m, max_m);
            k = std::min(k, max_k);

            // Inner refinement loop: work the current population m times.
            for (int i = 0; i < m; ++i) {
                P = mate_and_mutate_cycle(P, inst, rng, mutation_rate, effective_decrease_rate,
                    excluded_pool, penalty_factor, max_excluded);

                // Re-cap the excluded pool itself to (k+1)*population_size,
                // mirroring gaMRGAP()'s own
                // `excludedSolutions = select(excludedSolutions, (k + 1) * n);`
                // (simplified here to a plain sort+resize, since capturing
                // overflow from the pool back into itself -- as ga.cpp's
                // self-referential call technically does -- could only
                // ever rediscover solutions already in it).
                std::sort(excluded_pool.begin(), excluded_pool.end(),
                    [](const Solution& a, const Solution& b) { return a.cost < b.cost; });
                const std::size_t cap = static_cast<std::size_t>((k + 1) * population_size);
                if (excluded_pool.size() > cap) {
                    excluded_pool.resize(cap);
                }
            }

            // Feed: bring in k*population_size brand-new candidates --
            // reintroducing previously-excluded solutions instead of pure
            // random ones once stagnation has dragged on, exactly like
            // gaMRGAP()'s own noImprovementStreak >= THRESHOLD_FOR_WORSE
            // branch.
            std::vector<Solution> Q = (no_improvement_streak >= threshold_for_worse && !excluded_pool.empty())
                ? construct_population_excluded(inst, rng, k * population_size, excluded_pool)
                : construct_population(inst, rng, k * population_size);

            P = select_and_capture(P, population_size, excluded_pool, penalty_factor, max_excluded);
            P.insert(P.end(), Q.begin(), Q.end());

            const double best_now = std::min_element(P.begin(), P.end(),
                [](const Solution& a, const Solution& b) { return a.cost < b.cost; })->cost;

            if (best_now < best_ever - 1e-9) {
                best_ever = best_now;
                no_improvement_streak = 0;
            }
            else {
                ++no_improvement_streak;
            }

            if (no_improvement_streak >= stop_after_stagnation) {
                break;
            }
        }

        // --- Optional: report up to `top_solutions_count` distinct (by
        // assignment) solutions from the SAME final population P used to
        // pick the single best below, ascending by cost -- so
        // (*top_solutions_out)[0] always equals the returned Solution
        // when top_solutions_count >= 1. This is what lets a caller
        // (RecourseEstimator's node-level candidate pool -- see
        // ga_heuristic.h) fall back to a genuinely different alternative
        // without paying for another full GA run. Left untouched when
        // top_solutions_out is nullptr (the default) -- this call is
        // then byte-for-byte identical to before this parameter existed.
        if (top_solutions_out) {
            std::vector<Solution> unique_sorted;
            unique_sorted.reserve(P.size());
            for (const Solution& s : P) {
                auto it = std::find_if(unique_sorted.begin(), unique_sorted.end(),
                    [&](const Solution& u) { return is_same_solution(u, s); });
                if (it == unique_sorted.end()) {
                    unique_sorted.push_back(s);
                }
                else if (s.cost < it->cost) {
                    *it = s;
                }
            }
            std::sort(unique_sorted.begin(), unique_sorted.end(),
                [](const Solution& a, const Solution& b) { return a.cost < b.cost; });
            if (unique_sorted.size() > top_solutions_count) {
                unique_sorted.resize(top_solutions_count);
            }
            *top_solutions_out = std::move(unique_sorted);
        }

        return *std::min_element(P.begin(), P.end(),
            [](const Solution& a, const Solution& b) { return a.cost < b.cost; });
    }

    // ------------------------------------------------------------------
    // RecourseEstimator: forward-only, node-by-node sweep, with
    // node-level solution memory / bounded backtracking -- see
    // ga_heuristic.h's file header for the full design.
    // ------------------------------------------------------------------

    namespace {
        // Standard splitmix64 mixer, used to derive an independent,
        // reproducible rng seed per (node, backtrack count).
        std::uint64_t splitmix64(std::uint64_t x) {
            x += 0x9e3779b97f4a7c15ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        }
        std::uint64_t node_seed(std::uint64_t base, int node_index, int backtracks) {
            return splitmix64(base ^ splitmix64(static_cast<std::uint64_t>(node_index) + 1)
                ^ splitmix64(static_cast<std::uint64_t>(backtracks) + 0x1234567ULL));
        }

        // Finds the local slot whose usage exceeds its own capacity in `sol`,
        // given `gi`'s own cap/use tables, and returns the REAL agent id it
        // corresponds to (gi.agent_id[slot]) -- or -1 if every slot is within
        // capacity (shouldn't happen when is_feasible(gi, sol) is false, but
        // checked defensively). Used when a node's own GA run returns its
        // best candidate still infeasible, to identify which real agent to
        // blame via find_culprit() -- mirrors build_node_instance()'s own
        // first_infeasible_agent for the structural case.
        int find_overloaded_real_agent(const ga_recourse::Instance& gi, const ga_recourse::Solution& sol) {
            std::vector<std::vector<double>> used(gi.m, std::vector<double>(gi.k, 0.0));
            for (int j = 0; j < gi.n; ++j) {
                const int a = sol.assign[j];
                if (a < 0 || a >= gi.m) continue;
                for (int h = 0; h < gi.k; ++h) used[a][h] += gi.use[a][j][h];
            }
            for (int a = 0; a < gi.m; ++a) {
                for (int h = 0; h < gi.k; ++h) {
                    if (used[a][h] > gi.cap[a][h] + EPS) {
                        return (a < static_cast<int>(gi.agent_id.size())) ? gi.agent_id[a] : -1;
                    }
                }
            }
            return -1;
        }
    }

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

    RecourseEstimator::NodeBuild RecourseEstimator::build_node_instance(
        int node_index, const InboundMap& inbound) const {

        const ScenarioNode& node = tree_.nodes()[node_index];
        const LevelInfo& lvl = tree_.levels()[node.level_index];

        NodeBuild result;

        if (lvl.agents.empty()) {
            result.kind = NodeKind::Trivial;
            return result;
        }

        const int nH = instance_.nH;
        const std::vector<int>& current_agents = lvl.agents;   // may now hold more than one

        // Later agents: EVERY agent at EVERY strictly later level -- not just the first agent
        // of each later level, which was the same bug subproblem.cpp fixed for its own targets.
        std::vector<int> later_agents;
        for (std::size_t li = static_cast<std::size_t>(node.level_index) + 1; li < tree_.levels().size(); ++li) {
            for (int a : tree_.levels()[li].agents) later_agents.push_back(a);
        }

        // Materialized jobs across every current-level agent, each tagged with its real owner.
        std::vector<int> materialized_jobs;
        std::vector<int> materialized_owner;
        for (std::size_t kk = 0; kk < lvl.jobs.size(); ++kk) {
            if (node.gamma[kk] == 1) {
                materialized_jobs.push_back(lvl.jobs[kk]);
                materialized_owner.push_back(lvl.job_owner[kk]);
            }
        }

        // Per current agent: exogenous inbound usage (from a STRICTLY EARLIER node on this
        // path -- a same-period peer's inbound is endogenous, decided by THIS node's own GA,
        // never folded in here), and whether the agent's own realized demand plus that
        // exogenous inbound alone already exceeds capacity.
        std::unordered_map<int, std::vector<double>> inbound_usage_by_agent;
        bool any_over_capacity = false;
        int first_infeasible_agent = -1;   // over capacity AND no own job left to shed

        for (int i : current_agents) {
            const std::vector<double>& xi_i = node.xi.at(i);
            std::vector<double> inbound_usage(nH, 0.0);
            auto it = inbound.find(i);
            if (it != inbound.end()) {
                for (int r : it->second)
                    for (int h = 0; h < nH; ++h)
                        inbound_usage[h] += instance_.q[i][h][r];
            }
            inbound_usage_by_agent[i] = inbound_usage;

            bool over = false;
            for (int h = 0; h < nH; ++h) {
                if (xi_i[h] + inbound_usage[h] > instance_.Q[i][h] + EPS) { over = true; break; }
            }
            if (over) {
                any_over_capacity = true;
                const bool has_own_job = std::find(materialized_owner.begin(), materialized_owner.end(), i)
                    != materialized_owner.end();
                if (!has_own_job && first_infeasible_agent == -1) {
                    first_infeasible_agent = i;
                }
            }
        }

        if (first_infeasible_agent != -1) {
            // Over capacity from its own realized demand + exogenous inbound ALONE, with
            // nothing of its own left to shed -- no local policy (peer trading included) can
            // fix this; only an ancestor picking a different reassignment can.
            result.kind = NodeKind::Infeasible;
            result.infeasible_agent = first_infeasible_agent;
            return result;
        }

        if (!any_over_capacity) {
            result.kind = NodeKind::Trivial;
            return result;
        }

        // Some current-level agent is over capacity and has jobs to shed -- is there anywhere
        // to push one at all? A same-period peer (current_agents.size() > 1) or a later agent.
        const bool has_peers = current_agents.size() > 1;
        if (!has_peers && later_agents.empty()) {
            result.kind = NodeKind::Infeasible;
            result.infeasible_agent = current_agents[0];   // the only agent, so necessarily the one over capacity
            return result;
        }

        // --- Build the local multi-owner reallocation instance ---------------------------
        Instance& gi = result.instance;
        result.kind = NodeKind::NeedsGA;

        const int num_peer_slots = static_cast<int>(current_agents.size());
        const int num_later_slots = static_cast<int>(later_agents.size());

        gi.m = num_peer_slots + num_later_slots;
        gi.n = static_cast<int>(materialized_jobs.size());
        gi.k = nH;

        gi.agent_id.resize(gi.m);
        for (int a = 0; a < num_peer_slots; ++a) gi.agent_id[a] = current_agents[a];
        for (int a = 0; a < num_later_slots; ++a) gi.agent_id[num_peer_slots + a] = later_agents[a];

        gi.job_id = materialized_jobs;
        gi.job_owner = materialized_owner;

        gi.cap.assign(gi.m, std::vector<double>(nH, 0.0));
        for (int a = 0; a < num_peer_slots; ++a) {
            const int i = current_agents[a];
            const std::vector<double>& inbound_usage = inbound_usage_by_agent.at(i);
            for (int h = 0; h < nH; ++h) gi.cap[a][h] = instance_.Q[i][h] - inbound_usage[h];
        }
        for (int a = 0; a < num_later_slots; ++a) {
            gi.cap[num_peer_slots + a].assign(nH, std::numeric_limits<double>::infinity());
        }

        gi.use.assign(gi.m, std::vector<std::vector<double>>(gi.n, std::vector<double>(nH, 0.0)));
        gi.cost.assign(gi.m, std::vector<double>(gi.n, 0.0));

        for (int j = 0; j < gi.n; ++j) {
            const int r = materialized_jobs[j];
            const int owner = materialized_owner[j];

            // Peer slots: real, present-tense capacity -- "staying" is just the slot where
            // target == owner (cost 0); every other peer slot costs c[owner][peer][r] and
            // consumes that peer's own real remaining capacity right now.
            for (int a = 0; a < num_peer_slots; ++a) {
                const int target = current_agents[a];
                for (int h = 0; h < nH; ++h) gi.use[a][j][h] = instance_.q[target][h][r];
                gi.cost[a][j] = (target == owner) ? 0.0 : instance_.c[owner][target][r];
            }
            // Later slots: cost only -- use stays 0 (deferred to the target's own future node).
            for (int a = 0; a < num_later_slots; ++a) {
                const int target = later_agents[a];
                gi.cost[num_peer_slots + a][j] = instance_.c[owner][target][r];
            }
        }

        return result;
    }

    // --- NODE-LEVEL SOLUTION MEMORY helpers ---------------------------------

    void RecourseEstimator::apply_penalties_and_sort(int node_index, std::vector<Solution>& candidates) const {
        auto pen_it = penalties_.find(node_index);
        if (pen_it != penalties_.end()) {
            for (Solution& s : candidates) {
                auto it = pen_it->second.find(s.assign);
                if (it != pen_it->second.end()) {
                    s.cost += it->second;
                }
            }
        }
        std::sort(candidates.begin(), candidates.end(),
            [](const Solution& a, const Solution& b) { return a.cost < b.cost; });
    }

    void RecourseEstimator::build_pool(int node_index, const Instance& gi, std::mt19937_64& rng,
        int top_k, CandidatePool& pool) const {

        pool.gi = gi;

        std::vector<Solution> top;
        ga_recourse::solve(gi, rng, params_.ga_population_size, params_.ga_generations,
            params_.ga_mutation_rate, params_.ga_decrease_rate, params_.ga_growth_period,
            params_.ga_max_m, params_.ga_max_k, params_.ga_stop_after_stagnation,
            params_.ga_threshold_for_worse, params_.ga_max_excluded, remaining_seconds(),
            &top, static_cast<std::size_t>(std::max(1, top_k)));

        apply_penalties_and_sort(node_index, top);
        pool.candidates = std::move(top);
        pool.active_index = 0;
        pool.attempts = 1;
    }

    void RecourseEstimator::regenerate_pool(int node_index, const Instance& gi, std::mt19937_64& rng,
        int top_k, CandidatePool& pool) {
        build_pool(node_index, gi, rng, top_k, pool);
        ++num_ga_solves_;
    }

    bool RecourseEstimator::is_descendant_of(int node_index, int ancestor) const {
        int current = tree_.nodes()[node_index].parent;
        while (current != -1) {
            if (current == ancestor) return true;
            current = tree_.nodes()[current].parent;
        }
        return false;
    }

    int RecourseEstimator::find_culprit(int infeasible_node, int infeasible_agent,
        const std::unordered_map<int, InboundMap>& outbound_by_node) const {

        if (infeasible_agent == -1) {
            return -1;
        }

        const ScenarioNode& node = tree_.nodes()[infeasible_node];
        int current = node.parent;
        while (current != -1) {
            auto it = outbound_by_node.find(current);
            if (it != outbound_by_node.end()) {
                auto tgt_it = it->second.find(infeasible_agent);
                if (tgt_it != it->second.end() && !tgt_it->second.empty()) {
                    return current;
                }
            }
            current = tree_.nodes()[current].parent;
        }
        return -1;
    }

    int RecourseEstimator::num_penalized_solutions() const {
        int count = 0;
        for (const auto& [node_index, per_node] : penalties_) {
            count += static_cast<int>(per_node.size());
        }
        return count;
    }

    double RecourseEstimator::solve(std::mt19937_64& rng, const GAHeuristicParams& params, bool verbose) {
        params_ = params;
        aggregate_trivial_paths_ = params.ga_aggregate_trivial_paths;

        tree_.build_levels();
        num_ga_solves_ = 0;
        num_backtracks_ = 0;
        accrued_penalty_ = 0.0;
        candidate_pools_.clear();
        current_choice_.clear();
        penalties_.clear();
        timed_out_ = false;
        node_moves_.clear();
        final_leaves_.clear();
        have_solution_ = false;

        const std::vector<std::vector<int>> level_nodes = build_tree();
        const int num_levels = static_cast<int>(level_nodes.size());
        final_leaves_ = level_nodes.empty() ? std::vector<int>{} : level_nodes.back();
        const int top_k = std::max(1, params_.ga_max_backtrack_attempts_per_node);

        // One draw from the caller's rng; every parallel per-node GA below
        // derives its own seed from this (see node_seed()), so results do
        // not depend on the number of worker threads.
        const std::uint64_t base_seed = rng();

        if (verbose && aggregate_trivial_paths_ && !aggregated_leaves_.empty()) {
            double merged_probability = 0.0;
            for (const auto& [node_index, prob] : aggregated_leaves_) merged_probability += prob;
            std::cout << "  [ga_recourse] collapsed " << aggregated_leaves_.size()
                << " fully-trivial subtree(s), covering " << merged_probability
                << " probability mass -- no GA needed there.\n";
        }

        // --- Attempt loop: each iteration is one full forward sweep of
        // the tree. It succeeds (returns) the moment no node is found
        // infeasible; otherwise it backtracks to the nearest ancestor
        // responsible (see find_culprit()), penalizes that ancestor's
        // current choice, and retries -- see ga_heuristic.h's file
        // header for the full "NODE-LEVEL SOLUTION MEMORY / BOUNDED
        // BACKTRACKING" design. Every node whose pool is still valid
        // from a prior attempt is re-selected for free (no new GA call)
        // -- only a node visited for the first time, or a proper
        // descendant of the most recently backtracked-to culprit, pays
        // for one.
        while (true) {
            if (deadline_passed()) {
                timed_out_ = true;
                return -std::numeric_limits<double>::infinity();
            }
            std::unordered_map<int, InboundMap> outbound_by_node;
            std::unordered_map<int, std::vector<NodeMove>> moves_by_node;   // same info, keyed by real owner (for the export)
            double total = 0.0;
            int infeasible_node = -1;
            int infeasible_agent_for_node = -1;
            bool ga_failed_at_node = false;   // true iff infeasible_node's own GA candidate
            // was capacity-infeasible (not the structural
            // "nothing to shed" case) -- see find_culprit()
            // fallback below

            for (int level_index = 0; level_index < num_levels && infeasible_node == -1; ++level_index) {
                const std::vector<int>& nodes = level_nodes[level_index];
                const int n = static_cast<int>(nodes.size());
                if (n == 0) {
                    continue;
                }

                // --- Phase A (serial): inbound + local instance per node. Inbound
                // depends only on STRICTLY EARLIER levels, all already in
                // outbound_by_node, so the whole level can be prepared up front.
                // Stop at the first structurally infeasible node: nothing after
                // it in this level would be processed by the sequential sweep
                // either, so no GA work is spent on those.
                std::vector<NodeBuild> builds(n);
                int last_pos = n - 1;   // last position that gets processed in phase C
                for (int p = 0; p < n; ++p) {
                    if (deadline_passed()) {
                        timed_out_ = true;
                        return -std::numeric_limits<double>::infinity();
                    }
                    const InboundMap inbound = compute_inbound(nodes[p], outbound_by_node);
                    builds[p] = build_node_instance(nodes[p], inbound);
                    if (builds[p].kind == NodeKind::Infeasible) {
                        last_pos = p;
                        break;
                    }
                }

                // --- Phase B (parallel): fresh GA pools for nodes that need one.
                std::vector<int> need;   // positions in `nodes`
                for (int p = 0; p <= last_pos; ++p) {
                    if (builds[p].kind == NodeKind::NeedsGA &&
                        candidate_pools_.find(nodes[p]) == candidate_pools_.end()) {
                        need.push_back(p);
                    }
                }
                if (!need.empty()) {
                    std::vector<CandidatePool> new_pools(need.size());
                    parallel_for(static_cast<int>(need.size()), [&](int k) {
                        const int p = need[k];
                        std::mt19937_64 node_rng(node_seed(base_seed, nodes[p], num_backtracks_));
                        build_pool(nodes[p], builds[p].instance, node_rng, top_k, new_pools[k]);
                        });
                    if (deadline_passed()) {
                        timed_out_ = true;
                        return -std::numeric_limits<double>::infinity();
                    }
                    for (std::size_t k = 0; k < need.size(); ++k) {
                        candidate_pools_.emplace(nodes[need[k]], std::move(new_pools[k]));
                    }
                    num_ga_solves_ += static_cast<int>(need.size());
                }

                // --- Phase C (serial, node order): identical bookkeeping to the
                // sequential sweep.
                for (int p = 0; p <= last_pos; ++p) {
                    const int node_index = nodes[p];
                    NodeBuild& build = builds[p];
                    double local_cost = 0.0;

                    if (build.kind == NodeKind::Infeasible) {
                        infeasible_node = node_index;
                        infeasible_agent_for_node = build.infeasible_agent;
                        ga_failed_at_node = false;
                        if (verbose) {
                            std::cout << "  [ga_recourse] node " << node_index
                                << " structurally infeasible given current inbound -- backtracking.\n";
                        }
                        break;
                    }
                    else if (build.kind == NodeKind::NeedsGA) {
                        CandidatePool& pool = candidate_pools_.at(node_index);
                        const Solution& chosen = pool.candidates[pool.active_index];

                        if (!ga_recourse::is_feasible(build.instance, chosen)) {
                            // NeedsGA already guarantees a real reallocation
                            // TARGET exists (a same-period peer or a later
                            // agent) -- unlike NodeKind::Infeasible, feasibility
                            // isn't ruled out here, the GA simply failed to find
                            // it. Route through the SAME bounded-backtracking
                            // mechanism instead of silently accepting a
                            // capacity-violating, merely-penalized candidate.
                            infeasible_node = node_index;
                            infeasible_agent_for_node = find_overloaded_real_agent(build.instance, chosen);
                            ga_failed_at_node = true;
                            if (verbose) {
                                std::cout << "  [ga_recourse] node " << node_index
                                    << ": GA's best candidate is still capacity-infeasible -- backtracking.\n";
                            }
                            break;
                        }

                        current_choice_[node_index] = chosen;
                        local_cost = chosen.cost;

                        InboundMap out;
                        std::vector<NodeMove> moves;
                        for (int j = 0; j < build.instance.n; ++j) {
                            const int a = chosen.assign[j];
                            const int target = build.instance.agent_id[a];
                            const int owner = build.instance.job_owner[j];
                            if (target != owner) {
                                out[target].push_back(build.instance.job_id[j]);
                                moves.push_back({ owner, target, build.instance.job_id[j] });
                            }
                        }
                        outbound_by_node[node_index] = std::move(out);
                        if (!moves.empty()) {
                            moves_by_node[node_index] = std::move(moves);
                        }

                        if (verbose) {
                            std::cout << "  [ga_recourse] node " << node_index << ": local cost = " << local_cost
                                << " (candidate rank " << pool.active_index << " of " << pool.candidates.size() << ")\n";
                        }
                    }
                    // NodeKind::Trivial: local_cost stays 0, nothing pushed.

                    total += tree_.path_probability(node_index) * local_cost;
                }
            }

            if (infeasible_node == -1) {
                node_moves_ = std::move(moves_by_node);   // keep the decisions of this (final) sweep
                have_solution_ = true;
                return total;   // this attempt's sweep is fully feasible -- done
            }

            // --- Backtrack ---------------------------------------------
            int culprit = find_culprit(infeasible_node, infeasible_agent_for_node, outbound_by_node);
            if (culprit == -1) {
                if (ga_failed_at_node && infeasible_agent_for_node != -1) {
                    // No ancestor's inbound is responsible for the overload --
                    // the infeasibility is intrinsic to this node's own GA run,
                    // and a feasible reallocation is known to exist (NeedsGA
                    // guarantees a real target). Blame the node's OWN pool:
                    // penalize its current candidate and retry, exactly like a
                    // normal culprit -- after ga_max_backtrack_attempts_per_node
                    // tries this triggers a full fresh GA resolve for it (see
                    // below), which is the actual fix for "the GA just didn't
                    // find it yet".
                    culprit = infeasible_node;
                }
                else {
                    if (verbose) {
                        std::cout << "  [ga_recourse] node " << infeasible_node
                            << " has no ancestor to blame (level 0, or its own realized demand alone "
                            "is already over capacity) -- x is structurally infeasible.\n";
                    }
                    return -std::numeric_limits<double>::infinity();
                }
            }

            ++num_backtracks_;
            if (num_backtracks_ > params_.ga_max_total_backtracks) {
                if (verbose) {
                    std::cout << "  [ga_recourse] backtrack budget (" << params_.ga_max_total_backtracks
                        << ") exhausted -- giving up on this x.\n";
                }
                return -std::numeric_limits<double>::infinity();
            }

            CandidatePool& culprit_pool = candidate_pools_.at(culprit);
            const Solution bad_solution = culprit_pool.candidates[culprit_pool.active_index];   // copy: pool may be replaced below

            // Mark this exact (node, assignment) pair bad, permanently,
            // for the rest of this solve() call -- idempotent: a repeat
            // offender (the same candidate blamed again later, e.g.
            // after reappearing in a regenerated pool) is not
            // re-penalized a second time.
            double& penalty = penalties_[culprit][bad_solution.assign];
            if (penalty == 0.0) {
                penalty = kNodePenaltyFactor;
                accrued_penalty_ += kNodePenaltyFactor;
                culprit_pool.candidates[culprit_pool.active_index].cost += kNodePenaltyFactor;
            }

            // Re-rank: the penalized entry sinks toward the bottom, and
            // whatever is now cheapest (rank 0) becomes the culprit's
            // new active choice -- this IS "the next best DIFFERENT
            // solution" the caller asked for, with no extra GA call.
            std::sort(culprit_pool.candidates.begin(), culprit_pool.candidates.end(),
                [](const Solution& a, const Solution& b) { return a.cost < b.cost; });
            culprit_pool.active_index = 0;
            ++culprit_pool.attempts;

            if (verbose) {
                std::cout << "  [ga_recourse] node " << culprit << ": penalized a candidate solution "
                    "(child node " << infeasible_node << " was infeasible under it); "
                    << culprit_pool.attempts << "/" << params.ga_max_backtrack_attempts_per_node
                    << " alternates tried since the last full resolve.\n";
            }

            if (culprit_pool.attempts > params.ga_max_backtrack_attempts_per_node) {
                // Top-K alternates all penalized -- resolve: throw the
                // pool away and regenerate it from scratch via a fresh
                // GA run. Existing penalties (including the one just
                // added above) are re-applied to the new pool by
                // regenerate_pool() -> apply_penalties_and_sort(), so a
                // previously-blamed assignment stays demoted even if the
                // GA rediscovers it.
                if (verbose) {
                    std::cout << "  [ga_recourse] node " << culprit << ": top "
                        << params.ga_max_backtrack_attempts_per_node << " alternates all penalized -- "
                        "resolving (fresh GA run) instead.\n";
                }
                CandidatePool fresh;
                regenerate_pool(culprit, culprit_pool.gi, rng, top_k, fresh);
                culprit_pool = std::move(fresh);
            }

            // Any already-computed pool for a proper descendant of
            // culprit was built against inbound that may no longer
            // hold (culprit's own outbound may have changed) -- discard
            // it so the next attempt recomputes it from scratch under
            // the NEW inbound. Every node NOT descended from culprit
            // (including every node visited before it this sweep) is
            // completely unaffected and gets reused for free.
            for (auto it = candidate_pools_.begin(); it != candidate_pools_.end(); ) {
                if (it->first != culprit && is_descendant_of(it->first, culprit)) {
                    current_choice_.erase(it->first);
                    it = candidate_pools_.erase(it);
                }
                else {
                    ++it;
                }
            }
        }
    }

    std::vector<ScenarioSolution> RecourseEstimator::per_scenario_solutions() const {
        std::vector<ScenarioSolution> result;
        if (!have_solution_) {
            return result;
        }

        const int nN = instance_.nN;
        const int nR = instance_.nR;

        // Effective leaves: last-level kept nodes + every collapsed (aggregated) node.
        std::vector<int> leaves = final_leaves_;
        for (const auto& [node_index, prob] : aggregated_leaves_) {
            (void)prob;
            leaves.push_back(node_index);
        }

        result.reserve(leaves.size());
        for (int leaf : leaves) {
            ScenarioSolution scen;
            scen.w.assign(nN, std::vector<std::vector<double>>(nN, std::vector<double>(nR, 0.0)));

            // Each agent is active at exactly one level of a path, so merging the moves of
            // every node on the leaf -> root walk never overwrites an entry.
            for (int current = leaf; current != -1; current = tree_.nodes()[current].parent) {
                auto it = node_moves_.find(current);
                if (it == node_moves_.end()) continue;
                for (const NodeMove& mv : it->second) {
                    scen.w[mv.owner][mv.target][mv.job] = 1.0;
                }
            }

            scen.probability = tree_.path_probability(leaf);
            scen.gamma.assign(nR, 0);
            for (const auto& [job, value] : tree_.cumulative_gamma(leaf)) {
                scen.gamma[job] = value;
            }
            result.push_back(std::move(scen));
        }
        return result;
    }

    double RecourseEstimator::remaining_seconds() const {
        if (!deadline_.has_value()) {
            return 0.0;   // no deadline set -- 0.0 == "unlimited" per ga_recourse::solve()'s convention
        }
        const double secs = std::chrono::duration<double>(*deadline_ - std::chrono::steady_clock::now()).count();
        // Deadline already passed: return a tiny POSITIVE value, not 0.0 --
        // ga_recourse::solve() reads 0.0 as "unlimited", which would turn an
        // expired deadline into no limit at all.
        return secs > 0.0 ? secs : 1e-3;
    }

} // namespace ga_recourse
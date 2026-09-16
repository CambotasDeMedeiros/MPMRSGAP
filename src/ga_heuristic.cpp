// ga_recourse.cpp
// -----------------------------------------------------------------------
// See ga_recourse.h for the design rationale (non-anticipativity via
// per-node solving, "infinite" target capacity, trivial-node skipping,
// the rho-weighted total-cost identity).
// -----------------------------------------------------------------------
#include "../include/ga_heuristic.h"
#include "../include/constants.h"

#include <algorithm>
#include <chrono>
#include <cmath>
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
        std::size_t max_excluded, double time_limit_seconds) {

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

        return *std::min_element(P.begin(), P.end(),
            [](const Solution& a, const Solution& b) { return a.cost < b.cost; });
    }

    // ------------------------------------------------------------------
    // RecourseEstimator: forward-only, node-by-node sweep.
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

    RecourseEstimator::NodeBuild RecourseEstimator::build_node_instance(
        int node_index, const InboundMap& inbound) const {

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
            // No policy can fix this.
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
                // use[a][j] stays 0: target capacity is checked later,
                // at the target's OWN node -- never here (see file header).
            }
        }

        return result;
    }

    double RecourseEstimator::solve(int ga_population_size, int ga_generations,
        std::uint64_t random_seed, bool verbose) {

        tree_.build_levels();
        std::mt19937_64 rng(random_seed);
        num_ga_solves_ = 0;

        // Aggregated leaves contribute exactly 0 cost by construction
        // (see file header) -- their probability mass still counts
        // towards the total probability accounted for, but never
        // touches a GA. build_tree() already excludes them from the
        // per-level node lists returned below, so nothing further is
        // needed here for them besides (optionally) reporting.
        const std::vector<std::vector<int>> level_nodes = build_tree();
        const int num_levels = static_cast<int>(level_nodes.size());

        std::unordered_map<int, InboundMap> outbound_by_node;   // node -> {target agent -> jobs it pushed there}

        double total = 0.0;
        bool infeasible = false;

        if (verbose && aggregate_trivial_paths_ && !aggregated_leaves_.empty()) {
            double merged_probability = 0.0;
            for (const auto& [node_index, prob] : aggregated_leaves_) merged_probability += prob;
            std::cout << "  [ga_recourse] collapsed " << aggregated_leaves_.size()
                << " fully-trivial subtree(s), covering " << merged_probability
                << " probability mass -- no GA needed there.\n";
        }

        for (int level_index = 0; level_index < num_levels && !infeasible; ++level_index) {
            for (int node_index : level_nodes[level_index]) {
                const InboundMap inbound = compute_inbound(node_index, outbound_by_node);
                NodeBuild build = build_node_instance(node_index, inbound);

                double local_cost = 0.0;

                if (build.kind == NodeKind::Infeasible) {
                    infeasible = true;
                    if (verbose) {
                        std::cout << "  [ga_recourse] node " << node_index << " structurally infeasible.\n";
                    }
                    break;
                }
                else if (build.kind == NodeKind::NeedsGA) {
                    const Solution sol = ga_recourse::solve(build.instance, rng, ga_population_size);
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

        if (infeasible) {
            return -std::numeric_limits<double>::infinity();
        }
        return total;
    }

} // namespace ga_recourse
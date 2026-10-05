#pragma once
#include "../include/ga_scenario.h"
#include "../include/sa_heuristic.h"   // OwnerOfHash, dense_x_from_owner
#include "../include/parallel_for.h"

#include <cmath>
#include <limits>
#include <random>
#include <unordered_map>
#include <vector>

// Cached, GA-based sample-average estimate of Q(x) for use inside SA.
// One fixed sample for the whole run (common random numbers). Each distinct
// scenario is solved INDEPENDENTLY by ga_scenario::solve_scenario (no
// non-anticipativity), in parallel across scenarios.
// Returns: Q estimate; -inf if some sampled scenario found no feasible reallocation.
class SAAProxy {
public:
    SAAProxy(const Instance& inst, int K, std::mt19937_64& rng,
        const ga_scenario::Params& params = ga_scenario::Params())
        : inst_(inst), params_(params), sample_(ga_scenario::draw_sample(inst, K, rng)), base_seed_(rng()) {}

    double operator()(const std::vector<int>& owner) {
        auto it = cache_.find(owner);
        if (it != cache_.end()) return it->second;

        const int S = static_cast<int>(sample_.gamma.size());
        const std::uint64_t owner_seed = ga_scenario::mix_seed(base_seed_, OwnerOfHash{}(owner));
        std::vector<double> costs(S, 0.0);
        parallel_for(S, [&](int k) {
            costs[k] = ga_scenario::solve_scenario(inst_, owner, sample_.gamma[k],
                ga_scenario::mix_seed(owner_seed, static_cast<std::uint64_t>(k)), params_);
            });

        double q = 0.0;
        for (int k = 0; k < S; ++k) {
            if (costs[k] == -std::numeric_limits<double>::infinity()) {
                q = -std::numeric_limits<double>::infinity();
                break;
            }
            q += sample_.weight[k] * costs[k];
        }
        cache_.emplace(owner, q);
        return q;
    }

    int distinct_scenarios() const { return static_cast<int>(sample_.gamma.size()); }

private:
    const Instance& inst_;
    ga_scenario::Params params_;
    ga_scenario::Sample sample_;
    std::uint64_t base_seed_;
    std::unordered_map<std::vector<int>, double, OwnerOfHash> cache_;
};
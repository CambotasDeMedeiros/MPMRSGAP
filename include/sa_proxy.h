#pragma once
#include "../include/saa_recourse.h"
#include "../include/sa_heuristic.h"   // OwnerOfHash, dense_x_from_owner

#include <cmath>
#include <limits>
#include <random>
#include <unordered_map>
#include <vector>

// Cached, loosely-solved SAA estimate of Q(x) for use inside SA.
// One fixed sample for the whole run (common random numbers).
// Returns: Q estimate; -inf if the SAMPLE problem is infeasible (proves x infeasible);
//          NaN if the MIP timed out with no incumbent (caller falls back; not cached).
class SAAProxy {
public:
    SAAProxy(const Instance& inst, int K, std::mt19937_64& rng,
        double mip_gap = 1e-2, double per_call_seconds = 2.0)
        : inst_(inst), sample_(draw_saa_sample(inst, K, rng)),
        mip_gap_(mip_gap), limit_(per_call_seconds) {}

    double operator()(const std::vector<int>& owner) {
        auto it = cache_.find(owner);
        if (it != cache_.end()) return it->second;

        const auto x = dense_x_from_owner(inst_, owner);
        SAARecourse saa(inst_, x, sample_);
        saa.set_mip_gap(mip_gap_);
        saa.set_threads(1);
        saa.build();
        saa.set_time_limit(limit_);
        const bool ok = saa.solve();
        const SAARecourseSolution& s = saa.get_solution();

        double q;
        if (ok) q = s.recourse_cost;
        else if (s.time_limit_reached) return std::numeric_limits<double>::quiet_NaN();
        else q = -std::numeric_limits<double>::infinity();

        cache_.emplace(owner, q);
        return q;
    }

    int distinct_scenarios() const { return static_cast<int>(sample_.gamma.size()); }

private:
    const Instance& inst_;
    SAASample sample_;
    double mip_gap_, limit_;
    std::unordered_map<std::vector<int>, double, OwnerOfHash> cache_;
};
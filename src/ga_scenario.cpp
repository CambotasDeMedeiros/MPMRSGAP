// ga_scenario.cpp -- see ga_scenario.h
#include "../include/ga_scenario.h"
#include "../include/ga_heuristic.h"
#include "../include/constants.h"

#include <limits>
#include <map>
#include <stdexcept>

namespace ga_scenario {

    Sample draw_sample(const Instance& inst, int K, std::mt19937_64& rng) {
        if (K <= 0) throw std::invalid_argument("ga_scenario::draw_sample: K must be positive.");
        std::map<std::vector<int>, int> counts;
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        for (int k = 0; k < K; ++k) {
            std::vector<int> g(inst.nR);
            for (int r = 0; r < inst.nR; ++r) g[r] = (unit(rng) < inst.p[r]) ? 1 : 0;
            ++counts[g];
        }
        Sample s;
        for (const auto& [g, c] : counts) {
            s.gamma.push_back(g);
            s.weight.push_back(static_cast<double>(c) / K);
        }
        return s;
    }

    double solve_scenario(const Instance& inst, const std::vector<int>& owner_of,
        const std::vector<int>& gamma, std::uint64_t seed, const Params& p) {

        const double inf = std::numeric_limits<double>::infinity();
        const int nN = inst.nN;
        const int nH = inst.nH;

        std::vector<int> jobs;
        for (int r = 0; r < inst.nR; ++r) if (gamma[r] == 1) jobs.push_back(r);

        // Shortcut: if everybody can keep its own materialized jobs, cost is 0.
        {
            std::vector<std::vector<double>> used(nN, std::vector<double>(nH, 0.0));
            for (int r : jobs) {
                const int o = owner_of[r];
                for (int h = 0; h < nH; ++h) used[o][h] += inst.q[o][h][r];
            }
            bool fits = true;
            for (int i = 0; i < nN && fits; ++i)
                for (int h = 0; h < nH; ++h)
                    if (used[i][h] > inst.Q[i][h] + EPS) { fits = false; break; }
            if (fits) return 0.0;
        }

        // Local GA instance: one slot per real agent, one "job" per materialized job.
        constexpr double kForbiddenUse = 1e8;   // makes a non-eligible target capacity-infeasible
        ga_recourse::Instance gi;
        gi.m = nN;
        gi.n = static_cast<int>(jobs.size());
        gi.k = nH;
        gi.cap.assign(nN, std::vector<double>(nH, 0.0));
        for (int a = 0; a < nN; ++a)
            for (int h = 0; h < nH; ++h) gi.cap[a][h] = static_cast<double>(inst.Q[a][h]);
        gi.use.assign(nN, std::vector<std::vector<double>>(gi.n, std::vector<double>(nH, 0.0)));
        gi.cost.assign(nN, std::vector<double>(gi.n, 0.0));

        for (int j = 0; j < gi.n; ++j) {
            const int r = jobs[j];
            const int o = owner_of[r];
            for (int a = 0; a < nN; ++a) {
                const bool eligible = (a == o) || (inst.t[a] >= inst.t[o]);
                for (int h = 0; h < nH; ++h)
                    gi.use[a][j][h] = eligible ? static_cast<double>(inst.q[a][h][r]) : kForbiddenUse;
                gi.cost[a][j] = (a == o || !eligible) ? 0.0 : static_cast<double>(inst.c[o][a][r]);
            }
        }

        for (int attempt = 0; attempt <= p.retries; ++attempt) {
            std::mt19937_64 rng(mix_seed(seed, static_cast<std::uint64_t>(attempt)));
            const ga_recourse::Solution sol = ga_recourse::solve(gi, rng,
                p.population_size, p.generations, p.mutation_rate, p.decrease_rate,
                p.growth_period, p.max_m, p.max_k, p.stop_after_stagnation,
                p.threshold_for_worse, p.max_excluded, 0.0);

            if (ga_recourse::is_feasible(gi, sol)) {
                double cost = 0.0;
                for (int j = 0; j < gi.n; ++j) cost += gi.cost[sol.assign[j]][j];
                return cost;
            }
        }
        return -inf;
    }

} // namespace ga_scenario
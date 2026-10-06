// saa_results_export.h
// -----------------------------------------------------------------------
// Serializes a run_SAA() RunResult to <output_dir>/<instance_name>_saa.json
// (distinct from _nlbbd, _classic_lbbd, _heuristic, _deterministic_equivalent).
//
// Shape mirrors write_results_json (summary block, MRGAP block, assignment,
// per-scenario reassignments), plus SAA-specific metadata (sample size,
// distinct sampled scenarios, seed).
//
// IMPORTANT: "objective" is a SAMPLE-AVERAGE ESTIMATE f(x) - Q_SAA(x), not
// a proven bound, and "scenarios" contains only the DISTINCT SAMPLED
// scenarios (probability = frequency / K), not the full 2^nR space.
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"
#include "../include/results_export.h"   // RunResult, ScenarioSolution
#include <cstdint>
#include <string>

struct SAAResults {
    // --- status / summary ---
    bool feasible = false;               // a feasible x* was evaluated at least once
    bool time_limit_hit = false;
    double objective = 0.0;              // f(x) - Q_SAA(x): sample ESTIMATE, not a bound
    double time = 0.0;
    int iterations = 0;
    double lb = -std::numeric_limits<double>::infinity();
    double ub = std::numeric_limits<double>::infinity();
    double gap = 0.0;                    // (ub - lb) / |lb|, 0 if undefined

    // --- sample metadata ---
    int requested_scenarios = 0;         // K passed to draw_saa_sample
    int distinct_scenarios = 0;          // sample.gamma.size()
    std::uint64_t seed = 0;              // rng seed (reproducibility)

    // --- solution ---
    std::vector<std::vector<double>> x = {};
    std::vector<ScenarioSolution> scenarios;   // distinct SAMPLED scenarios of the best x
};

void write_saa_results_json(const Instance& instance, const std::string& instance_name, const SAAResults& info, const std::string& output_dir = "output");
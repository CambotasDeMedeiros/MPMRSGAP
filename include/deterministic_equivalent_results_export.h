// deterministic_equivalent_results_export.h
// -----------------------------------------------------------------------
// Serializes a run of DeterministicEquivalent (deterministic_equivalent.h)
// to <output_dir>/<instance_name>_deterministic_equivalent.json --
// deliberately a DIFFERENT filename than write_results_json's own
// <output_dir>/<instance_name>.json (results_export.h) and
// heuristic_results_export's <output_dir>/<instance_name>_heuristic.json,
// so running all three pipelines against the same instance name never
// overwrites one output with another.
//
// Reuses RunResult (results_export.h) purely as a convenient, already-
// existing bag of fields -- feasible/objective/time_sec/iterations/lb/ub/
// gap, the assignment (mpmrsgap_x), and the per-scenario w breakdown
// (scenarios) -- rather than introducing a parallel struct. UNLIKE
// write_results_json, this writer never emits an "mrgap" block: the
// deterministic equivalent has no MRGAP warm start of its own to report
// (see solver_runner.cpp's run_deterministic_equivalent for exactly which
// RunResult fields it fills in and which it deliberately leaves at their
// defaults). iterations is always 1 here (one monolithic CPLEX solve, no
// outer Benders loop), and lb == ub == objective whenever feasible (this
// is an exact solve, not a bounded one).
//
// scenarios is populated from DeterministicEquivalentSolution::scenarios
// -- one entry per FULL scenario in the enumerated {0,1}^nR sample space
// (see deterministic_equivalent.h), unlike TreeSolver's own
// per_scenario_solutions(), which can skip/aggregate trivial paths. This
// gives a line-by-line comparison against the Nested LBBD pipeline's own
// "scenarios" block on the same (small) validation instance.
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"
#include "../include/results_export.h"   // for RunResult, ScenarioSolution
#include <string>

void write_deterministic_equivalent_results_json(const Instance& instance, const std::string& instance_name,
    const RunResult& result, const std::string& output_dir = "output");

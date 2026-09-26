// solver_runner.h
// -----------------------------------------------------------------------
// Wraps the entire Nested Logic-Based Benders Decomposition pipeline
// (read instance -> MRGAP warm start -> master/relaxed-pruning/tree-solve
// loop -> final print) into a single callable entry point, so main()
// only needs to pick an instance name and a couple of run-time options.
// -----------------------------------------------------------------------
#pragma once

#include <string>
#include "../include/results_export.h"

// Runs the full Nested LBBD algorithm for the instance named
// `instance_name` (read via read_instance(), same "instances/<name>.txt"
// convention as read_instance.cpp) and prints the final solution (or a
// message that no feasible x* was ever found) to stdout.
//
// time_limit_seconds: optional wall-clock budget for the ENTIRE outer
// Nested-LBBD loop, measured from the moment the instance is read
// (so it also covers the initial MRGAP solve). <= 0.0 (the default)
// means "no limit" -- the loop runs until it converges or the master
// runs out of candidates, exactly as before.
//
// active_pruning_condition: disables the relaxed-subproblem loop.
// 
// active_warm_start: disables the MRGAP MIP start and initial LB.
// 
// // export_models: when true, dumps every master/relaxed-subproblem/
// subproblem model built during the run to the "output" directory (see
// main.cpp's original export_models flag for the exact file naming),
// for debugging/inspection. Off by default.
// 
// This is a COARSE check only: it is polled at natural loop boundaries
// (the start of each outer round, the start of each pruning iteration
// inside it, and right before each round's tree sweep) rather than
// enforced inside any single CPLEX solve() call, so an individual
// master/relaxed-subproblem/tree solve that is itself slow can still run
// past the deadline before the next check point. If a hard per-solve
// cutoff is ever needed, that has to be set on the CPLEX objects
// themselves (IloCplex::setParam(IloCplex::Param::TimeLimit, ...) inside
// MasterProblem/Subproblem/RelaxedSubproblem/TreeSolver), which this does
// not touch.
//
// When the time limit is hit, the run stops early and reports whatever
// incumbent (best_x / best_recourse_cost / best_scenarios) has been
// proven feasible so far -- the same "have_best" fallback path already
// used when the master runs out of candidates. There is no guarantee of
// optimality (or even convergence) in that case; the printed LB/UB gap
// (visible in the console log leading up to the cutoff) is the only
// indication of how close the run got.
//
// Returns 0 on a normal run (including one stopped early by the time
// limit), 1 if the instance's deterministic MRGAP warm-start problem
// itself is infeasible (in which case the real stochastic problem is
// reported infeasible too and nothing further is attempted) -- the same
// convention main() previously used as its own exit code.
//
// out_result: if non-null, filled in with the same summary data that
// gets written to output/<instance_name>.json (see results_export.h) --
// including result.nlbbd_feasible, result.nlbbd_time_sec (wall-clock time
// of the master/subproblem loop only, excluding the MRGAP solve),
// result.iterations, result.lb/ub/gap (read from the master's final
// LB/UB at the moment the loop exits, gap computed as (ub-lb)/lb with a
// 0.0 fallback when ub == 0). Optional -- most callers looping over many
// instances don't need to inspect this in C++ at all, since the JSON
// file is written unconditionally regardless.
int run_nested_lbbd(const std::string& instance_name, const double time_limit_seconds = 0.0, const bool active_pruning_condition = true, const bool active_warm_start = true, const bool export_models = false, RunResult* out_result = nullptr);

// Runs the classic (2-stage) LBBD algorithm for the instance named
// `instance_name` (read via read_instance(), same "instances/<name>.txt"
// convention as read_instance.cpp) and writes
// output/<instance_name>_classic_lbbd.json (see
// classic_lbbd_results_export.h).
//
// Structurally mirrors run_nested_lbbd(): same MRGAP warm start
// (active_warm_start), same RelaxedSubproblem pruning loop before ever
// paying for a real recourse evaluation (active_pruning_condition), same
// last-period multi-agent group pre-check, same feasibility/optimality
// cut conventions on the SAME MasterProblem class, same time-limit
// checkpoints (time_limit_seconds, <= 0.0 = unlimited). The ONLY
// algorithmic difference from run_nested_lbbd is how a surviving x*'s
// TRUE recourse cost Q(x*) is computed: TreeSolver's nested,
// level-by-level Benders sweep is replaced by ClassicLBBDSolver's
// parallel, per-level-0-branch monolithic MIP solves (see
// classic_lbbd_solver.h / classic_lbbd_subproblem.h).
//
// Returns 0 on a normal run (including one stopped early by the time
// limit), 1 if the instance's deterministic MRGAP warm-start problem
// itself is infeasible -- same convention as run_nested_lbbd.
//
// out_result: if non-null, filled in with the same summary fields
// run_nested_lbbd populates (nlbbd_feasible/nlbbd_objective/
// nlbbd_time_sec/iterations/lb/ub/gap/mrgap_*/mpmrsgap_x) -- `scenarios`
// is left empty (see classic_lbbd_results_export.h for why).
int run_classic_lbbd(const std::string& instance_name, const double time_limit_seconds,
    const bool active_pruning_condition, const bool active_warm_start,
    const bool export_models, RunResult* out_result = nullptr);

// Runs the full Deterministic Equivalent algorithm for the instance named
// `instance_name` (read via read_instance(), same "instances/<name>.txt"
// convention as read_instance.cpp) and prints the final solution (or a
// message that no feasible x* was ever found) to stdout.
//
// time_limit: optional wall-clock budget for the ENTIRE CPLEX solve,
// measured from the moment the instance is read
// (so it also covers the initial MRGAP solve). <= 0.0 (the default)
// means "no limit" -- the loop runs until it converges or the master
// runs out of candidates, exactly as before.
//
// When the time limit is hit, the run stops early and reports whatever
// incumbent (best_x / best_recourse_cost / best_scenarios) has been
// proven feasible so far -- the same "have_best" fallback path already
// used when the master runs out of candidates. There is no guarantee of
// optimality (or even convergence) in that case; the printed LB/UB gap
// (visible in the console log leading up to the cutoff) is the only
// indication of how close the run got.
//
// Returns 0 on a normal run (including one stopped early by the time
// limit), 1 if the instance's deterministic MRGAP warm-start problem
// itself is infeasible (in which case the real stochastic problem is
// reported infeasible too and nothing further is attempted) -- the same
// convention main() previously used as its own exit code.
//
// out_result: if non-null, filled in with the same summary data that
// gets written to output/<instance_name>.json (see results_export.h) --
// including result.nlbbd_feasible, result.nlbbd_time_sec (wall-clock time
// of the master/subproblem loop only, excluding the MRGAP solve),
// result.iterations, result.lb/ub/gap (read from the master's final
// LB/UB at the moment the loop exits, gap computed as (ub-lb)/lb with a
// 0.0 fallback when ub == 0). Optional -- most callers looping over many
// instances don't need to inspect this in C++ at all, since the JSON
// file is written unconditionally regardless.

int run_deterministic_equivalent(const std::string& instance_name, const double time_limit = 0.0, RunResult* out_result = nullptr);

int run_mrgap(const std::string& instance_name);
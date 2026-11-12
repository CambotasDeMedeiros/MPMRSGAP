// constants.h
// -----------------------------------------------------------------------
// Project-wide numerical constants and thread settings.
// -----------------------------------------------------------------------
#pragma once

// Zero threshold: any |value| < EPS is treated as zero, and any binary
// variable value within EPS of 0 or 1 is treated as exactly 0 or 1, respectively.
// Used when reading solver output (rounding near-binary LP/MIP values)
// and when comparing floating-point quantities elsewhere in the project.
constexpr double EPS = 1e-6;
constexpr double gap_tolerance = 1e-6;

// MIP gap CPLEX itself is allowed to stop at, for every CPLEX-based
// solve in this project. Must stay well below gap_tolerance (the outer
// convergence/pruning tolerance above), or the outer checks are
// comparing numbers to a precision the underlying solves don't
// actually guarantee.
constexpr double cplex_mip_gap = 1e-9;

// --- Thread settings (set once at startup, see main.cpp; read-only after) ---
// CPLEX threads for each Subproblem / RelaxedSubproblem. KEEP AT 1 whenever
// worker_threads > 1: parallelism comes from solving many small models at
// once, and CPLEX threads on top of that would oversubscribe the cores.
inline int n_threads = 1;

// CPLEX threads for the single big models: MasterProblem and
// DeterministicEquivalent. (More than 1 makes CPLEX's MIP search
// non-deterministic run to run.)
inline int master_threads = 1;

// worker_threads: also used by ClassicLBBDSolver(branches), SAAProxy(scenarios)
// and any parallel_for.master_threads : also used by SAARecourse, 
// IndividualWaitAndSee and ExpectedValueProblem.
inline int worker_threads = 1;

// Master switch for the extra effort statistics (decomposition_stats.h): when
// false nothing is aggregated and no *_stats.json file is written. Set once at
// startup from main.cpp (report_decomposition_stats); read-only afterwards.
inline bool collect_decomposition_stats = true;

// Every Lagrangian cut right-hand side is relaxed by this amount (floating point safety:
// a cut must never be even slightly stronger than the bound it is derived from).
constexpr double lagrangian_slack = 1e-7;

// If true, generate only a single Lagrangian event where every unknown job is set to 1
// (the "all-ones" continuation). This produces one dual LP per master/node instead of
// one per costly realization. Set per run from main.cpp: "-L1" -> true, "-L" -> false.
inline bool lagrangian_all_ones_only = true;

// Over-assignment penalty cuts on the child thetas (see tree_solver.cpp), and master (see MasterProblem::add_overassignment_cuts).
// Set per run from main.cpp: "-OVER_CUTS" -> true, absent -> false.
inline bool overassignment_cuts = false;
const int maximum_over_assignment_cuts = 10000;
constexpr long long master_cover_node_limit = 50000;

// Per-scenario reassignments are collected and written to the results JSON only
// for instances with at most this many jobs (the number of leaves grows exponentially with nR).
constexpr int max_jobs_for_scenario_export = 0;

// Penalty for no materialization. If bool_penalty_for_no_materialization is true, a job that does
// not materialize earns only (1 - value_penalty_for_no_materialization) of its revenue, i.e. the
// first-stage value is  sum a_ir x_ir - value_penalty * sum a_ir x_ir (1 - p_r)  (see
// first_stage_revenue). Set per run from main.cpp (methods P0.5 / P1.0); default: off.
// "inline" (not "const"): one shared mutable variable instead of one private copy per .cpp file.
inline bool bool_penalty_for_no_materialization = false;
inline double value_penalty_for_no_materialization = 0.5;


// If true, the all-ones relaxed recourse model (RelaxedSubproblem) is embedded in the master.
inline bool relaxed_in_master = true;
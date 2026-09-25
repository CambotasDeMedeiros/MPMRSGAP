// deterministic_equivalent.h
// -----------------------------------------------------------------------
// Full deterministic equivalent (extensive form) of the MPMRSGAP: ONE
// monolithic CPLEX MIP that jointly optimizes the first-stage assignment
// x_ir AND the full, non-anticipative tree of second-stage reallocation
// decisions w, over EVERY possible job-materialization scenario -- with
// NO Benders / Nested-LBBD decomposition at all. Intended purely to
// VALIDATE the Nested-LBBD algorithm's answer against a from-scratch,
// textbook extensive-form formulation on instances small enough to solve
// this way (see "SCALABILITY" below) -- exactly what a reviewer asking
// to "try the deterministic equivalent on small instances" is asking
// for.
//
// WHY THIS IS HARDER THAN A TEXTBOOK TWO-STAGE DE:
//   In a standard two-stage stochastic program, x has no scenario index
//   and w does (one set of second-stage variables per scenario), and
//   that alone is enough for non-anticipativity: x is decided before
//   ANY uncertainty, and w is decided after ALL of it, so there's no
//   partial-information subtlety to encode.
//
//   Here the second-stage decisions are made PERIOD BY PERIOD as more of
//   the tree's uncertainty is revealed (see README's problem overview),
//   and -- critically -- WHICH jobs are revealed at WHICH period is
//   itself a consequence of x (job r's materialization becomes known
//   once ITS OWNER's period arrives, and the owner is exactly what x
//   decides). That makes this a stochastic program with
//   DECISION-DEPENDENT (endogenous) information structure: the
//   "filtration" itself depends on the first-stage decision, not just
//   the second-stage cost -- this is why Nested-LBBD fixes x FIRST
//   (per master round) before ever building a scenario tree, rather
//   than optimizing x and the tree jointly in one shot.
//
// HOW THIS IS HANDLED HERE:
//   Every job's materialization is independent of assignment (Bernoulli
//   p_r regardless of who ends up owning it -- see README), so the
//   underlying sample space Omega = {0,1}^nR does NOT depend on x at
//   all; only the INFORMATION STRUCTURE over it does. This class
//   therefore:
//     1. Enumerates the FULL sample space explicitly: one scenario per
//        gamma in {0,1}^nR (2^nR scenarios total -- see SCALABILITY),
//        each with a fixed probability rho^s = prod_r p_r^gamma_r *
//        (1-p_r)^(1-gamma_r), independent of x.
//     2. Creates its OWN copy of w[s][i][j][r] for EVERY scenario s and
//        every (i, j) with j != i and t_j >= t_i (period-based, 
//        mirroring RelaxedSubproblem/Subproblem: same-period peers can 
//        trade in both directions, later-period agents are 
//        one-directional targets).
//     3. Ties w to x via the SAME eligibility/capacity relationships
//        Subproblem/RelaxedSubproblem already use, just written with
//        x_ir as a genuine decision variable rather than a fixed
//        constant -- these stay LINEAR because gamma_r^s is a plain
//        0/1 CONSTANT once s is fixed (only x_ir is a variable in each
//        term, e.g. q[i][h][r] * gamma_r^s * x_ir has a known numeric
//        coefficient).
//     4. Adds explicit NON-ANTICIPATIVITY constraints: for agent i and
//        job r'', define
//          known_i(r'') = sum_{k : t_k <= t_i} x[k][r'']
//        -- a job owned by any agent whose period is <= i's (same 
//        period included) is known to i, because ScenarioTree reveals 
//        a whole level's jobs jointly. The constrained variables are 
//        i's own w[s][i][j][r] for every j in later[i].
//        (0/1 automatically, by the assignment constraint -- 1 iff
//        SOME agent with index <= i, i.e. period <= i's, owns r''; see
//        the class comment's index/period convention -- note this
//        naturally includes i owning r'' itself). For every pair of
//        scenarios s, s' that differ ONLY in bit r'', and every one of
//        i's own w variables (j > i, any r):
//          w[s][i][j][r] - w[s'][i][j][r] <= known_i(r'')
//          w[s'][i][j][r] - w[s][i][j][r] <= known_i(r'')
//        i.e. i's decisions are forced IDENTICAL across s/s' whenever
//        r'' is NOT yet known to i (known_i(r'') = 0), and left free
//        whenever it is (known_i(r'') = 1, RHS = 1, vacuous since w is
//        binary). Chaining these single-bit-flip constraints across the
//        whole hypercube transitively forces i's decision to depend
//        only on the bits it's entitled to see, for WHATEVER x the
//        solver ultimately picks -- without ever having to fix x first.
//
//   A scenario for which NO feasible w exists, for a given x, simply has
//   no feasible completion of the MIP under that x -- exactly mirroring
//   how Nested-LBBD would rule x out with a feasibility ("no-good") cut,
//   except here it's just ordinary MIP infeasibility for that x, handled
//   automatically by the solver (no separate elastic/penalty machinery
//   needed).
//
// ALSO INCLUDES, for fidelity to the same model MasterProblem::build()
// solves: the hard, DETERMINISTIC (gamma = 1 for every job) capacity
// constraint on the last-period agent(s) only when exactly one agent 
// has t_i == nT (as in MasterProblem::build()) -- see that class's own
// comment for why this is baked into the model itself, not just an
// algorithmic device.
//
// SCALABILITY (why this is a VALIDATION tool, not a production solver):
//   Variables: O(2^nR * nN^2 * nR). Non-anticipativity constraints alone:
//   O(nR * 2^(nR-1) * nN^2 * nR). Both explode quickly -- this class
//   prints a loud warning (mirroring ScenarioTree::expand_level's own
//   m > 20 warning) once nR is large, and is only intended to be run on
//   toy instances (a handful of jobs/agents) for the specific purpose of
//   confirming Nested-LBBD's reported objective matches this
//   independent, from-scratch formulation.
//
// ASSUMPTION (same as RelaxedSubproblem): Eligibility and known_i() are 
// decided purely by comparing starting periods t_i; no agent index is 
// compared and there is no constructor-time check. (The instance file 
// should still list agents in non-decreasing period order, as elsewhere 
// in the project.)
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"
#include "../include/tree_solver.h"   // for ScenarioSolution (per-scenario probability/gamma/w)

#include <ilcplex/ilocplex.h>
#include <string>
#include <unordered_map>
#include <vector>
#include <limits>

ILOSTLBEGIN

struct DeterministicEquivalentSolution {
    bool feasible = false;               // an incumbent exists (optimal OR time-limited)
    bool optimal = false;                // CPLEX proved optimality
    bool time_limit_reached = false;     // CPLEX stopped because of the time limit
    double objective_value = 0.0;        // incumbent objective (a valid LB, maximization)
    double best_bound = std::numeric_limits<double>::infinity();  // CPLEX best bound (a valid UB)
    double mip_gap = std::numeric_limits<double>::infinity();     // CPLEX relative gap (inf if no incumbent)
    std::vector<std::vector<double>> x;

    // One entry per scenario s = 0..num_scenarios()-1 -- the FULL
    // enumerated {0,1}^nR sample space this class solves over (see
    // build_scenarios()). Unlike TreeSolver::per_scenario_solutions()
    // (tree_solver.h), nothing here is skipped or aggregated: this class
    // already builds a variable set for every scenario unconditionally,
    // so extraction just reads every one of them back. Reuses
    // ScenarioSolution's own shape (probability, dense gamma, dense w)
    // so the Nested-LBBD and deterministic-equivalent "scenarios" blocks
    // can be compared/diffed directly for the same validation instance.
    // Populated only when feasible == true (see extract_solution() in
    // the .cpp); empty (not sized) otherwise.
    std::vector<ScenarioSolution> scenarios;
};

class DeterministicEquivalent {
public:
    explicit DeterministicEquivalent(const Instance& instance);
    ~DeterministicEquivalent();

    // Non-copyable: owns a CPLEX environment (IloEnv).
    DeterministicEquivalent(const DeterministicEquivalent&) = delete;
    DeterministicEquivalent& operator=(const DeterministicEquivalent&) = delete;

    // Builds every variable/constraint described in the class comment.
    // Must be called exactly once, before the first solve(). Prints a
    // warning (see class comment / SCALABILITY) if nR is large enough
    // that this is likely impractical; does NOT refuse to build purely
    // based on size (that judgment call is left to the caller / the
    // run_deterministic_equivalent() convenience function below, which
    // does refuse past a hard threshold).
    void build();

    // Solves the monolithic MIP directly with CPLEX -- no decomposition,
    // no cuts, no outer loop. Returns true if an optimal/feasible
    // solution was found.
    bool solve();

    double get_objective_value() const;
    const DeterministicEquivalentSolution& get_solution() const { return last_solution_; }

    // Number of scenarios enumerated (2^nR).
    long long num_scenarios() const { return num_scenarios_; }

    // Turn CPLEX log output on/off (off by default).
    void set_verbose(bool verbose);

    // Exports the model to disk (see MasterProblem::export_model for
    // format/semantics). Must be called after build().
    void export_model(const std::string& filename);

    // Optional wall-clock time limit passed straight to CPLEX
    // (IloCplex::Param::TimeLimit). <= 0.0 (the default, if never
    // called) means no limit.
    void set_time_limit(double seconds);

private:
    const Instance& instance_;

    IloEnv env_;
    IloModel model_;
    IloCplex cplex_;

    IloArray<IloBoolVarArray> x_;   // x_[i][r]

    // w_[s][i][j][r] : only created for j in later[i], i.e. j != i 
    // with t_j >= t_i  than i (see class comment) -- one full, 
    // independent copy per scenario s; tied together across 
    // scenarios only via the explicit non-anticipativity 
    // constraints added in build().
    std::vector<std::unordered_map<int, std::unordered_map<int, std::unordered_map<int, IloBoolVar>>>> w_;

    long long num_scenarios_ = 0;
    std::vector<std::vector<int>> gamma_;     // gamma_[s][r] in {0,1}
    std::vector<double> scenario_prob_;       // scenario_prob_[s] = rho^s = P(this exact joint realization)

    bool built_ = false;
    bool verbose_ = false;

    DeterministicEquivalentSolution last_solution_;

    // Enumerates every gamma in {0,1}^nR and its probability. Called
    // once, at the start of build().
    void build_scenarios();

    void extract_solution();
};

// Convenience entry point mirroring run_nested_lbbd()'s shape (see
// solver_runner.h): reads the instance, builds and solves its
// deterministic equivalent, and prints a one-line objective summary
// (or an infeasibility/timeout message) to stdout.
//
// Refuses (prints a message, returns 1) without ever building anything
// if inst.nR > 20 -- past that point 2^nR scenarios alone, before even
// counting non-anticipativity constraints, are no longer a "small
// instance" in any practical sense. Intended usage is exactly what the
// class comment describes: run this AND run_nested_lbbd() on the SAME
// small instance and compare the two reported objectives.
//
// time_limit_seconds: forwarded to DeterministicEquivalent::set_time_limit
// (<= 0.0 means unlimited, i.e. run to CPLEX's own proof of optimality
// or genuine infeasibility).
// export_model_flag: when true, dumps the built model to
// output/deterministic_equivalent_<instance_name>.lp before solving, for
// inspection -- same convention as solver_runner's own export_models
// flag.
//
// NOTE: this overload is a quick stdout-only convenience, separate from
// solver_runner.h's own run_deterministic_equivalent(instance_name,
// time_limit, RunResult*) overload (the one main.cpp actually calls) --
// that one additionally writes <instance_name>_deterministic_equivalent.json
// via deterministic_equivalent_results_export.h. Both share the class
// above; they differ only in what they do with the resulting solution.
//
// Returns 0 if a feasible solution was found (printed to stdout), 1
// otherwise (refused due to size, or CPLEX reported infeasible / hit the
// time limit without a solution).
int run_deterministic_equivalent(const std::string& instance_name,
    double time_limit_seconds = 0.0, bool export_model_flag = false);
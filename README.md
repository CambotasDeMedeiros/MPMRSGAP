# MPMRSGAP: Nested Logic-Based Benders Decomposition

A C++/CPLEX implementation of a **Nested Logic-Based Benders Decomposition
(NLBBD)** algorithm (using the Fast Forward heuristic) for the
**Multi-Period Multi-Resource Stochastic Generalized Assignment Problem
(MPMRSGAP)**.

A heuristic approach based on **Simulated Annealing** for solving the master
problems and a **Genetic Algorithm** for solving the subproblems is also
implemented, using the same branching strategy as the NLBBD algorithm.

Jobs are assigned to agents up front, but each job only "materializes" (actually
needs to be done) with some probability, revealed period by period depending on
the agent it was assigned to. If an agent's realized workload exceeds its
capacity, jobs already assigned to it can be reassigned ("reallocated") to
agents active in later periods, at a cost. The algorithm decomposes the
resulting multi-stage stochastic combinatorial optimization problem into a
**master assignment problem** and a **scenario tree of recourse subproblems**,
connected by combinatorial Benders cuts.

This code accompanies the following manuscript (submitted):

> Cambotas De Medeiros, D., Fazi, S., & Rezaei, J. (n.d.). _Multi-Period
> Multi-Resource Stochastic Generalized Assignment Problem: model and exact
> approach._ European Journal of Operational Research.

---

## Problem overview

- **nN** agents, **nR** jobs, **nH** resource types, **nT** periods.
- Each agent `i` starts operating at period `t_i`.
- Each job `r` materializes with probability `p_r` (Bernoulli, independent).
- `a[i][r]`: revenue of assigning job `r` to agent `i`.
- `q[i][h][r]`: resource-`h` consumption if job `r` is done by agent `i`.
- `Q[i][h]`: agent `i`'s capacity for resource `h`.
- `c[i][j][r]`: cost of reassigning job `r` from agent `i` to agent `j`.

**First-stage decision:** `x[i][r] ∈ {0,1}` — assign job `r` to agent `i`
(`sum_i x_ir = 1` for every job).

**Second-stage (recourse) decision, per scenario:** `w[i][j][r] ∈ {0,1}` —
reassign job `r` (originally given to `i`) to a later agent `j`, if needed to
respect `j`'s realized capacity.

**Objective:** maximize expected profit = first-stage revenue minus the
expected cost of reassignments (recourse), evaluated over the full tree of
job-materialization scenarios.

### Core assumptions

- **One agent per period.** If more than one agent is active in the same
  period, the model is not valid as-is: the `w` reallocation variables were
  not designed for that case (see `Subproblem`'s one-agent-per-level
  assumption). Supporting multiple agents per period requires changes to the
  code itself, not just the instance data — specifically, allowing `w` to
  equal one between two agents that start in the _same_ period, not just
  strictly-later ones.
- **One agent in the last period.** If more than one agent has `t_i == nT`,
  the model is likewise not valid as-is. Handling that case requires a manual
  reformulation — e.g. introducing a decision variable that discards any
  solution where every last-period agent is overassigned (in at least one
  resource type) — rather than a simple configuration change. Possibly, when
  the master problem returns a solution where all agents in the last period
  are overassigned, we immediatly discard it.

---

## Algorithmic architecture

```
   main.cpp: for each instance name -> run_nested_lbbd(...)   [solver_runner.h/.cpp]

                       ┌───────────────────┐
        MIP start ───► │   MasterProblem    │◄── feasibility / optimality cuts
   (from MRGAP)        │ (x_ir, theta_0)    │
                       └─────────┬──────────┘
                                 │ x*
                                 ▼
                   ┌─────────────────────────────┐
   cheap bound ───► │      RelaxedSubproblem      │  (pruning gate before
   (aggregated,     │  "everything materializes"  │   paying for a full tree
    all-jobs-1)      │        single MIP          │   solve)
                   └─────────────────────────────┘
                                 │ survives pruning
                                 ▼
                       ┌───────────────────┐
                       │   ScenarioTree     │  (levels = periods,
                       │  (x*-dependent)    │   branches = job realizations)
                       └─────────┬──────────┘
                                 ▼
                       ┌───────────────────┐
                       │    TreeSolver      │  level-synchronized
                       │  (forward/backward │  forward/backward sweep of
                       │      sweep)        │  per-node Subproblems
                       └─────────┬──────────┘
                                 │ recourse cost Q(x*)
                                 ▼
                     back to MasterProblem as an
                     optimality cut on theta_0

                                 │  (loop until UB - LB <= gap_tolerance,
                                 │   or run out of candidates, or time limit)
                                 ▼
                       ┌───────────────────┐
                       │  results_export    │  writes output/<instance>.json
                       │  solution_printer  │  prints final solution to stdout
                       └───────────────────┘
```

1. **`main.cpp`** just picks a list of instance names and run-time options
   (whether to export `.lp` models, whether to aggregate trivial scenario
   paths, and an optional wall-clock time budget) and calls
   **`run_nested_lbbd`** (`solver_runner.h/.cpp`) once per instance. All of
   the algorithm's outer-loop logic described below lives in
   `solver_runner.cpp`, not in `main.cpp`.
2. **`solve_mrgap`** (deterministic MRGAP, `mrgap.h/.cpp`) produces a fast,
   good starting assignment (every job treated as certain, every agent's own
   capacity enforced directly) and is handed to `MasterProblem` as a CPLEX MIP
   start, giving the outer loop an initial lower bound for free.
3. **`MasterProblem`** (`master_problem.h/.cpp`) solves
   `max sum a_ir x_ir - theta_0`, subject to assignment constraints, the
   _last-period_ agent's capacity constraint, and every Benders cut added so
   far. `theta_0` is a single recourse variable representing the whole
   scenario tree's expected reassignment cost.
4. **`RelaxedSubproblem`** (`relaxed_subproblem.h/.cpp`) is a cheap
   single-MIP relaxation of the entire scenario tree (aggregates every
   root-to-leaf path into one "all jobs materialize" model, reallocation
   allowed from any agent to any later-indexed agent). Its optimum is a valid
   _lower bound_ on the true recourse cost, so `f(x*) − Q̂(x*)` is a valid
   _upper bound_ on the true objective at `x*`. Used to prune obviously
   dominated or infeasible `x*` candidates **before** paying for a full tree
   solve.
5. **`ScenarioTree`** (`scenario_tree.h/.cpp`) builds, level by level (one
   level per period), the tree of job-materialization branches for a given
   master solution `x`, computing each branch's realized demand (`xi`),
   probability (`pi`), and cumulative path probability (`rho`).
6. **`Subproblem`** (`subproblem.h/.cpp`) is one node of that tree: given the
   single agent active at that level, decides which of its (materialized)
   jobs must be pushed to a later agent to respect capacity, given jobs
   already pushed in from ancestors (`inbound_jobs`). Persistent, incremental
   CPLEX model — cuts accumulate across resolves instead of rebuilding.
7. **`TreeSolver`** (`tree_solver.h/.cpp`) drives a **level-synchronized
   nested-Benders forward/backward sweep** over the whole tree: descend,
   solving newly-relevant nodes; ascend, tightening parents with optimality
   cuts derived from their children's solved objectives; repeat until the
   root level converges. It also implements early pruning (abort the sweep
   the moment partial level-0 bounds prove `x*` can't beat the master's
   current incumbent) and produces the true expected recourse cost `Q(x*)`.
8. Back in **`solver_runner.cpp`**, `Q(x*)` becomes an integer optimality cut
   on `theta_0` (or a no-good feasibility cut, if any subproblem was
   infeasible, or the tree sweep was pruned early), the master is re-solved,
   and the loop repeats until `master.UB - master.LB ≤ gap_tolerance`, the
   master runs out of candidates, or an optional wall-clock time limit is hit.
9. **`solution_printer`** (`solution_printer.h/.cpp`) prints the final
   converged assignment, per-agent resource usage, every scenario's
   reassignment decisions, and the objective summary.
10. **`results_export`** (`results_export.h/.cpp`) serializes a summary of
    the run (feasibility, objective, LB/UB/gap, timings, the winning
    assignment, and every scenario's reassignment decisions) to
    `output/<instance_name>.json`, one file per instance, so a downstream
    script can aggregate results across many instances without re-running
    the solver.

### Key algorithmic techniques

- **Warm start from a deterministic relaxation.** The MRGAP solution (every
  job assumed certain) seeds both the master's MIP start and its initial
  lower bound.
- **Three levels of early pruning**, each cheaper than the one it guards:
  1. `RelaxedSubproblem` gives a fast recourse _estimate_ per master
     solution, discarding it immediately if it can't beat the current LB —
     before a scenario tree is even built.
  2. `TreeSolver`'s sweep aborts mid-solve the moment partial level-0
     LB/UB bounds prove the current incumbent can't be improved.
  3. Infeasible subproblems trigger an immediate no-good cut on their
     parent, rather than waiting for the whole sweep to finish.
- **Zero-decision shortcuts.** `Subproblem::solve()` and
  `RelaxedSubproblem::solve()` skip CPLEX entirely when a node has no real
  decision variable at all, falling back to a plain numeric feasibility
  check.
- **Trivial-subtree aggregation (optional).** When `aggregate_trivial_paths`
  is enabled, `TreeSolver` proves — without ever building a `Subproblem` for
  it — that an entire root-to-leaf subtree can never require a
  reassignment, and collapses it into a single zero-cost leaf instead of
  enumerating its branches.
- **A hard capacity constraint on the last-period agent** in `MasterProblem`
  guarantees the master never proposes an `x*` that is infeasible by
  construction for that agent.
- **Incremental CPLEX models.** `MasterProblem`, `Subproblem`, and
  `TreeSolver` build their CPLEX models once and add rows/variables
  incrementally (`model_.add(...)`, `setLinearCoef`, `setUB`/`setBounds`)
  rather than rebuilding from scratch, so CPLEX can warm-start each resolve.
  `RelaxedSubproblem` is the one exception: since its variable set depends on
  `x_solution`, it rebuilds from scratch on every `solve()` call.
- **Lazy, single aggregated recourse variable.** `theta_k` (in
  `MasterProblem`) and `theta_t` (in `Subproblem`) are created on demand,
  the first time a cut references them. The master uses just one `theta_0`
  for the whole tree's expected recourse cost — `TreeSolver` already
  aggregates the full tree into one number per `x*`, so finer-grained
  `theta_k`'s aren't needed.
- **Terminal vs. pending nodes.** The forward/backward sweep carefully
  distinguishes "infeasible" (terminal — only an ancestor's new decision can
  fix it) from "pending" (needs its children revisited), to avoid infinite,
  non-progressing loops between levels.

## Complexity

Both the outer Nested-LBBD loop and the scenario-tree sweep it drives are
worst-case exponential, since each layer wraps an NP-hard decision: the
master and every `Subproblem`/`RelaxedSubproblem` are MIPs, and the number
of outer Benders rounds is bounded only by the number of distinct
assignments `x` (each round's cut permanently removes at least one). The
one *exact*, solver-independent combinatorial term is the scenario tree
itself: since job-materialization branches are enumerated independently
per period and every job belongs to exactly one agent, a fully expanded
tree has exactly `2^nR` leaves regardless of how jobs are distributed
across periods — this is the actual driver of runtime on non-trivial
instances, not the MIP solves themselves. `aggregate_trivial_paths` and
`Subproblem`'s trivial/degenerate fast paths (skipping CPLEX whenever a
node's `w` is fixed to 0, either because nothing needs reallocating or an
inbound-plus-baseline check proves it directly) attack this term
directly, by proving whole subtrees need no branching or solve at all,
rather than trying to speed up individual solves. `RelaxedSubproblem`
attacks the outer loop's analogous blowup the same way, pruning a
candidate `x*` before a tree is ever built for it. Neither changes the
worst-case bound; both are what keep typical instances far below it.

---

## Heuristic pipeline

Alongside the exact Nested-LBBD solver above, the project includes an
optional, fully CPLEX-free heuristic pipeline (`run_heuristic`, entry point
in `heuristic_runner.h/.cpp`) for larger instances where an exact solve is
too slow, or as a fast source of a good starting incumbent. It reuses the
same two ingredients the exact algorithm uses to evaluate one candidate
`x*` — a first-stage revenue term and a recourse-cost estimate — just
computed by metaheuristics instead of CPLEX:

- **Initial incumbent (`mrgap_ga.h/.cpp`):** solves the same deterministic
  MRGAP model as `solve_mrgap()`, but with the GA machinery from
  `ga_heuristic.h/.cpp` instead of CPLEX, so a caller never needs CPLEX at
  all for this pipeline.
- **Outer search (`sa_heuristic.h/.cpp`):** Simulated Annealing over the
  master assignment `x`, scoring each candidate move with
  `RelaxedSubproblem`'s cheap "everything materializes" upper-bound estimate
  of the recourse cost — the same relaxation the exact pipeline uses for
  pruning, just as SA's whole objective here rather than a one-shot bound.
- **True recourse evaluation (`ga_heuristic.h/.cpp`):** once per outer
  round, `heuristic_runner` evaluates the TRUE expected recourse cost
  `Q(x)` of SA's best `x` via `ga_recourse::RecourseEstimator` — a single,
  non-anticipative forward sweep of the real scenario tree, solving one
  small local GA per scenario-tree node that actually needs a reallocation
  decision (see the header comment in `ga_heuristic.h` for why this must be
  per-_node_, not per-leaf-scenario, to respect non-anticipativity). The
  result is cached (`RecourseCache`) so every future SA round can prefer
  this ground truth over the cheap relaxed proxy whenever it re-encounters
  the same `x`.
- **Alternation (`heuristic_runner.h/.cpp`):** SA and the GA recourse
  evaluator alternate for a bounded number of outer rounds (or until SA
  stops improving, or a wall-clock limit is hit), progressively upgrading
  the search's own objective for every `x` it has actually paid to
  evaluate exactly.

### Handling structurally infeasible nodes in the GA recourse estimator

Unlike the exact pipeline — where `TreeSolver` solves the whole scenario
tree as one connected system of MIPs and an infeasible child immediately
produces a no-good (feasibility) cut on its _parent_, forcing a different
`w*` there before anything below is revisited — `RecourseEstimator` solves
each node's local reallocation problem independently, forward-only, with
no automatic feedback loop. A node found structurally infeasible there
(over capacity, with no job of its own left to shed and/or nowhere later
to push to) is therefore frequently just a symptom of _which upstream node
pushed what inbound_, not a proof that no non-anticipative policy exists
for this `x` at all.

To avoid discarding an otherwise-usable `x` over a single node's poor
local GA choice, `RecourseEstimator::solve()` uses **bounded backtracking
with a penalty fallback** instead of failing outright the moment one node
is infeasible:

1. When node `n` is found infeasible, the estimator walks `n`'s ancestor
   chain to find the nearest ancestor whose already-solved local GA pushed
   a job into `n`'s own agent — the decision "blamed" for `n`'s
   infeasibility.
2. That specific `(job, target agent)` pair is forbidden at the culprit
   node (encoded as effectively infinite resource usage for that pairing,
   so the existing GA feasibility/penalty logic naturally avoids it — no
   changes to the GA machinery itself), and the whole forward sweep is
   restarted from the root with the new exclusion in effect.
3. Each culprit node gets a small, bounded number of such retries
   (`GAHeuristicParams::ga_max_backtrack_attempts_per_node`, default 3),
   and the whole `solve()` call has an overall retry budget
   (`GAHeuristicParams::ga_max_total_backtracks`, default 50), so this is
   guaranteed to terminate.
4. If a node is still infeasible once its culprit's retry budget (or the
   overall budget) is exhausted:
   - At level 0 (no ancestor at all to blame — the same special case
     `TreeSolver::classify_level` gives level 0 in the exact method), the
     whole `x` is reported infeasible (`-infinity`), exactly as before.
   - Otherwise, instead of failing the whole `x`, a large,
     path-probability-weighted penalty is added to the returned total
     (mirroring the same-file `calculate_penalty()`'s per-node penalty,
     promoted to the cross-node level) and the sweep continues, treating
     the node as a zero-decision leaf.

`RecourseEstimator` exposes `num_backtracks()`, `num_penalized_nodes()`,
and `accrued_penalty()` after `solve()` for diagnosing how often this
mechanism fires — frequent triggering on real instances is a signal that
SA's proposed `x`'s are landing close to infeasible and may be worth
discouraging earlier, in `sa_heuristic.cpp`'s own move acceptance, rather
than only patched up after the fact here.

---

## File guide

| File                        | Purpose                                                                                                                                                |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `main.cpp`                  | Picks instance names + run-time options and calls `run_nested_lbbd` for each.                                                                          |
| `solver_runner.h/.cpp`      | The actual outer Nested-LBBD loop (MRGAP warm start, pruning, master/tree-solve rounds, time limit).                                                   |
| `read_instance.h/.cpp`      | Parses a GAP-U instance file into `struct Instance`.                                                                                                   |
| `constants.h`               | Global `EPS` (binary/zero rounding tolerance) and `gap_tolerance`.                                                                                     |
| `cut_types.h`               | Cut term/sense/type/info structs used by `MasterProblem` (`CutMasterTerm`/`CutMasterInfo`) and `Subproblem` (`CutSubproblemTerm`/`CutSubproblemInfo`). |
| `mrgap.h/.cpp`              | Deterministic MRGAP solver used to build a fast MIP-start incumbent.                                                                                   |
| `master_problem.h/.cpp`     | First-stage assignment MIP with dynamically-added Benders cuts.                                                                                        |
| `relaxed_subproblem.h/.cpp` | Cheap aggregated "worst-case" recourse relaxation, used to prune candidate `x*` before a full tree sweep.                                              |
| `scenario_tree.h/.cpp`      | Builds/expands the per-period tree of job-realization scenarios for a fixed `x`.                                                                       |
| `subproblem.h/.cpp`         | One scenario-tree node's recourse MIP (reallocation decisions `w`, child `theta_t` estimates).                                                         |
| `tree_solver.h/.cpp`        | Orchestrates all `Subproblem`s over a `ScenarioTree` via the forward/backward sweep; produces `Q(x*)`.                                                 |
| `solution_printer.h/.cpp`   | One-shot pretty-printer for the final converged solution.                                                                                              |
| `results_export.h/.cpp`     | Serializes a run's summary (objective, LB/UB/gap, assignment, per-scenario `w`) to `output/<instance>.json`.                                           |

#### Heuristic pipeline (optional, CPLEX-light alternative — see "Heuristic pipeline" section below)

| File                              | Purpose                                                                                                                                               |
| --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `mrgap_ga.h/.cpp`                 | GA-based alternative to `solve_mrgap()` for the initial incumbent — same deterministic MRGAP model, solved without CPLEX.                             |
| `sa_heuristic.h/.cpp`             | Simulated Annealing search over the master assignment `x`, scored by `RelaxedSubproblem` (or a cached true recourse cost, once known).                |
| `ga_heuristic.h/.cpp`             | Non-anticipative, per-node GA estimator of the true expected recourse cost `Q(x)`, with bounded backtracking + penalty fallback for infeasible nodes. |
| `heuristic_runner.h/.cpp`         | Alternates SA (fast, cheap-relaxation-driven) and the GA recourse estimator (slow, exact-tree-structure-respecting) across outer rounds.              |
| `heuristic_results_export.h/.cpp` | Serializes a heuristic run's summary to `output/<instance>_heuristic.json` (a different filename than the exact pipeline's own output).               |

### Folder structure

```
.
├── src/          # .cpp source files
├── include/      # .h header files
├── instances/    # instance data files (e.g. mpmrsgap_01.txt)
├── output/       # solver output (.lp model exports, result files)
└── README.md
```

---

## Building

This project requires **IBM ILOG CPLEX / Concert Technology** (`ilcplex/ilocplex.h`).

1. Install CPLEX and note its install path.
2. Link against `concert`, `ilocplex`, `cplex`, and the platform pthread
   library, with the corresponding include directories on your compiler's
   search path (e.g. via CMake `find_package` or manually pointing to
   `cplex/include`, `concert/include`, `cplex/lib/...`, `concert/lib/...`).
3. Compile all `.cpp` files in this project together (C++17 or later, for
   structured bindings and `std::filesystem`).

Example (adjust paths to your CPLEX installation):

```bash
g++ -std=c++17 -O2 \
    -I/opt/ibm/ILOG/CPLEX_Studio/cplex/include \
    -I/opt/ibm/ILOG/CPLEX_Studio/concert/include \
    *.cpp -o mpmrsgap_solver \
    -L/opt/ibm/ILOG/CPLEX_Studio/cplex/lib/x86-64_linux/static_pic \
    -L/opt/ibm/ILOG/CPLEX_Studio/concert/lib/x86-64_linux/static_pic \
    -lilocplex -lconcert -lcplex -lm -lpthread -ldl
```

---

## Running

```bash
./mpmrsgap_solver
```

`main.cpp` runs a list of instances, one after another:

```cpp
std::vector<std::string> instance_names = {
    "mpmrsgap_01",
    "mpmrsgap_02",
};

for (const auto& name : instance_names) {
    run_nested_lbbd(name, export_models, aggregate_trivial_paths, time_limit_seconds);
}
```

Each name is read from `instances/<name>.txt` (relative path, see
`read_instance.cpp`) — edit `instance_names` to change which instances are
run.

### Configuration options (top of `main.cpp`)

| Option                    | Default | Effect                                                                                                                                                                                                                                        |
| ------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `export_models`           | `false` | Dumps every master/relaxed-subproblem/subproblem model built during the run to `.lp` files in `output/` each round, for debugging.                                                                                                            |
| `aggregate_trivial_paths` | `true`  | Collapses any root-to-leaf scenario path that's provably trivial the whole way down into a single zero-cost leaf instead of enumerating it branch by branch — a performance optimization only; the reported solution is identical either way. |
| `time_limit_seconds`      | `300.0` | Wall-clock budget for the entire Nested-LBBD loop, per instance. `<= 0.0` means unlimited. This is a coarse, loop-boundary check (see `solver_runner.h`) rather than a hard per-solve CPLEX cutoff.                                           |

Each run also writes a JSON summary to `output/<instance_name>.json`
(assignment, per-scenario reassignments, objective/LB/UB/gap, timings — see
`results_export.h`), regardless of whether the run converged, ran out of
candidates, or hit the time limit.

### Instance file format

A flat whitespace-separated token stream:

```
nN nR nH nT
t_1 ... t_nN
p_1 ... p_nR
a_{i,r}     for i=1..nN, r=1..nR      (nN rows of nR values)
Q_{i,h}     for i=1..nN, h=1..nH      (nN rows of nH values)
q_{i,r}^h   for i=1..nN, h=1..nH, r=1..nR   (nN*nH rows of nR values)
c_{i,j,r}   for i=1..nN, j=1..nN, r=1..nR   (nN*nN rows of nR values)
```

---

## Future work

- Extend the model to support more than one agent per period (currently a
  hard assumption throughout `Subproblem`/`MasterProblem`/`RelaxedSubproblem`;
  see "Core assumptions" above).
- Handle more than one agent in the last period, via the manual
  reformulation described above, instead of assuming it away.
- Add multithreading — the current code is single-threaded.
- Study further pruning/decomposition strategies to improve performance.
- Tune (or make configurable) the fixed infeasibility-penalty constant used
  by `ga_heuristic.cpp`'s bounded-backtracking fallback, and consider
  restarting only the affected subtree on a backtrack instead of the whole
  sweep, if `RecourseEstimator::num_backtracks()` proves large in practice
  on real instances.

---

## License

This code accompanies a manuscript currently under peer review (see
"Problem overview" above for the citation). Licensed under **CC-BY**.

---

_Last edit: 15/09/2026 by Duarte Cambotas De Medeiros_

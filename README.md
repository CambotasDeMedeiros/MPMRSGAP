# MPMRSGAP: Nested Logic-Based Benders Decomposition

A C++/CPLEX implementation of a **Nested Logic-Based Benders Decomposition (LBBD)**
algorithm for the **Multi-Period Multi-Resource Stochastic Generalized Assignment
Problem (MPMRSGAP)**.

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
  resource type) — rather than a simple configuration change.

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

---

## License

This code accompanies a manuscript currently under peer review (see
"Problem overview" above for the citation). Licensed under **CC-BY**.

---

_Last edit: 08/09/2026 by Duarte Cambotas De Medeiros_

# GAP-U: Nested Logic-Based Benders Decomposition

A C++/CPLEX implementation of a **Nested Logic-Based Benders Decomposition (LBBD)**
algorithm for the **Multi-Period Multi-Resource Stochastic Generalized Assignment Problem (MPMRSGAP)**.

Jobs are assigned to agents up front, but each job only "materializes" (actually
needs to be done) with some probability, revealed period by period. If an
agent's realized workload exceeds its capacity, jobs already assigned to it can
be reassigned ("reallocated") to agents active in later periods, at a cost.
The algorithm decomposes the resulting multi-stage stochastic MIP into a
**master assignment problem** and a **scenario tree of recourse subproblems**,
connected by combinatorial Benders cuts.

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

---

## Algorithmic architecture

```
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
```

1. **`solve_mrgap`** (deterministic MRGAP, `mrgap.h/.cpp`) produces a fast,
   good starting assignment (every job treated as certain, every agent's own
   capacity enforced directly) and is handed to `MasterProblem` as a CPLEX MIP
   start, plus an initial LB.
2. **`MasterProblem`** (`master_problem.h/.cpp`) solves
   `max sum a_ir x_ir - theta_0`, subject to assignment constraints and the
   _last-period_ agent's capacity constraint, plus every Benders cut added so
   far. `theta_0` is a single recourse variable representing the whole
   scenario tree's expected reassignment cost.
3. **`RelaxedSubproblem`** (`relaxed_subproblem.h/.cpp`) is a cheap
   single-MIP relaxation of the entire scenario tree (aggregates every
   root-to-leaf path into one "all jobs materialize" model, reallocation
   allowed from any agent to any later-indexed agent). Its optimum is a valid
   _lower bound_ on the true recourse cost, so `f(x*) − Q̂(x*)` is a valid
   _upper bound_ on the true objective at `x*`. Used to prune obviously
   dominated or infeasible `x*` candidates **before** paying for a full tree
   solve.
4. **`ScenarioTree`** (`scenario_tree.h/.cpp`) builds, level by level (one
   level per period), the tree of job-materialization branches for a given
   master solution `x`, computing each branch's realized demand (`xi`),
   probability (`pi`), and cumulative path probability (`rho`).
5. **`Subproblem`** (`subproblem.h/.cpp`) is one node of that tree: given the
   single agent active at that level, decides which of its (materialized)
   jobs must be pushed to a later agent to respect capacity, given jobs
   already pushed in from ancestors (`inbound_jobs`). Persistent, incremental
   CPLEX model — cuts accumulate across resolves instead of rebuilding.
6. **`TreeSolver`** (`tree_solver.h/.cpp`) drives a **level-synchronized
   nested-Benders forward/backward sweep** over the whole tree: descend,
   solving newly-relevant nodes; ascend, tightening parents with optimality
   cuts derived from their children's solved objectives; repeat until the
   root level converges. It also implements early pruning (abort the sweep
   the moment partial level-0 bounds prove `x*` can't beat the master's
   current incumbent) and produces the true expected recourse cost `Q(x*)`.
7. Back in **`main.cpp`**, `Q(x*)` becomes an integer optimality cut on
   `theta_0` (or a no-good feasibility cut, if any subproblem was
   infeasible), the master is re-solved, and the loop repeats until
   `master.UB - master.LB ≤ gap_tolerance`.
8. **`solution_printer`** (`solution_printer.h/.cpp`) prints the final
   converged assignment, per-agent resource usage, every scenario's
   reassignment decisions, and the objective summary.

---

## File guide

| File                        | Purpose                                                                                                   |
| --------------------------- | --------------------------------------------------------------------------------------------------------- |
| `read_instance.h/.cpp`      | Parses a GAP-U instance file into `struct Instance`.                                                      |
| `constants.h`               | Global `EPS` (binary/zero rounding tolerance) and `gap_tolerance`.                                        |
| `cut_types.h`               | Shared cut term/sense/type/info structs for `MasterProblem` and `Subproblem`.                             |
| `mrgap.h/.cpp`              | Deterministic MRGAP solver used to build a fast MIP-start incumbent.                                      |
| `master_problem.h/.cpp`     | First-stage assignment MIP with dynamically-added Benders cuts.                                           |
| `relaxed_subproblem.h/.cpp` | Cheap aggregated "worst-case" recourse relaxation, used to prune candidate `x*` before a full tree sweep. |
| `scenario_tree.h/.cpp`      | Builds/expands the per-period tree of job-realization scenarios for a fixed `x`.                          |
| `subproblem.h/.cpp`         | One scenario-tree node's recourse MIP (reallocation decisions `w`, child `theta_t` estimates).            |
| `tree_solver.h/.cpp`        | Orchestrates all `Subproblem`s over a `ScenarioTree` via the forward/backward sweep; produces `Q(x*)`.    |
| `solution_printer.h/.cpp`   | One-shot pretty-printer for the final converged solution.                                                 |
| `main.cpp`                  | Outer Nested-LBBD loop tying everything together.                                                         |

---

## Building

This project requires **IBM ILOG CPLEX / Concert Technology** (`ilcplex/ilocplex.h`).

1. Install CPLEX and note its install path.
2. Link against `concert`, `ilocplex`, `cplex`, and the platform pthread
   library, with the corresponding include directories on your compiler's
   search path (e.g. via CMake `find_package` or manually pointing to
   `cplex/include`, `concert/include`, `cplex/lib/...`, `concert/lib/...`).
3. Compile all `.cpp` files in this project together (C++17 or later,
   for structured bindings and `std::filesystem`).

Example (adjust paths to your CPLEX installation):

```bash
g++ -std=c++17 -O2 \
    -I/opt/ibm/ILOG/CPLEX_Studio/cplex/include \
    -I/opt/ibm/ILOG/CPLEX_Studio/concert/include \
    *.cpp -o gap_u_solver \
    -L/opt/ibm/ILOG/CPLEX_Studio/cplex/lib/x86-64_linux/static_pic \
    -L/opt/ibm/ILOG/CPLEX_Studio/concert/lib/x86-64_linux/static_pic \
    -lilocplex -lconcert -lcplex -lm -lpthread -ldl
```

## Running

```bash
./gap_u_solver
```

`main.cpp` currently hardcodes the instance name:

```cpp
std::string instance_name = "mpmrsgap_01";
```

which is read from `instances/mpmrsgap_01.txt` (relative path, see
`read_instance.cpp`). Change this string to point at a different instance.
Set `export_models = true` in `main.cpp` to dump `.lp` files for the master
and every subproblem to `output/` each round, for debugging.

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

## Key design points

- **Incremental CPLEX models.** `MasterProblem`, `Subproblem`, and
  `TreeSolver` all build their CPLEX models once and add rows/variables
  incrementally (`model_.add(...)`, `setLinearCoef`, `setUB`/`setBounds`)
  rather than rebuilding from scratch, so CPLEX can warm-start each resolve.
  `RelaxedSubproblem` is the one exception: since its variable set depends on
  `x_solution`, it rebuilds from scratch on every `solve()` call.
- **Lazy recourse variables.** `theta_k` variables in `MasterProblem` (and
  `theta_t` in `Subproblem`) are created on demand the first time a cut
  references them.
- **Single aggregated recourse variable.** The master uses one `theta_0`
  for the whole tree's expected recourse cost — `TreeSolver` already
  aggregates the full tree into one number per `x*`, so finer-grained
  `theta_k`'s aren't needed.
- **One-agent-per-level assumption.** `Subproblem` assumes exactly one agent
  is active per period (`build()` throws otherwise); `RelaxedSubproblem`
  relaxes this by using **agent index** (not period) to decide eligible
  reallocation targets, under the assumption agents are pre-sorted by
  non-decreasing start period.
- **Early pruning at three levels:**
  1. `RelaxedSubproblem` prunes an `x*` before ever building its scenario tree.
  2. `TreeSolver`'s sweep aborts early once partial level-0 LB/UB bounds
     already prove `x*` can't beat the master's current incumbent.
  3. Infeasible subproblems trigger immediate no-good cuts on their parent
     rather than waiting for the whole sweep to finish.
- **Terminal vs. pending nodes.** The forward/backward sweep carefully
  distinguishes "infeasible" (terminal — only an ancestor's new decision can
  fix it) from "pending" (needs its children revisited), to avoid infinite
  non-progressing loops between levels.

## Known TODOs (from `main.cpp`)

- Fix `w` to zero when an agent's capacity is never violated in a subproblem.
- Skip solving a subproblem entirely when no agent's capacity is violated.
- Aggregate scenarios whose `gamma` realizations never violate capacity.
- Additional pruning conditions while exploring the tree.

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
   allowed from any agent to any valid period-based target). Its optimum is a valid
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
- **A hard capacity constraint on the last-period agent** (when there is
  exactly one) in `MasterProblem` guarantees the master never proposes
  an `x*` that is infeasible by construction for that agent.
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

## Complexity

### Notation

| Symbol           | Meaning                                                                                 |
| ---------------- | --------------------------------------------------------------------------------------- |
| `nN, nR, nH, nT` | agents, jobs, resource types, periods                                                   |
| `m_l`            | jobs revealed at level `l` (`sum_l m_l = nR`); `m_max = max_l m_l ≤ nR`                 |
| `N_tree`         | nodes in a fully expanded scenario tree for one `x`                                     |
| `T_MIP(v)`       | worst-case time of one branch-and-bound solve of a MIP with `v` binaries, i.e. `2^O(v)` |
| `I, R, G, P`     | SA iterations, heuristic outer rounds, GA generations, GA population size               |
| `B`              | `ga_max_total_backtracks`                                                               |

Every complexity below is a **worst-case bound**. All three pipelines are
NP-hard at their core and CPLEX/GA behaviour on real instances is usually far
below these bounds. Multithreading (`worker_threads`, `master_threads`) divides
wall-clock time by at most the thread count and does not change any big-O term.

### Scenario tree (shared by NLBBD and the heuristic)

Jobs are revealed per level and every job belongs to exactly one agent, so a
fully expanded tree has `prod_l 2^{m_l} = 2^nR` leaves, and

- `N_tree = O(nT · 2^nR)` nodes (empty levels still add a trivial branch);
- building it costs `O(nT · 2^nR · nR · nH)` (one `xi` vector per node);
- `per_scenario_solutions()` stores one dense `nN × nN × nR` tensor per leaf,
  i.e. `O(2^nR · nN² · nR)` memory.

`aggregate_trivial_paths` collapses provably trivial subtrees. This reduces `N_tree`
on typical instances but not the worst case.

### Model sizes

| Model                     | Binary variables                                                            | Constraints                                                       |
| ------------------------- | --------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| `MasterProblem`           | `O(nN · nR)`                                                                | `O(nR + nH)` base rows, plus one dense `O(nN · nR)` cut per round |
| `RelaxedSubproblem`       | `O(nN · nR)` (`w[i][j][r]` only for `r` owned by `i`, `j` with `t_j ≥ t_i`) | `O(nR + nN · nH)` rows, rebuilt in `O(nN · nR · nH)` per call     |
| `Subproblem` at level `l` | `O(m_l · nN)`, plus `2^{m_{l+1}}` continuous `theta_t`                      | `O(nN · nH)` rows, plus cuts                                      |
| `DeterministicEquivalent` | `O(nN · nR + 2^nR · nN² · nR)`                                              | see the DE section                                                |

### 1. Nested Logic-Based Benders Decomposition (NLBBD)

Each master iteration (a tree round or a pruning round) adds a no-good or
optimality cut that removes at least one assignment `x`. The number of
iterations is therefore at most the number of assignments,
`O(nN^nR) = 2^O(nR · log nN)`.

Per iteration:

| Step                                      | Cost                                         |
| ----------------------------------------- | -------------------------------------------- |
| Master solve                              | `T_M = T_MIP(nN · nR)`                       |
| Group pre-check (multi-agent last period) | `O(nN · nR · nH)`                            |
| `RelaxedSubproblem` (pruning)             | `O(nN · nR · nH) + T_MIP(nN · nR)` per solve |
| Tree construction                         | `O(nT · 2^nR · nR · nH)`                     |
| Tree sweep                                | `O(N_tree · σ · T_SP)`                       |

Here `T_SP = T_MIP(m_max · nN)` is one node solve, and `σ` is the number of
forward/backward visits of a node. Every visit adds a cut that removes at
least one `w*`, so `σ ≤ nN^{m_max}` per inbound state, which is itself
`2^O(nR · log nN)`.

Putting it together:

T_NLBBD = O( nN^nR · [ T_M + T_relaxed + nT · 2^nR · σ · T_SP ] )
= 2^O(nN · nR)

- For fixed `nN` this is `2^O(nR)`: single-exponential in the number of jobs.
- The exact, solver-independent term is `2^nR`, the tree size.
  `aggregate_trivial_paths`, the trivial/degenerate `Subproblem` fast paths
  and the pruning gates reduce the constants and typical size, not the bound.

### 2. Deterministic Equivalent (DE)

The DE enumerates the full sample space `{0,1}^nR` explicitly.

| Component                      | Count                                                                              |
| ------------------------------ | ---------------------------------------------------------------------------------- |
| Scenarios                      | `2^nR`                                                                             |
| Binary variables               | `O(nN · nR + 2^nR · nN² · nR)` (`w[s][i][j][r]` for all `r`, as `x` is a variable) |
| Eligibility constraints        | `O(2^nR · nN · nR)`                                                                |
| Capacity constraints           | `O(2^nR · nN · nH)`, each with `O(nN · nR)` terms                                  |
| Non-anticipativity constraints | `O(2^nR · nN² · nR²)`, with `O(nN)` terms each                                     |

- Model size and build time: `Θ(2^nR · nN³ · nR²)` nonzeros in the worst case.
- Solve time: a single MIP with `v = O(2^nR · nN² · nR)` binaries,
  so worst-case branch-and-bound is `T_MIP(v) = 2^O(2^nR · nN² · nR)`.
  This is **doubly exponential in `nR`** in the naive bound.
- Memory: `Ω(2^nR)` before CPLEX allocates anything, which is why
  `run_deterministic_equivalent` refuses `nR > 20`. It is a validation tool
  only.

### 3. Heuristic (MRGAP-GA + SA + GA recourse)

Let `n_l` be the number of materialized jobs at a node (`≤ m_l`) and
`m_loc ≤ nN` the number of candidate slots in its local GA. One GA
individual costs `C_ind = O(n_l² · nH + n_l · m_loc · nH)` per
repair/local-search pass (shift is `O(n·m·k)`, swap is `O(n²·k)`). With the
default constants (`max_m`, `max_k`, local-search passes) treated as
constants, one local GA run costs `C_GA = O(G · P · C_ind)`.

| Stage                                                                    | Cost                                                                    |
| ------------------------------------------------------------------------ | ----------------------------------------------------------------------- |
| Initial incumbent (`solve_mrgap_ga`, whole instance, `n = nR`, `m = nN`) | `O(G₀ · P₀ · (nR² · nH + nR · nN · nH))`                                |
| SA (per round)                                                           | `O(I · (nN · nR + T_relaxed))`; a cache hit costs `O(nR)` (hash lookup) |
| GA recourse estimate of one `x`                                          | `O(B · N_tree · C_GA)` worst case                                       |
| Outer loop                                                               | `R ≤ max_outer_rounds` rounds, at most one recourse evaluation each     |

`B` is the number of restarts of the forward sweep, one per backtrack event.
Each restart re-solves only the culprit's descendants; with no backtracking the
cost is `O(N_tree · C_GA)`. `T_relaxed = T_MIP(nN · nR)` is a small MIP but
still exponential in the worst case.

T_heur = O( T_MRGAP-GA

- R · [ I · (nN · nR + T_relaxed)
- B · nT · 2^nR · C_GA ] )

* The heuristic removes the outer Benders loop (`nN^nR` rounds) and every
  per-node MIP, but **not** the `2^nR` scenario tree, which the GA still
  walks node by node. It is therefore still exponential in `nR` unless
  `aggregate_trivial_paths` collapses most of the tree.
* Everything else is polynomial: for fixed `R, I, G, P, B` and the tree size
  `N_tree`, the cost is `O(N_tree · poly(nN, nR, nH))` plus the `I · T_relaxed`
  term coming from the SA's relaxed MIPs.
* The recourse cache holds at most `R` entries of size `O(nR)`, so
  its memory cost is `O(R · nR)`.

### Summary

| Method    | Time (worst case)                                        | Dominant driver                                       |
| --------- | -------------------------------------------------------- | ----------------------------------------------------- |
| NLBBD     | `2^O(nN · nR)` (`2^O(nR)` for fixed `nN`)                | `nN^nR` Benders rounds × `2^nR`-node tree × node MIPs |
| DE        | `2^O(2^nR · nN² · nR)` solve; `Θ(2^nR · nN³ · nR²)` size | explicit `2^nR` scenarios + non-anticipativity        |
| Heuristic | `O(R · (I · T_relaxed + B · nT · 2^nR · C_GA))`          | `2^nR` tree walked by the GA; no outer Benders loop   |

---

## Heuristic pipeline

Alongside the exact Nested-LBBD solver above, the project includes an
optional, fully CPLEX-free heuristic pipeline (`run_heuristic`, entry point
in `heuristic_runner.h/.cpp`) for larger instances where an exact solve is
too slow, or as a fast source of a good starting incumbent. It reuses the
same two ingredients the exact algorithm uses to evaluate one candidate
`x*` — a first-stage revenue term and a recourse-cost estimate — just
computed by metaheuristics instead of CPLEX:

- **Initial incumbent (`ga_mrgap.h/.cpp`):** solves the same deterministic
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

Unlike the exact pipeline -- where `TreeSolver` solves the whole scenario
tree as one connected system of MIPs and an infeasible child immediately
produces a no-good cut on its _parent_ -- `RecourseEstimator` solves each
node's local reallocation problem independently, forward-only. A node
found structurally infeasible (over capacity, with no job of its own left
to shed and/or nowhere to push to) is frequently just a symptom of _which
upstream node pushed what inbound_, not proof that no non-anticipative
policy exists for this `x`. `RecourseEstimator::solve()` therefore uses
**node-level solution memory with bounded backtracking** instead of
failing the moment one node is infeasible:

1. Each node's GA run keeps a ranked `CandidatePool` of distinct
   candidate assignments (up to `ga_max_backtrack_attempts_per_node`,
   default 5), not just the single best one.
2. When node `n` is infeasible, `find_culprit()` walks `n`'s ancestors to
   the nearest one whose _currently active_ decision pushed a job into
   `n`'s agent. If none exists (level 0, or `n`'s own realized demand
   alone is over capacity), the whole `x` is reported infeasible
   (`-infinity`).
3. The culprit's active candidate is penalized (`kNodePenaltyFactor` =
   1e6, remembered in `penalties_`), the pool is re-ranked so the next
   best distinct candidate becomes active, the pools of the culprit's
   descendants are discarded (their inbound may have changed), and the
   forward sweep restarts. Nodes not descended from the culprit reuse
   their pools with no new GA call.
4. Once `ga_max_backtrack_attempts_per_node` candidates at one node have
   been tried, that node's pool is regenerated by a fresh GA run;
   existing penalties are re-applied, so blamed assignments stay demoted.
5. `ga_max_total_backtracks` (default 50) caps total backtrack events per
   `solve()` call; exceeding it reports `x` infeasible (`-infinity`).

A penalty is a demotion, not an exclusion: if a penalized candidate ends
up chosen anyway, its large cost flows into the returned total.

After `solve()`, `num_ga_solves()`, `num_backtracks()`,
`num_penalized_solutions()` and `accrued_penalty()` expose how often this
mechanism fired -- frequent triggering suggests SA is proposing `x`'s
close to infeasible, which may be worth discouraging earlier in
`sa_heuristic.cpp`.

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

#### Heuristic pipeline (optional, CPLEX-light alternative — see "Heuristic pipeline" section above)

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
    run_nested_lbbd(name, time_limit_seconds, active_pruning_condition, active_warm_start, export_models);
}
```

Each name is read from `instances/<name>.txt` (relative path, see
`read_instance.cpp`) — edit `instance_names` to change which instances are
run.

### Configuration options (top of `main.cpp`)

| Option                     | Default | Effect                                                                                                                                                                                              |
| -------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `time_limit_seconds`       | `0.0`   | Wall-clock budget for the entire Nested-LBBD loop, per instance. `<= 0.0` means unlimited. This is a coarse, loop-boundary check (see `solver_runner.h`) rather than a hard per-solve CPLEX cutoff. |
| `active_pruning_condition` | `true`  | Activates the relaxed_subproblem loop                                                                                                                                                               |
| `active_warm_start`        | `true`  | Activates the MRGAP solution as the initial LB of the problem                                                                                                                                       |
| `export_models`            | `false` | Dumps every master/relaxed-subproblem/subproblem model built during the run to `.lp` files in `output/` each round, for debugging.                                                                  |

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

_Last edit: 24/09/2026 by Duarte Cambotas De Medeiros_

# Classic (2-stage) LBBD benchmark

This adds a "classic" Logic-Based Benders Decomposition counterpart to the
existing Nested LBBD (NLBBD), for benchmarking one against the other on the
same instances.

## The one algorithmic difference

**NLBBD** (`subproblem.h` / `tree_solver.h`) decomposes the recourse
recursively, one period at a time: every scenario-tree node gets its own
small CPLEX model, and adjacent levels are tied together by Benders cuts in
a level-synchronized forward/backward sweep.

**Classic LBBD** decomposes only _once_ — master vs. recourse — but the
recourse naturally splits into one independent subtree per **level-0
branch** (period 1's own job-materialization realization), since these
subtrees share nothing once `x` is fixed. So each level-0 branch's _entire_
remaining scenario subtree (periods 2..nT, fully enumerated) is solved as
**one monolithic MIP** — no further Benders nesting inside it. This is
exactly "collapsing the tree into the nodes in the first level."

Concretely: instead of a Subproblem per scenario-tree node tied together by
cuts, `LevelZeroSubproblem` puts every node of one branch's subtree into a
single CPLEX model, with real (not exogenous/fixed) linear terms connecting
an ancestor node's outbound `w` to a descendant node's inbound capacity.
Solving that one MIP gives the _exact_ recourse cost of the whole branch in
one shot.

## New files

| File                                 | Purpose                                                                                                                                                                                                                                                                                                                                  |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `classic_lbbd_subproblem.h/.cpp`     | `LevelZeroSubproblem`: the monolithic per-branch MIP.                                                                                                                                                                                                                                                                                    |
| `classic_lbbd_solver.h/.cpp`         | `ClassicLBBDSolver`: solves every level-0 branch in parallel (`parallel_for`/`worker_threads`, same as `TreeSolver`), sums their costs into `Q(x*)`.                                                                                                                                                                                     |
| `classic_lbbd_runner.h/.cpp`         | `run_classic_lbbd(...)`: the outer Benders loop — same signature, same MRGAP warm start, same `RelaxedSubproblem` pruning loop, same last-period-group pre-check, same feasibility/multicut-optimality cut conventions as `run_nested_lbbd`. Only the recourse-evaluation step is swapped (`ClassicLBBDSolver` instead of `TreeSolver`). |
| `classic_lbbd_results_export.h/.cpp` | Writes `output/<instance>_classic_lbbd.json` (same shape as `results_export.h`'s output, minus the per-scenario `scenarios` block — see the header comment for why).                                                                                                                                                                     |

## What's parity, what's deliberately different

Kept identical to NLBBD, by design, for a fair comparison:

- Same `MasterProblem` class, same MRGAP warm start (`solve_mrgap`), same
  `RelaxedSubproblem` pruning loop before ever paying for a real recourse
  evaluation, same last-period multi-agent group structural pre-check.
- Same cut types: no-good feasibility cuts, and one optimality cut per
  level-0 branch (multicut) plus one aggregate cut, exactly mirroring
  `solver_runner.cpp`'s own multicut section.
- Same multithreading philosophy: independent work items (level-0 branches
  here, tree-level nodes in NLBBD) solved via `parallel_for`/`worker_threads`;
  each individual CPLEX model uses `n_threads == 1` internally.
- Same time-limit checkpoints and `<= 0.0` = unlimited convention.
- Optional trivial-subtree aggregation (`set_aggregate_trivial_paths`,
  on by default), using the identical "trivial_prefix / suffix_safe"
  argument already used in `TreeSolver` and `ga_recourse::RecourseEstimator`.

Deliberately different (and unavoidable, given the algorithm):

- Each `LevelZeroSubproblem` is exponential in the _remaining_ jobs (periods
  after the branch's own period), same as `DeterministicEquivalent` is
  exponential in _all_ jobs — so classic LBBD is expected to scale far worse
  than NLBBD on non-trivial instances. That's the point of the benchmark.
- No per-scenario `w` reassignment report in the JSON output (see
  `classic_lbbd_results_export.h`'s header comment) — only the summary
  (objective/LB/UB/gap/time) and the winning assignment `x`.

## Wiring it in

`main.cpp` has been updated with a `run_classic_lbbd_benchmark` flag (on by
default) that calls `run_classic_lbbd(...)` right after `run_nested_lbbd(...)`
for each instance, with the exact same `time_limit_seconds` /
`active_pruning_condition` / `active_warm_start` / `export_models` values.
Turn it off (or lower `time_limit_seconds_classic_lbbd`) for instances where
the exponential blow-up per branch makes it impractical.

Drop the eight new files into your `include/` and `src/` folders (headers vs.
`.cpp`s, matching the existing project layout) and add the two new `.cpp`
files to your build.

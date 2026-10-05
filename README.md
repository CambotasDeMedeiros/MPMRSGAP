# MPMRSGAP Solver Suite

C++17 code base for the **Multi-Period Multi-Resource Stochastic Generalized Assignment Problem (MPMRSGAP)**. It contains the main exact algorithm (**Nested Logic-Based Benders Decomposition, NLBBD**), several comparison methods (Classic LBBD, Deterministic Equivalent, a GA/SA heuristic, Sample Average Approximation) and benchmark bounds (Wait-and-See, Expected Value / EEV). Exact models are built with **IBM ILOG CPLEX (Concert Technology)**; the heuristic pipeline is CPLEX-free.

---

## Table of contents

1. [Problem description](#1-problem-description)
2. [Implemented methods](#2-implemented-methods)
3. [Project layout](#3-project-layout)
4. [Core concepts](#4-core-concepts)
5. [Requirements and build](#5-requirements-and-build)
6. [Instance file format](#6-instance-file-format)
7. [Running the solvers](#7-running-the-solvers)
8. [Configuration and threading](#8-configuration-and-threading)
9. [Output files](#9-output-files)
10. [Complexity and practical limits](#10-complexity-and-practical-limits)
11. [Known caveats](#11-known-caveats)

---

## 1. Problem description

A set of **jobs** `R` must each be assigned to exactly one **agent** `i` (first-stage decision `x_ir`). Agents become active in **periods** `t_i` (1..nT). Each job materializes independently with probability `p_r`. Materialized jobs consume resources (`q[i][h][r]`) at their owning agent, whose capacities `Q[i][h]` may be exceeded; the excess is resolved by **recourse**: a job owned by agent `i` can be reassigned to another agent `j` with `t_j >= t_i` at cost `c[i][j][r]` (decision `w_ijr`).

Maximization problem:

```
max   sum_ir a_ir x_ir  -  Q(x)
s.t.  sum_i x_ir = 1                          for all r
      sum_r q_i^h_r x_ir <= Q_i^h             only for the last-period agent,
                                              and only if EXACTLY ONE agent has t_i = nT
      x_ir in {0,1}
```

where `Q(x)` is the expected minimum reallocation cost over all scenarios `gamma in {0,1}^nR`.

**Reassignment eligibility is period-based** (never index-based):

- a job owned by `i` can go to any *other* agent `j` with `t_j >= t_i`;
- same-period peers can trade **bidirectionally**; agents in strictly later periods are **one-directional** targets;
- a job that is already an inbound reassignment is never reassigned a second time.

**Non-anticipativity:** an agent decides using only information revealed up to its own period (its own jobs plus jobs of agents with `t <= t_i`, since a whole level is revealed jointly). Because *which* jobs are revealed when depends on `x`, the information structure is endogenous; this is why `x` is fixed first and the scenario tree is built afterwards.

> Instances **must list agents in non-decreasing order of starting period `t_i`.**

---

## 2. Implemented methods

| Method | Entry point | Exact? | Notes |
|---|---|---|---|
| **Nested LBBD** | `run_nested_lbbd` (`nlbbd_runner.h`) | Yes | Main algorithm. Master + per-node subproblems tied by nested Benders cuts (`TreeSolver`). |
| **Classic LBBD** | `run_classic_lbbd` (`lbbd_runner.h`) | Yes | 2-stage: each level-0 branch's whole subtree is one monolithic MIP (`LevelZeroSubproblem`), solved in parallel. |
| **Deterministic Equivalent** | `run_deterministic_equivalent` (`de_runner.h`) | Yes | Extensive form with explicit non-anticipativity; validation only (`nR <= 20`). |
| **SA + GA heuristic** | `run_heuristic` (`sa_ga_runner.h`) | No | Simulated annealing over `x` with a GA-based recourse proxy; GA evaluates true recourse per outer round. CPLEX-free. |
| **SAA** | `run_SAA` (`saa_runner.h`) | No | Benders-style loop where `Q(x)` is estimated by a joint MIP over sampled scenarios (with non-anticipativity). |
| **MRGAP** | `run_mrgap` (`mrgap_runner.h`) | Yes (deterministic) | Feasibility check / warm start: every job certain, every agent's capacity hard. |
| **Wait-and-See (WS)** | `run_wait_and_see` (`ws_runner.h`) | Yes | **Upper** bound on SP (`x` and `w` chosen knowing `gamma`). |
| **Expected Value / EEV** | `run_expected_value_problem` (`ev_runner.h`) | Yes | EV gives `x_bar`; EEV evaluates it exactly in the real problem, a **lower** bound on SP. |

Valid chain (maximization): **`EEV <= SP <= WS`**. EV itself is *not* a bound.

### Nested LBBD outer loop (`nlbbd_runner.cpp`)

1. (Optional warm start) Solve deterministic MRGAP, pass as MIP start, set `LB = f(x_mrgap)`.
2. Solve the master problem; update `UB = min(UB, master objective)`.
3. For multi-agent last periods, run a cheap group-level structural-infeasibility pre-check.
4. (Optional pruning) Solve `RelaxedSubproblem` (the "all jobs materialize" scenario, probability-weighted). If infeasible or `f(x) - Q_hat <= LB`, add a no-good cut and re-solve the master.
5. Build the `ScenarioTree`, run `TreeSolver` (level-synchronized forward/backward nested Benders sweep, with early LB-based pruning).
6. Infeasible/pruned `x` gets a no-good cut; otherwise update `LB = f(x) - Q(x)` and add one multicut optimality cut per level-0 branch.
7. Stop when `UB - LB <= gap_tolerance`, the master runs out of candidates, or the time limit is hit.

---

## 3. Project layout

Headers are included as `"../include/<name>.h"`, so the intended layout is `include/` (headers) and `src/` (sources), with `instances/` and `output/` in the working directory.

### Data and model

| File | Purpose |
|---|---|
| `read_instance.{h,cpp}` | `Instance` struct and file reader. |
| `constants.h` | `EPS`, `gap_tolerance`, `cplex_mip_gap`, thread settings, stats switch. |
| `cut_types.h` | Cut term / sense / metadata types for master and subproblem cuts. |

### Exact decomposition

| File | Purpose |
|---|---|
| `master_problem.{h,cpp}` | Persistent CPLEX master (`x`, lazily created `theta_k`, no-good and optimality cuts, objective-bound constraint, MIP start). |
| `mrgap.{h,cpp}` | Exact deterministic MRGAP (warm start). |
| `relaxed_subproblem.{h,cpp}` | Single "everything materializes" MIP; used for pruning. Rebuilt from scratch each solve. |
| `scenario_tree.{h,cpp}` | Level-by-level scenario tree (`gamma`, `pi`, `rho`, `xi`), gamma-descending branch order. |
| `subproblem.{h,cpp}` | Per-node persistent subproblem with `theta_t` per child, inbound updated incrementally. |
| `tree_solver.{h,cpp}` | Nested-Benders sweep over the tree, parallel within a level, trivial-path aggregation, early pruning. |
| `classic_lbbd_subproblem.{h,cpp}` | Monolithic MIP for one level-0 branch's subtree. |
| `classic_lbbd_solver.{h,cpp}` | Solves all level-0 branches in parallel; returns `Q(x)` and per-branch values. |
| `deterministic_equivalent.{h,cpp}` | Extensive-form MIP over all `2^nR` scenarios. |
| `nlbbd_runner.{h,cpp}`, `lbbd_runner.{h,cpp}`, `de_runner.{h,cpp}`, `mrgap_runner.{h,cpp}` | Pipelines: read instance, solve, export. |

### Heuristics and sampling

| File | Purpose |
|---|---|
| `ga_heuristic.{h,cpp}` | `ga_recourse`: population GA (semi-greedy + random construction, tournament, uniform crossover, shift/swap local search, grow-then-shrink cycles) and `RecourseEstimator`, a forward non-anticipative per-node estimator of `Q(x)` with candidate pools and bounded backtracking. |
| `ga_scenario.{h,cpp}` | GA solve of one full-information scenario for fixed `x` and `gamma`. |
| `ga_mrgap.{h,cpp}` | GA version of the MRGAP warm start. |
| `sa_heuristic.{h,cpp}` | Simulated annealing over `owner_of[]` with auto-calibrated temperature, swap moves and a recourse cache. |
| `saa_proxy.h` | Cached GA-based sample-average estimate of `Q(x)` used inside SA. |
| `saa_recourse.{h,cpp}` | Joint SAA MIP with non-anticipativity for a fixed `x`. |
| `sa_ga_runner.{h,cpp}` | Alternates SA (cheap proxy) and GA (true recourse) rounds. |
| `saa_runner.{h,cpp}` | Benders-style SAA loop. |
| `parallel_for.h` | Dependency-free `parallel_for` on `std::thread`. |

### Benchmarks

| File | Purpose |
|---|---|
| `ws_runner.{h,cpp}` | Wait-and-See (enumerates `2^nR` scenarios). |
| `ev_runner.{h,cpp}` | Expected-value problem and exact EEV evaluation. |

### Output and diagnostics

| File | Purpose |
|---|---|
| `results_export.{h,cpp}` | `RunResult` and NLBBD JSON export. |
| `classic_lbbd_results_export.{h,cpp}`, `deterministic_equivalent_results_export.{h,cpp}`, `sa_ga_results_export.{h,cpp}`, `saa_results_export.{h,cpp}`, `ws_results_export.{h,cpp}`, `ev_results_export.{h,cpp}` | One exporter per pipeline. |
| `decomposition_stats.h`, `decomposition_stats_export.h` | Optional effort statistics (counts, wall/CPU time per phase and level). |
| `solution_printer.{h,cpp}` | Console printer for a final solution. |
| `main.cpp` | Driver (see [Running](#7-running-the-solvers)). |

---

## 4. Core concepts

**Scenario tree.** Level `ell` groups agents with `t_i = ell`; the jobs revealed there are those assigned to them by `x`. Every joint realization of a level's jobs is a branch (`2^m` per parent). `pi` is the branch probability, `rho` the probability of all earlier levels, and `xi[i][h]` the realized demand of agent `i`. Branch `s = 1` of a level is "everything materializes".

**Objective scaling.** A subproblem's objective is `rho_node * (recourse cost from this node onward)`, so level-0 objectives simply sum to `Q(x)`.

**Trivial-path aggregation.** A node is the root of a zero-cost subtree if it and all its ancestors fit capacity under their own realization *and* every deeper level fits under its worst case (all jobs materialize). Such subtrees are never expanded; their probability mass counts as zero recourse. Enabled by default in the NLBBD, Classic LBBD and GA estimators.

**Cuts.**
- *No-good cut:* `sum_{S1} x_ir <= n1 - 1` (simplified using the assignment constraint).
- *Optimality cut:* `theta_k - (Q+EPS) * sum_{S1} x_ir >= Q - (Q+EPS) * n1`, binding only at the `x*` it was derived from. The master uses multicut, with `k` equal to the level-0 branch position within the round.
- Subproblems use analogous cuts over their own `w` variables, with variable reduction in `relevant_cut_variables`.

**Last-period handling.** The hard master capacity constraint is only added when exactly one agent has `t_i = nT`. With several last-period agents they can trade among themselves, so only a sound per-resource group pre-check is applied.

**Heuristic pipeline.** SA optimizes `f(x) - Q_hat(x)` where `Q_hat = max(SAA proxy, relaxed bound)`, both GA-based. Each outer round, SA's best and elite assignments are re-evaluated with the per-node, non-anticipative `RecourseEstimator`; exact values go into a shared cache that overrides the proxy in later rounds. GA results are heuristic (upper bounds on each node/scenario optimum), so nothing here is a proof of optimality.

---

## 5. Requirements and build

- C++17 compiler (uses `<filesystem>`, `std::optional`, structured bindings); tested conventions for MSVC and GCC/Clang.
- **IBM ILOG CPLEX** with Concert (`ilcplex/ilocplex.h`). Link the CPLEX, Concert and system libraries as per your CPLEX installation.
- A threading library (`-pthread` on Linux).
- Only the heuristic path (`sa_ga_runner`, `ga_*`, `sa_heuristic`, `saa_proxy`) is CPLEX-free; the rest of the files require CPLEX.

Example (Linux, adapt paths and CPLEX version):

```bash
CPLEX=/opt/ibm/ILOG/CPLEX_Studio
g++ -std=c++17 -O2 -DIL_STD -pthread src/*.cpp \
    -I$CPLEX/cplex/include -I$CPLEX/concert/include \
    -L$CPLEX/cplex/lib/x86-64_linux/static_pic -L$CPLEX/concert/lib/x86-64_linux/static_pic \
    -lilocplex -lconcert -lcplex -lm -ldl -o mpmrsgap
```

Run from a directory containing `instances/`; `output/` is created automatically.

---

## 6. Instance file format

`instances/<name>.txt`, a flat whitespace-separated token stream (like Beasley's OR-Library GAP files):

```
nN nR nH nT
t_1 ... t_nN                       # starting period of each agent (non-decreasing)
p_1 ... p_nR                       # materialization probability of each job
a_{i,r}      nN rows of nR values  # revenue
Q_{i,h}      nN rows of nH values  # capacity
q_{i,r}^h    nN*nH rows of nR      # consumption, stored as q[agent][resource][job]
c_{i,j,r}    nN*nN rows of nR      # reassignment cost, c[from][to][job]
```

In-memory layout: `inst.q[i][h][r]`, `inst.c[i][j][r]`.

---

## 7. Running the solvers

Each runner reads `instances/<instance_name>.txt`, solves, writes JSON to `output/` and optionally returns a result struct:

```cpp
run_mrgap("inst");                                         // feasibility check
run_nested_lbbd("inst", time_limit, pruning, warm_start, export_models);
run_classic_lbbd("inst", time_limit, pruning, warm_start, export_models);
run_deterministic_equivalent("inst", time_limit);
run_heuristic("inst", HeuristicRunnerParams(), time_limit);
run_SAA("inst", time_limit, number_scenarios);
run_wait_and_see("inst", per_scenario_time_limit);
run_expected_value_problem("inst", time_limit);
```

Time limits are in wall-clock seconds; `<= 0` means unlimited. For exact LBBD runs the limit is checked at loop boundaries, not inside a single CPLEX solve (Classic LBBD forwards the remaining time to CPLEX).

**`main.cpp`.** The driver is organised in five experiment phases over instance families `<prefix><1..5>`:

| Phase | Content |
|---|---|
| 0 | MRGAP feasibility check |
| 1 | LBBD and NLBBD in all four pruning/warm-start configurations (`-P/-NP`, `-WS/-CS`) |
| 2 | DE, LBBD-P-WS, NLBBD-P-WS, Heuristic, SAA, WS, EV |
| 3 | LBBD-P-WS, NLBBD-P-WS, Heuristic, SAA |
| 4 | NLBBD-P-WS only |

In the provided snapshot the whole of `main.cpp` is commented out; uncomment it (and set `phase` and `instance_types`) to use it.

---

## 8. Configuration and threading

Set in `constants.h` / `main.cpp`:

| Setting | Meaning |
|---|---|
| `EPS = 1e-6` | Zero / integrality threshold. |
| `gap_tolerance = 1e-6` | Outer convergence and pruning tolerance. |
| `cplex_mip_gap = 1e-9` | CPLEX MIP gap (kept well below `gap_tolerance`). |
| `worker_threads` | Outer parallelism: tree level nodes (`TreeSolver`), Classic LBBD branches, per-node GAs, SAA proxy scenarios. |
| `n_threads` | CPLEX threads per subproblem. **Keep at 1** when `worker_threads > 1`. |
| `master_threads` | CPLEX threads for master / DE / SAA / WS / EV models. |
| `collect_decomposition_stats` | Enables `stats_*.json` output. |

`main.cpp` sets `requested_threads` (0 = auto: `SLURM_CPUS_PER_TASK` if set, otherwise hardware concurrency). The tree solver and the GA estimator give the same result for any thread count (grouped work and per-node seeded RNGs).

Heuristic parameters live in `HeuristicRunnerParams` (SA schedule, GA sizes, number of SAA scenarios, `max_outer_rounds`, optional `global_seed` for full reproducibility).

---

## 9. Output files

All files go to `output/`; each pipeline has its own name so they never overwrite each other.

| File | Source |
|---|---|
| `<inst>_nlbbd_<solver_name>.json` | Nested LBBD (`solver_name` like `nlbbd-p-ws`) |
| `<inst>_classic_<solver_name>.json` | Classic LBBD (no per-scenario block) |
| `<inst>_deterministic_equivalent.json` | Deterministic equivalent |
| `<inst>_heuristic.json` | SA + GA heuristic |
| `<inst>_wait_and_see.json` | Wait-and-See (per-scenario `x` and `w`) |
| `<inst>_expected_value.json` | EV and EEV |
| `<inst>_saa.json` | SAA (writer currently disabled in `run_SAA`) |
| `stats_<inst>_nlbbd_<config>.json`, `stats_<inst>_lbbd_<config>.json` | Effort statistics (`<config>` e.g. `p-ws`) |
| `*.lp` | CPLEX models when `export_models` is true |

Typical JSON content: instance name, `agent_period`, a summary block (feasible, objective, time, iterations, LB/UB/gap), the MRGAP block, the assignment as `{job, agent}` pairs, and per-scenario `probability`, `gamma` and `reassignments` (`{job, from, to, type: "peer" | "forward"}`). A downstream script is expected to aggregate these into reports.

---

## 10. Complexity and practical limits

- Scenario trees grow as `2^(number of assigned jobs)`; `expand_level` warns above 20 jobs per level.
- Deterministic Equivalent and Wait-and-See refuse `nR > 20`; DE also has `O(nR * 2^nR * nN^2 * nR)` non-anticipativity rows.
- Classic LBBD per-branch MIP size grows exponentially with the remaining jobs.
- The GA heuristic gives no feasibility proof: a "no feasible solution" result from GA is not infeasibility proof, and retries only reduce that risk.

---

## 11. Known caveats

Observations from reading the code; worth checking before relying on the affected parts:

- `main.cpp` is fully commented out (no active `main`).
- `saa_results_export.h` declares `write_saa_results_json(instance, name, const SAAResults&, dir)`, while `saa_results_export.cpp` defines an overload taking `(RunResult, SAAResults)`; the call in `run_SAA` is commented out, so SAA JSON export is currently inactive.
- Header/comment mismatches: some headers refer to old file names (e.g. `solver_runner.h`, `heuristic_runner.h`, `mrgap_ga.h`, `other_runners.h`); the NLBBD header says output goes to `<name>.json` while the code writes `<name>_nlbbd_<solver_name>.json`; `de_runner.h` says `_de.json` while the exporter writes `_deterministic_equivalent.json`.
- `ExpectedValueProblem` documents `w` as continuous in `[0,1]` but declares it with `IloBoolVar`.
- `scenario_tree.cpp` contains a stray `.` after the first `#include` line.
- `deterministic_equivalent.h` declares a second `run_deterministic_equivalent(name, time, export_flag)` overload that coexists with the one in `de_runner.h`; make sure only one translation unit's version is linked/called as intended.
- The upper-bound pruning in `TreeSolver::solve` (`PrunedByUB`) is commented out; only LB-based early pruning is active.
- In `run_heuristic`, `result.objective_value` is initialised from the MRGAP revenue, so the heuristic only reports assignments whose true objective beats the MRGAP start.
- `SAHeuristic` and `RecourseEstimator` rely on `ga_recourse::solve()` defaults for parameters not passed through (e.g. `solve_mrgap_ga` only forwards population size, generations and mutation rate).

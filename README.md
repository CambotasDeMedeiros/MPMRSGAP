# MPMRSGAP: Nested Logic-Based Benders Decomposition

A C++/CPLEX implementation of a **Nested Logic-Based Benders Decomposition (NLBBD)** 
algorithm (using the Fast Forward heuristic) for the **Multi-Period Multi-Resource 
Stochastic Generalized Assignment Problem (MPMRSGAP)**.

## Overview

This project provides an exact optimization solver for complex multi-stage stochastic 
combinatorial assignment problems. It includes:

- **Nested Logic-Based Benders Decomposition (NLBBD)**: An exact algorithm that 
  decomposes the stochastic problem into a master assignment problem and a scenario 
  tree of recourse subproblems.
- **Classic Logic-Based Benders Decomposition (LBBD)**: A 2-stage variant for comparison.
- **Deterministic Equivalent (DE)**: A monolithic MIP solving the full stochastic problem.
- **Heuristic Solver**: A hybrid approach using **Simulated Annealing** for the master 
  problem and a **Genetic Algorithm** for subproblems, applying the same branching 
  strategy as NLBBD.

## Problem Description

### Mathematical Model

**Multi-Period Multi-Resource Stochastic Generalized Assignment Problem (MPMRSGAP)**

Jobs must be assigned to agents up front (first-stage decision), but each job only 
"materializes" (needs to be executed) with some probability, revealed period by period 
based on the agent it was assigned to. If an agent's realized workload exceeds its 
capacity, jobs can be reassigned ("reallocated") to other agents in later periods, 
incurring a cost. The objective is to maximize expected profit (assignment revenue 
minus expected recourse cost).

### Problem Parameters

- **nN**: number of agents
- **nR**: number of jobs  
- **nH**: number of resource types
- **nT**: number of time periods
- `t_i`: period in which agent `i` starts operating
- `p_r`: probability that job `r` materializes (Bernoulli, independent)
- `a[i][r]`: revenue of assigning job `r` to agent `i`
- `q[i][h][r]`: resource-`h` consumption if job `r` is done by agent `i`
- `Q[i][h]`: capacity of agent `i` for resource `h`
- `c[i][j][r]`: cost of reassigning job `r` from agent `i` to agent `j`

### Decision Variables

- **First-stage**: `x[i][r] ∈ {0,1}` — assign job `r` to agent `i` 
  (constraint: exactly one agent per job: `sum_i x_ir = 1`)
- **Second-stage (per scenario)**: `w[i][j][r] ∈ {0,1}` — reassign job `r` from agent `i` 
  to agent `j` if needed to respect `j`'s realized capacity

### Objective

Maximize expected profit = first-stage revenue minus expected recourse cost, 
evaluated over the full tree of job-materialization scenarios.

## Research Paper

This code accompanies the following manuscript (submitted):

> Cambotas De Medeiros, D., Fazi, S., & Rezaei, J. (n.d.). _Multi-Period
> Multi-Resource Stochastic Generalized Assignment Problem: model and exact
> approach._ European Journal of Operational Research.

---

## Core Assumptions and Constraints

The current implementation requires the following for validity:

### Agent Distribution Constraints

1. Agents, in the instance file, *MUST* be sorted in non-decreasing order of starting period (t_i)


### Instance File Format

Instances are stored in `instances/<name>.txt` format. The solver automatically:
- Validates agent period ordering
- Checks single-last-period assumption
- Provides warnings or errors if assumptions are violated

---

## Installation and Setup

### Prerequisites

- **C++17** or later compiler (MSVC 2019+, GCC 9+, Clang 10+)
- **IBM CPLEX Optimization Studio** (version 12.9 or later, tested with 20.1)
  - Set environment variable `CPLEX_DIR` to your CPLEX installation root
  - Alternatively, update project include/library paths in the build configuration
- **CMake** 3.16+ (optional, for build automation)
- **Windows/Linux/macOS** (project uses cross-platform C++ and CPLEX)

### Installation Steps

#### 1. Clone the Repository

```bash
git clone https://github.com/CambotasDeMedeiros/MPMRSGAP_NLBBD.git
cd MPMRSGAP_NLBBD
```

#### 2. Configure CPLEX

**Windows (MSVC):**
Set the environment variable `CPLEX_DIR` to your CPLEX installation directory:
```cmd
setx CPLEX_DIR "C:\Program Files\IBM\ILOG\CPLEX_Studio201"
```
Then rebuild the solution.

**Linux/macOS:**
```bash
export CPLEX_DIR=/opt/ibm/ILOG/CPLEX_Studio201
export LD_LIBRARY_PATH=$CPLEX_DIR/cplex/bin/x86-64_linux:$LD_LIBRARY_PATH
```

#### 3. Build the Project

**Using Visual Studio (Windows):**
1. Open `Nested_Logic-Based_Benders_Decomposition.vcxproj` in Visual Studio 2019+
2. Select Release or Debug configuration
3. Build (Ctrl+Shift+B)

**Using CMake (Cross-platform):**
```bash
mkdir build && cd build
cmake ..
cmake --build . --config Release
```

#### 4. Verify Installation

Run the built executable:
```bash
# Windows
.\build\Release\Nested_Logic-Based_Benders_Decomposition.exe

# Linux/macOS
./build/Nested_Logic-Based_Benders_Decomposition
```

Expected output: Solver runs on instances defined in `main.cpp` and generates `.json` 
result files in the `output/` directory.

---

## Usage

### Running the Solver

#### Quick Start

The solver is configured in `src/main.cpp`. Edit the following settings:

```cpp
std::vector<std::string> instance_names = {
    "benchmark_2_05_3-1",
    "benchmark_2_11_3-2",
    // ... more instance names
};

const bool export_models = false;           // Export CPLEX .lp files for debugging
const bool active_pruning_condition = true; // Enable relaxed-subproblem pruning
const bool active_warm_start = true;        // Warm-start from MRGAP solution
const double time_limit_seconds_exact = 60 * 60 * 3;  // 3-hour limit for exact solvers
const double time_limit_seconds_heuristic = 60 * 10;  // 10-minute limit for heuristic
const int requested_threads = 0;            // 0 = auto-detect; N > 0 = use N threads
```

Then build and run:

```bash
./Nested_Logic-Based_Benders_Decomposition
```

#### Configuration Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `export_models` | bool | false | Export CPLEX models (`.lp` files) to `output/` for inspection and debugging |
| `active_pruning_condition` | bool | true | Enable pruning via RelaxedSubproblem bounds; when false, skips to full tree solve |
| `active_warm_start` | bool | true | Warm-start master problem with MRGAP solution; when false, starts from scratch |
| `time_limit_seconds_exact` | double | 3 hours | Wall-clock time budget for exact solvers (NLBBD, Classic LBBD, Deterministic Equivalent) |
| `time_limit_seconds_heuristic` | double | 10 min | Wall-clock time budget for heuristic solver |
| `requested_threads` | int | 0 | Thread count (0 = auto-detect; respects `SLURM_CPUS_PER_TASK` if set) |

#### Instance Files

Place problem instances in `instances/<name>.txt`. Each instance file must:
- Define agents (sorted by starting period)
- Define jobs with materialization probabilities
- Specify resources and capacities
- Include assignment revenues and reallocation costs

See existing benchmark instances for format examples.

### Output

The solver generates:

1. **Console Output**: Algorithm progress, timings, bounds, and final solution details
   - Master problem lower/upper bounds
   - Pruning statistics
   - Per-scenario recourse costs
   - Final objective value and solution

2. **Result Files**: `output/<instance_name>.json` containing:
   - Problem parameters (nN, nR, nH, nT)
   - Algorithm feasibility and optimality status
   - Objective value, LB/UB, optimality gap
   - Final assignment (first-stage x values)
   - Per-scenario resource usage and reassignment decisions
   - Timing breakdown (MRGAP, master iterations, tree solves, total)
   - Algorithm-specific metrics (Benders cuts added, pruning events, etc.)

3. **Model Files** (if `export_models=true`): `.lp` files for manual inspection
   - Master problem: `master_<iteration>.lp`
   - Relaxed subproblem: `relaxed_<iteration>.lp`
   - Tree nodes: `subproblem_level_<l>_node_<id>.lp`

### Example: Running a Single Instance

```cpp
// In src/main.cpp, replace the instance_names vector with:
std::vector<std::string> instance_names = {"benchmark_2_05_3-1"};

// Build and run
./build/Release/Nested_Logic-Based_Benders_Decomposition

// Check output:
cat output/benchmark_2_05_3-1.json  # Detailed results
```

---

## Algorithm Architecture

### High-Level Flow

```
   main.cpp: for each instance name -> run_nested_lbbd(...)   [solver_runner.h/.cpp]

                       ┌───────────────────┐
        MIP start ───► │   MasterProblem    │◄── feasibility / optimality cuts
   (from MRGAP)        │ (x_ir, theta_0)    │
                       └─────────┬──────────┘
                                 │ x*
                                 ▼
                   ┌─────────────────────────────┐
   cheap bound ───► │      RelaxedSubproblem      │  (pruning gate)
   (aggregated,     │  "all jobs materialize"     │  before full
    all-jobs-1)      │        single MIP          │  tree solve
                   └─────────────────────────────┘
                                 │ survives pruning
                                 ▼
                       ┌───────────────────┐
                       │   ScenarioTree     │  levels = periods,
                       │  (x*-dependent)    │  branches = job realizations
                       └─────────┬──────────┘
                                 ▼
                       ┌───────────────────┐
                       │    TreeSolver      │  nested forward/backward
                       │  (forward/backward │  sweep of per-node
                       │      sweep)        │  Subproblems
                       └─────────┬──────────┘
                                 │ recourse cost Q(x*)
                                 ▼
               Add Benders cut to MasterProblem
               (optimality or no-good feasibility)
                         │
                         └────────────────────┐
                                              ▼
                  (loop until convergence or time limit)

                       ┌───────────────────┐
                       │  results_export    │  output/<instance>.json
                       │  solution_printer  │  stdout report
                       └───────────────────┘
```

### Core Components

1. **`main.cpp`** 
   - Entry point: defines instance list and solver configuration
   - Runs all solver variants (NLBBD, Classic LBBD, Deterministic Equivalent, Heuristic)
   - Configurable thread count, time limits, and export options

2. **`solver_runner.h/cpp` (`run_nested_lbbd()`)**
   - Orchestrates the entire NLBBD pipeline
   - Main loop: master solve → pruning → tree solve → cut generation
   - Manages convergence criteria and time limits
   - Handles all solver variants (NLBBD, Classic LBBD, etc.)

3. **`mrgap.h/cpp` (`solve_mrgap()`)**
   - Solves the **Deterministic MRGAP** (all jobs assumed certain)
   - Provides initial MIP start for master problem
   - Warm-starts the main algorithm with a feasible lower bound

4. **`master_problem.h/cpp`** (`MasterProblem`)
   - Solves: `max sum a_ir x_ir - theta_0`
   - Variables: `x[i][r]` (assignment), `theta_0` (recourse proxy)
   - Constraints: assignment coverage, last-period capacity (if applicable), Benders cuts
   - Incremental model: cuts added between solves, CPLEX warm-starts

5. **`relaxed_subproblem.h/cpp`** (`RelaxedSubproblem`)
   - Cheap, single-MIP upper bound on recourse cost
   - Aggregates all root-to-leaf paths into one "all materialize" scenario
   - If relaxed bound + master objective ≤ current best, prune x*
   - Rebuilt from scratch on each call (variables depend on x*)

6. **`scenario_tree.h/cpp`** (`ScenarioTree`)
   - Builds the scenario tree level-by-level (one per period)
   - Enumerates all job-realization combinations (2^nR leaves, filtered by probabilities)
   - Computes per-node realized demand, probability, and path probability
   - Supports trivial-path aggregation (collapses provably safe subtrees)

7. **`subproblem.h/cpp`** (`Subproblem`)
   - Solves one scenario-tree node (one agent, one period, given job realization)
   - Decides which jobs to push to later agents to respect capacity
   - Persistent, incremental CPLEX model (cuts/bounds survive resolves)
   - Generates Benders optimality/feasibility cuts for parent nodes

8. **`tree_solver.h/cpp`** (`TreeSolver`)
   - Drives level-synchronized nested-Benders forward/backward sweep
   - **Forward phase**: descend tree, solve new/updated nodes
   - **Backward phase**: ascend, propagate optimality cuts from children
   - **Early pruning**: abort if partial bounds prove x* can't improve incumbent
   - Produces exact expected recourse cost Q(x*)

9. **`solution_printer.h/cpp`** (`SolutionPrinter`)
   - Prints final converged assignment to stdout
   - Per-agent resource usage details
   - Per-scenario reallocation decisions
   - Objective summary and algorithm statistics

10. **`results_export.h/cpp`** (`ResultsExporter`)
    - Exports results to `output/<instance_name>.json` (structured format)
    - Includes: problem parameters, solution status, bounds, gap, timings
    - Per-scenario decisions and resource usage
    - Algorithm-specific metrics (cuts, pruning events, branch count)

### Key Algorithmic Techniques

1. **Warm Start from Deterministic Relaxation**
   - MRGAP solution (treat all jobs as certain) seeds master MIP start
   - Provides immediate initial lower bound

2. **Three Levels of Pruning** (progressively more expensive)
   - **Level 1**: RelaxedSubproblem estimates recourse; prune if bound + master ≤ incumbent
   - **Level 2**: TreeSolver aborts mid-sweep if partial level-0 bounds prove x* impossible to improve
   - **Level 3**: Infeasible subproblems immediately trigger no-good cuts on parents

3. **Zero-Decision Shortcuts**
   - When a subproblem has no real decisions (all jobs fit capacity), skip CPLEX entirely
   - Use closed-form feasibility check instead

4. **Trivial-Subtree Aggregation** (optional optimization)
   - Identify root-to-leaf paths that provably need no reallocation
   - Collapse entire subtrees into single zero-cost leaves
   - Avoids enumerating branches that cannot contribute to recourse cost

5. **Last-Period Capacity Constraint** (when exactly one agent in final period)
   - Hard constraint in MasterProblem guarantees master never proposes infeasible x*
   - Reduces infeasibility feedback during outer loop

6. **Incremental CPLEX Models**
   - MasterProblem, Subproblem, TreeSolver build models once
   - Add rows/variables incrementally between solves (`model_.add()`, `setLinearCoef`, `setUB`)
   - Enable CPLEX warm-start for efficiency

7. **Lazy, Single Aggregated Recourse Variable**
   - Master uses one `theta_0` for entire expected recourse
   - TreeSolver already aggregates full tree into one Q(x*) value
   - Reduces model size vs. per-level theta variables

8. **Terminal vs. Pending Node States**
   - Distinguish "infeasible" (terminal, ancestor action required) from "pending" (children need revisit)
   - Prevent infinite loops in forward/backward sweep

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

_Last edit 2026/09/26 by Duarte Medeiros_

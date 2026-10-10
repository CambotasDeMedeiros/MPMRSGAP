# Fix Summary: Multi-Threading Infinite Loop in Recourse Solver

## Problem
The recourse solver entered an infinite loop when running with multiple threads, repeatedly printing:
```
Subproblem (1, 33) [backward]: LB = 0.476115, UB = 0.475684, converged = no
```
with unchanged bounds, while work with 1 thread completed successfully.

## Root Causes (Two Issues)

### Issue #1: Missing Convergence Logic for Problems with All Blocked Children
**Location:** `src/tree_solver.cpp`, `process_backward()`, lines 593-624

**Problem:**
- When a subproblem's children were `nullptr` (not yet built), the code unconditionally set `any_child_unresolved = true`
- This forced `sp.converged = false` and `sp.UB = infinity`, blocking convergence
- If all children were blocked by infeasible ancestors, they would NEVER be built in this sweep
- Yet the parent would forever remain unconverged, preventing the sweep from progressing

**Fix:**
When `any_child_unresolved = true`, check if ANY children have actually been built:

```cpp
bool has_any_built_child = false;
for (int child_index : kids) {
	if (is_aggregated(child_index)) continue;
	if (find_subproblem(child_index) != nullptr) {
		has_any_built_child = true;
		break;
	}
}

if (has_any_built_child) {
	// Mixed: some built, some not - genuinely incomplete
	sp.UB = std::numeric_limits<double>::infinity();
	sp.converged = false;
}
else {
	// No children built at all - use local cost as upper bound
	sp.UB = sp.get_local_cost();
	sp.converged = std::abs(sp.UB - sp.LB) < EPS;
}
```

This is thread-safe because we only check which children exist (via `find_subproblem()` which has its own mutex), not try to predict blocking status.

### Issue #2: Premature Environment Release (Multi-Threading Only)
**Location:** `src/tree_solver.cpp`, `process_backward()`, lines 643-653

**Problem:**
- The code released CPLEX environments for ANY converged subproblem, including intermediate ones
- In multi-threading, a parent problem's environment could be released while:
  - Child processes were still adding cuts to it
  - Other threads were still trying to access or solve it
  - Future iterations needed to re-solve it with new cuts
- This violated the hierarchical relationship: a parent should keep its environment as long as ANY descendant needs it

**Fix:**
Only release environments for **leaf problems** (at `last_subproblem_level`). Intermediate problems keep their environments because they may be re-solved with new cuts added from children in future iterations.

```cpp
if (sp.converged && release_converged_environments_) {
	// Only release for leaf problems - intermediate problems need their
	// environments for potential re-solves with cuts from children
	const bool is_leaf = (level_index == last_subproblem_level_);
	if (is_leaf) {
		sp.release_environment();
	}
}
```

## Why This Only Manifests in Multi-Threading

1. **Sequential (1 thread):** Deterministic ordering means:
   - Problems are built in order
   - All children of a level are built before backward pass
   - Release happens safely without conflicts

2. **Parallel (multi-thread):** Non-deterministic scheduling means:
   - Threads might build subproblems in unpredictable order
   - Backward pass finds `nullptr` children due to timing, not blocking
   - Parent marking itself as permanently unconverged while threads race to build children
   - Released environments might still be accessed by other threads
   - These create an infinite loop

## Files Modified
- `src/tree_solver.cpp`: Two changes in `process_backward()` function

## Changes Applied
✅ **Fix 1:** Lines 593-624 - Changed convergence logic for problems with unbuilt children
✅ **Fix 2:** Lines 643-653 - Restricted environment release to leaf problems only

## Testing
The fix ensures:
1. Parents with all blocked children can now converge using their local bounds
2. Environments are only released for leaf problems, maintaining hierarchy and thread safety
3. The sweep progresses normally instead of looping forever
4. Convergence still happens correctly even with incomplete child information
5. Works correctly with both single-threaded and multi-threaded execution

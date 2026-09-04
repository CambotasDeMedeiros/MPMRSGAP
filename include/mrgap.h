// mrgap.h
// -----------------------------------------------------------------------
// Deterministic Multi-Resource Generalized Assignment Problem (MRGAP):
// the same job-to-agent assignment decision the Benders master problem
// makes, but with every agent's capacity enforced directly against its
// own originally-assigned jobs -- as if every job materializes with
// certainty (gamma == 1 everywhere) -- for EVERY agent, not just the
// last-period one the way MasterProblem::build() does.
//
//   max  sum_ir a_ir x_ir
//   s.t. sum_i x_ir = 1                    for all r   (assignment)
//        sum_r q_i^h_r x_ir <= Q_i^h       for all i,h (capacity, every agent)
//        x_ir in {0,1}
//
// This is NOT a relaxation or a valid bound on the true (stochastic)
// problem -- it deliberately ignores materialization uncertainty and the
// reassignment mechanism (w) entirely. It exists purely to produce a
// decent, quick, self-contained starting assignment x that can be handed
// to MasterProblem as a MIP start (see MasterProblem::add_mip_start),
// so the outer Nested LBBD loop's very first master solve() begins its
// branch-and-bound from a good incumbent instead of from scratch.
//
// Uses its own throwaway IloEnv (ended internally before returning) --
// entirely independent of MasterProblem's environment.
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"
#include <vector>

// Solves the MRGAP described above and returns x[i][r] in {0,1}
// (rounded to exactly 0/1 within EPS, same convention as MasterSolution::x).
//
// Throws std::runtime_error if the deterministic problem itself is
// infeasible (e.g. capacity too tight to ever satisfy every agent's own
// jobs simultaneously with certainty) -- callers should catch this and
// simply proceed without a warm start, since the real (stochastic)
// master problem can still very well be feasible.
std::vector<std::vector<double>> solve_mrgap(const Instance& instance, bool verbose = false);

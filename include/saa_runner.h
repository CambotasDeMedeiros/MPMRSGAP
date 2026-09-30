// saa_heuristic.h
// -----------------------------------------------------------------------
// Run the Sample Average Approxmation algorithm. It uses the same 
// strategy as the LBBD.
//   1. The master problem is solved
//   2. Scenarios are independently generated
//   3. Cuts are passed to the master problem
//
// -----------------------------------------------------------------------

#pragma once
#include "../include/saa_results_export.h"

#include <string>



// ============================================================================
// run_SAAA
// ============================================================================
// Enumerates a sample of the 2^nR scenarios, solves each with gamma fixed, and estimates the recourse.
// Result is a LOWER bound on SP (maximization).
//   time_limit_seconds: budget PER scenario MIP (<= 0 = unlimited)
// Scenarios with probability 0 are skipped (contribute 0).
// Returns 0 on success, 1 if any scenario has no solution.
int run_SAA(const std::string& instance_name, const double time_limit_seconds = 0.0, const int number_scenarios = 1000, const bool export_model_flag = false, SAAResults* out_result = nullptr);

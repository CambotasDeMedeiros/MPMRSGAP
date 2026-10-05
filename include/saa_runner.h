// saa_runner.h
// -----------------------------------------------------------------------
// Runs a Sample Average Approximation (SAA) Benders-style loop: 
//	1. solve the master;
//  2. prune with RelaxedSubproblem, 
//  3. estimate Q(x*) with ONE joint MIP over a single fixed random sample,
//	   including non-anticipativity (SAARecourse), 
//  4. add an optimality cut to the master. The resulting objective is a 
//     sample-based ESTIMATE, not a bound.
//
// -----------------------------------------------------------------------

#pragma once
#include "../include/saa_results_export.h"

#include <string>



// ============================================================================
// run_SAAA
// ============================================================================
// Draws ONE sample of number_scenarios scenarios (common random numbers) and
// runs the SAA Benders loop described in the file header. The returned 
// objective f(x) - Q_SAA(x) is an estimate of SP, not a bound.
// time_limit_seconds: overall wall - clock budget(<= 0 = unlimited); 
// the remaining time is passed to each joint MIP.

int run_SAA(const std::string& instance_name, const double time_limit_seconds = 0.0, const int number_scenarios = 1000, const bool export_model_flag = false, SAAResults* out_result = nullptr);

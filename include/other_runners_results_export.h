// other_runners_results_export.h
// -----------------------------------------------------------------------
// Serializes run_wait_and_see() / run_expect_value_problem() results
// (other_runners.h) to their own JSON files, following the same
// per-pipeline-gets-its-own-filename convention as results_export.h,
// deterministic_equivalent_results_export.h, heuristic_results_export.h,
// and classic_lbbd_results_export.h -- so all of these can be run against
// the same instance name without overwriting one another:
//
//   output/<instance_name>_wait_and_see.json
//   output/<instance_name>_expected_value.json
//
// WAIT-AND-SEE shape: unlike every other exporter in this project, there
// is no single "assignment" block -- perfect information means EVERY
// scenario gets its own optimal x (and w), so the "scenarios" block here
// carries a full x/w per entry, not just w/gamma against one shared x.
//
// EXPECTED VALUE shape: mirrors deterministic_equivalent_results_export.h
// minus the per-scenario "scenarios" block (there is only one monolithic
// solve here, nothing to enumerate per scenario).
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"
#include "../include/other_runners.h"
#include <string>

void write_wait_and_see_results_json(const Instance& instance, const std::string& instance_name,
    const WaitAndSeeResult& result, const std::string& output_dir = "output");

void write_expected_value_results_json(const Instance& instance, const std::string& instance_name,
    const ExpectedValueResult& result, const std::string& output_dir = "output");

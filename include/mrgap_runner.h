// ============================================================================
// mrgap_runner.h
// ============================================================================
// Entry point functions for the solver of the MRGAP.
//
// This module orchestrates the full solving pipeline:
// 1. Read instance from file (instances/<name>.txt)
// 2. Solve deterministic MRGAP
// 
// DOES NOT export results to JSON files, its the primary purpose is to check
// if an instance admits feasible solution.
// ============================================================================
#pragma once

#include <string>

int run_mrgap(const std::string& instance_name);
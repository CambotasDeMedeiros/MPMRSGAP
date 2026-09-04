// constants.hpp
// -----------------------------------------------------------------------
// Project-wide numerical constants.
// -----------------------------------------------------------------------
#pragma once

// Zero threshold: any |value| < EPS is treated as zero, and any binary
// variable value within EPS of 0 or 1 is treated as exactly 0 or 1.
// Used when reading solver output (rounding near-binary LP/MIP values)
// and when comparing floating-point quantities elsewhere in the project.
constexpr double EPS = 1e-6;
constexpr double gap_tolerance = 1e-6;
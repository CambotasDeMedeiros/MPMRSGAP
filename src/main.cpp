// ============================================================================
// main.cpp
// ============================================================================
// Entry point for the Nested Logic-Based Benders Decomposition (NLBBD) solver
// and comparison methods for the Multi-Period Multi-Resource Stochastic
// Generalized Assignment Problem (MPMRSGAP).
//
// USAGE:
//   --alg A[,A2,...] --type TYPE --nN N --nT T --nR R --nH H --prob PROB [--index K]
//   --index 0 (default) runs instances 1..5 of the class, --index K only K.
//
// ALGORITHMS (--alg, case-insensitive, comma-separated list allowed):
//   MRGAP | DE | HEURISTIC | SAA | WS | EV
//   LBBD-<P|NP>-<WS|CS>[-L|-L1][-OVER_CUTS]
//   NLBBD-<P|NP>-<WS|CS>[-L|-L1][-OVER_CUTS]
//     P / NP      : RelaxedSubproblem pruning on / off
//     WS / CS     : MRGAP warm start / cold start
//     L           : Lagrangian cuts (lagrangian_all_ones_only = false)
//     L1          : Lagrangian cuts (lagrangian_all_ones_only = true)
//     OVER_CUTS   : over-assignment cuts on (absent = off)
//   P0.5 | P1.0   : NLBBD-P-WS with the penalty for non-materialized jobs
//                   (bool_penalty_for_no_materialization = true,
//                    value_penalty_for_no_materialization = 0.5 / 1.0)
//   The LBBD / NLBBD tokens follow the suffixes written by make_short_name().
//
// CORE ASSUMPTIONS (must be satisfied by all instance files):
// - Agents MUST be sorted in non-decreasing order of starting period (t_i)
//
// OUTPUT:
// - Console: progress and final solution summary
// - JSON in output/ (one file per method, see README)
// ============================================================================
#include "../include/mrgap_runner.h"
#include "../include/de_runner.h"
#include "../include/lbbd_runner.h"
#include "../include/nlbbd_runner.h"
#include "../include/sa_ga_runner.h"
#include "../include/saa_runner.h"
#include "../include/ws_runner.h"
#include "../include/ev_runner.h"
#include "../include/constants.h"
#include "../include/decomposition_stats.h"
#include "../include/read_instance.h"
#include <vector>
#include <string>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <thread>

// ============================================================================
// env_int: Read an integer environment variable (0 if unset or invalid).
// Uses _dupenv_s on Windows/MSVC to avoid the C4996 warning from getenv.
// ============================================================================
static int env_int(const char* name) {
#ifdef _WIN32
    char* buffer = nullptr;
    size_t length = 0;
    int value = 0;
    if (_dupenv_s(&buffer, &length, name) == 0 && buffer != nullptr) {
        value = std::atoi(buffer);
        std::free(buffer);
    }
    return value;
#else
    const char* text = std::getenv(name);
    return text ? std::atoi(text) : 0;
#endif
}

// ============================================================================
// Algorithm specification
// ============================================================================
enum class AlgKind { MRGAP, DE, LBBD, NLBBD, HEURISTIC, SAA, WS, EV };

struct AlgSpec {
    AlgKind kind = AlgKind::NLBBD;
    std::string label;                 // canonical (upper-case) name, used for console output
    // Only meaningful for LBBD / NLBBD:
    bool pruning = true;
    bool warm_start = true;
    bool lagrangian = false;
    bool lagrangian_all_ones = false;  // "L1" instead of "L"
    bool over_cuts = false;
    // Penalty for no materialization (P0.5 / P1.0):
    bool penalty = false;
    double penalty_value = 0.5;        // only used when penalty is true
};

static std::string to_upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
        [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    return s;
}

static std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> parts;
    std::string cur;
    for (char c : s) {
        if (c == sep) { parts.push_back(cur); cur.clear(); }
        else cur += c;
    }
    parts.push_back(cur);
    return parts;
}

// Parses one algorithm string, e.g. "NLBBD-P-WS-L-OVER_CUTS". Throws std::runtime_error if invalid.
static AlgSpec parse_alg(const std::string& text) {
    AlgSpec spec;
    spec.label = to_upper(text);
    const std::vector<std::string> tok = split(spec.label, '-');
    const std::string& base = tok[0];

    // P0.5 / P1.0: NLBBD-P-WS (no Lagrangian cuts, no OVER_CUTS) with the no-materialization penalty.
    if (base == "P0.5" || base == "P1.0") {
        if (tok.size() != 1)
            throw std::runtime_error("'" + text + "': " + base + " takes no options");
        spec.kind = AlgKind::NLBBD;
        spec.pruning = true;
        spec.warm_start = true;
        spec.penalty = true;
        spec.penalty_value = (base == "P0.5") ? 0.5 : 1.0;
        return spec;
    }

    if (base == "LBBD" || base == "NLBBD") {
        spec.kind = (base == "LBBD") ? AlgKind::LBBD : AlgKind::NLBBD;
        bool has_pruning = false, has_warm = false, has_lagr = false, has_over = false;
        for (std::size_t k = 1; k < tok.size(); ++k) {
            const std::string& t = tok[k];
            if (t == "P" || t == "NP") {
                if (has_pruning) throw std::runtime_error("'" + text + "': pruning option given twice");
                spec.pruning = (t == "P");
                has_pruning = true;
            }
            else if (t == "WS" || t == "CS") {
                if (has_warm) throw std::runtime_error("'" + text + "': warm-start option given twice");
                spec.warm_start = (t == "WS");
                has_warm = true;
            }
            else if (t == "L" || t == "L1") {
                if (has_lagr) throw std::runtime_error("'" + text + "': Lagrangian option given twice");
                spec.lagrangian = true;
                spec.lagrangian_all_ones = (t == "L1");
                has_lagr = true;
            }
            else if (t == "OVER_CUTS") {
                if (has_over) throw std::runtime_error("'" + text + "': OVER_CUTS given twice");
                spec.over_cuts = true;
                has_over = true;
            }
            else {
                throw std::runtime_error("'" + text + "': unknown option '" + t + "'");
            }
        }
        if (!has_pruning || !has_warm)
            throw std::runtime_error("'" + text + "': " + base + " needs both a pruning option (P|NP) "
                "and a warm-start option (WS|CS), e.g. " + base + "-P-WS");
        return spec;
    }

    if (tok.size() != 1)
        throw std::runtime_error("'" + text + "': " + base + " takes no options");

    if (base == "MRGAP") spec.kind = AlgKind::MRGAP;
    else if (base == "DE") spec.kind = AlgKind::DE;
    else if (base == "HEURISTIC") spec.kind = AlgKind::HEURISTIC;
    else if (base == "SAA") spec.kind = AlgKind::SAA;
    else if (base == "WS") spec.kind = AlgKind::WS;
    else if (base == "EV") spec.kind = AlgKind::EV;
    else throw std::runtime_error("unknown algorithm '" + text + "'");
    return spec;
}

// ============================================================================
// Command-line arguments
// ============================================================================
struct Args {
    std::vector<AlgSpec> algs;
    int nN = 2, nT = 2, nR = 8, nH = 3;
    std::string type = "C";                  // e.g. 'A', 'B', 'C'
    std::string prob = "Mixed";              // e.g. "Low", "Moderate", "High", "Mixed"
    int index = 0;                           // 0 = run instances 1..5, k = only instance k
};

static void print_usage() {
    std::cerr
        << "Usage: --alg ALG[,ALG...] --type TYPE --nN N --nT T --nR R --nH H --prob PROB [--index K]\n"
        << "  ALG: MRGAP | DE | HEURISTIC | SAA | WS | EV\n"
        << "       LBBD-<P|NP>-<WS|CS>[-L|-L1][-OVER_CUTS]\n"
        << "       NLBBD-<P|NP>-<WS|CS>[-L|-L1][-OVER_CUTS]\n"
        << "         P/NP: pruning on/off   WS/CS: warm/cold start   L, L1: Lagrangian cuts\n"
        << "         (L1 = single all-ones event)   OVER_CUTS: over-assignment cuts\n"
        << "       P0.5 | P1.0   (NLBBD-P-WS with penalty 0.5 / 1.0 for non-materialized jobs)\n"
        << "  e.g.  --alg NLBBD-P-WS-L-OVER_CUTS,DE,P0.5 --type C --nN 5 --nT 3 --nR 20 --nH 3 --prob Mixed\n";
}

// Zero-pads a number to at least 2 digits (3 -> "03", 20 -> "20", 120 -> "120").
static std::string two_digits(int v) {
    return (v < 10 ? "0" : "") + std::to_string(v);
}

static std::string instance_name(const Args& a, int k) {   // must match your generator's file names
    return "inst_" + a.type + "_" + two_digits(a.nN) + "_" + two_digits(a.nT) + "_" +
        two_digits(a.nR) + "_" + two_digits(a.nH) + "_" + a.prob + "-" +
        std::to_string(k);
}

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[i]);
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--alg") {
            for (const std::string& item : split(v, ',')) a.algs.push_back(parse_alg(item));
        }
        else if (k == "--type") a.type = v;
        else if (k == "--nN") a.nN = std::stoi(v);
        else if (k == "--nT") a.nT = std::stoi(v);
        else if (k == "--nR") a.nR = std::stoi(v);
        else if (k == "--nH") a.nH = std::stoi(v);
        else if (k == "--prob") a.prob = v;
        else if (k == "--index") a.index = std::stoi(v);
        else throw std::runtime_error("unknown arg " + k);
    }
    if (a.algs.empty()) throw std::runtime_error("--alg is required");
    if (a.type.empty() || a.nN <= 0 || a.nT <= 0 || a.nR <= 0 || a.nH <= 0 || a.prob.empty())
        throw std::runtime_error("--type --nN --nT --nR --nH --prob are required");
    if (a.index < 0 || a.index > 5) throw std::runtime_error("--index must be 0..5");
    return a;
}

// ============================================================================
// run_heuristic_best_of: run the SA+GA heuristic several times, keep the best
// ============================================================================
// Runs run_heuristic() `repetitions` times (each run seeds itself from
// std::random_device, so the runs are independent). Every run writes
// output/<name>_heuristic.json, overwriting the previous one; at the end the
// JSON is rewritten from the run with the highest objective (revenue -
// recourse), so the output folder contains ONLY the best run's file.
// time_limit is the wall-clock budget of EACH run.
// ============================================================================
static void run_heuristic_best_of(const std::string& name, double time_limit, int repetitions) {
    HeuristicRunnerResult best;
    bool have_best = false;

    for (int rep = 1; rep <= repetitions; ++rep) {
        std::cout << "\n--- heuristic run " << rep << "/" << repetitions << " ---\n";
        HeuristicRunnerResult r;
        try {
            run_heuristic(name, HeuristicRunnerParams(), time_limit, &r);
        }
        catch (const std::exception& e) {
            std::cerr << "Heuristic run " << rep << " failed for " << name << ": " << e.what() << "\n";
            continue;
        }
        if (r.feasible && (!have_best || r.objective_value > best.objective_value)) {
            best = r;
            have_best = true;
        }
    }

    if (have_best) {
        std::cout << "\n[heuristic best-of-" << repetitions << "] objective = "
            << best.objective_value << "\n";
        // The last run's file is on disk; replace it with the best run's file.
        write_heuristic_results_json(read_instance(name), name, best);
    }
    else {
        std::cerr << "[heuristic] no feasible run for " << name << "\n";
    }
}

int main(int argc, char** argv) {
    std::cout << std::unitbuf;   // flush every write so SLURM logs are readable while running

    Args a;
    try {
        a = parse_args(argc, argv);
    }
    catch (const std::exception& e) {
        std::cerr << "Argument error: " << e.what() << "\n";
        print_usage();
        return 2;
    }

    // ========================================================================
    // CONFIGURATION SECTION (settings that do NOT depend on the algorithm)
    // The per-algorithm settings (pruning, warm start, Lagrangian cuts,
    // over-assignment cuts, penalty) come from the --alg string.
    // ========================================================================

    // export_models: when true, exports CPLEX .lp files to output/ (debugging).
    const bool export_models = false;

    // heuristic_repetitions: independent heuristic runs per instance; only the best is kept.
    const int heuristic_repetitions = 3;

    // Wall-clock budgets in seconds (<= 0 means unlimited).
    // Exact methods (NLBBD, Classic LBBD, DE):
    const double time_limit_seconds_exact = 60 * 60 * 3;
    // Heuristic (EACH repetition) and SAA:
    const double time_limit_seconds_heuristic = 60 * 10;

    // requested_threads: 0 = automatic (SLURM_CPUS_PER_TASK if set; 1 inside a
    // SLURM job without it; otherwise all hardware threads), N > 0 = exactly N.
    const int requested_threads = 0;

    // ======= Thread Setup =======
    {
        int t = requested_threads;
        if (t <= 0) {
            t = static_cast<int>(std::thread::hardware_concurrency());
            const int v = env_int("SLURM_CPUS_PER_TASK");
            if (v > 0) t = v;
            else if (env_int("SLURM_JOB_ID") > 0) t = 1;   // in SLURM without --cpus-per-task: don't grab the whole node
        }
        t = std::max(1, t);
        worker_threads = t;          // Parallel tree/GA/Classic LBBD workers
        master_threads = t;          // Master problem and DE CPLEX threads
        n_threads = 1;               // Subproblem threads (keep serial)
        collect_decomposition_stats = collect_decomposition_stats;
        std::cout << "Using " << t << " thread(s).\n";
    }

    // Runs one method, printing its label and catching any exception so a
    // failure never stops the remaining methods/instances.
    auto attempt = [](const std::string& label, const std::string& name, auto&& fn) {
        std::cout << "\n\n=== " << label << " ===\n";
        try {
            fn();
        }
        catch (const std::exception& e) {
            std::cerr << label << " failed for " << name << ": " << e.what() << "\n";
        }
        catch (...) {
            std::cerr << label << " unknown exception for " << name << "\n";
        }
        };

    // Dispatches one algorithm on one instance.
    auto run_algorithm = [&](const AlgSpec& alg, const std::string& full_name) {
        // The penalty settings are globals (constants.h): set them for EVERY algorithm so that
        // a P0.5 / P1.0 run never leaks into the next algorithm of the list.
        bool_penalty_for_no_materialization = alg.penalty;
        value_penalty_for_no_materialization = alg.penalty_value;   // only used when the penalty is on
        if (alg.penalty)
            std::cout << "Penalty for no materialization = " << alg.penalty_value << "\n";

        switch (alg.kind) {
        case AlgKind::MRGAP:
            run_mrgap(full_name);
            break;
        case AlgKind::DE:
            run_deterministic_equivalent(full_name, time_limit_seconds_exact);
            break;
        case AlgKind::LBBD:
        case AlgKind::NLBBD:
            // These two switches are globals (constants.h) that also shape the
            // result-file suffix written by make_short_name(); set them per run.
            overassignment_cuts = alg.over_cuts;
            lagrangian_all_ones_only = alg.lagrangian_all_ones;
            if (alg.kind == AlgKind::LBBD) {
                run_classic_lbbd(full_name, time_limit_seconds_exact, alg.pruning,
                    alg.warm_start, alg.lagrangian, export_models);
            }
            else {
                run_nested_lbbd(full_name, time_limit_seconds_exact, alg.pruning,
                    alg.warm_start, alg.lagrangian, export_models);
            }
            break;
        case AlgKind::HEURISTIC:
            run_heuristic_best_of(full_name, time_limit_seconds_heuristic, heuristic_repetitions);
            break;
        case AlgKind::SAA:
            run_SAA(full_name, time_limit_seconds_heuristic);
            break;
        case AlgKind::WS:
            run_wait_and_see(full_name, 0.0, export_models);
            break;
        case AlgKind::EV:
            run_expected_value_problem(full_name, 0.0, export_models);
            break;
        }
        };

    const int first = a.index > 0 ? a.index : 1;
    const int last = a.index > 0 ? a.index : 5;

    for (int instance_index = first; instance_index <= last; ++instance_index) {
        const std::string full_name = instance_name(a, instance_index);
        std::cout << "\n\n\n\n========== running instance: " << full_name << " ==========\n";

        if (!std::ifstream("instances/" + full_name + ".txt").good()) {
            std::cerr << "Instance file instances/" + full_name + ".txt not found; skipping.\n";
            continue;
        }

        for (const AlgSpec& alg : a.algs) {
            attempt(alg.label, full_name, [&] { run_algorithm(alg, full_name); });
        }
    }

    return 0;
}
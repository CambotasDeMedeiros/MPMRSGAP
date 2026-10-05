// ============================================================================
// HEURISTIC PARAMETER TUNING  (paste above int main() in main.cpp)
// ============================================================================
// Extra includes needed at the top of main.cpp:
//
#include "../include/read_instance.h"
#include "../include/mrgap.h"
#include "../include/ga_mrgap.h"
#include "../include/ga_scenario.h"
#include "../include/ga_heuristic.h"
#include "../include/sa_heuristic.h"
#include "../include/saa_proxy.h"
#include "../include/saa_recourse.h"
#include "../include/scenario_tree.h"
#include "../include/classic_lbbd_solver.h"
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
#include <vector>
#include <string>
#include <iostream>
#include <algorithm>
#include <cstdlib>
#include <thread>
#include <functional>
#include <map>
#include <random>
#include <cmath>
#include <chrono>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <unordered_map>
//
// DESIGN
//   Four independent tuners, one per component, each with its OWN objective
//   and an EXACT reference (so the score is a true optimality gap, not a
//   noisy heuristic-vs-heuristic comparison):
//
//   1. MRGAP GA      (MrgapGAParams)         gap to solve_mrgap() (CPLEX)
//   2. Scenario GA   (ga_scenario::Params)   gap to a 1-scenario SAARecourse MIP
//   3. Node GA       (GAHeuristicParams)     gap to the exact Q(x) (ClassicLBBDSolver)
//   4. Simulated Annealing (SAHeuristicParams + saa_scenarios)
//                                            relative improvement of the TRUE
//                                            objective f(x)-Q(x) over the MRGAP start
//
//   They run in dependency order (1 -> 2 -> 3 -> 4); the SA tuner uses the
//   already-tuned scenario-GA params, because SA's proxy is built on them.
//
//   score (minimised) = mean_gap + time_weight * mean_seconds   (tuners 1-3)
//   score (minimised) = -mean_improvement + time_weight * mean_seconds (tuner 4)
//   A call that returns no feasible solution is charged kFailPenalty.
//
//   Optimiser: generic, derivative-free (start at current defaults ->
//   random exploration -> Gaussian local search with shrinking step).
//   Common random numbers: every configuration is evaluated with the SAME
//   seeds, so comparisons between configurations are much less noisy.
//
//   Parameters that must satisfy ordering constraints (stop_after_stagnation
//   < generations, threshold_for_worse < stop_after_stagnation) are tuned as
//   FRACTIONS and derived, so the search can never produce an inconsistent set.
//
// USE small/medium instances (nR small enough that exact Q(x) is cheap) that
// are DISJOINT from the instances you report results on.
// ============================================================================

// ============================================================================
// env_int: Read an integer environment variable
// ============================================================================
// Reads an integer environment variable and returns its value, or 0 if unset
// or invalid. Uses _dupenv_s on Windows/MSVC to avoid C4996 warning from getenv.
//
// Args:
//   name: Environment variable name (e.g., "SLURM_CPUS_PER_TASK")
//
// Returns:
//   Parsed integer value, or 0 if not found / invalid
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

std::string make_short_name(const std::string name, const bool active_pruning_condition, const bool active_warm_start) {
    std::string short_name = name;
    if (active_pruning_condition) {
        short_name += "-P";
    }
    else {
        short_name += "-NP";
    }
    if (active_warm_start) {
        short_name += "-WS";
    }
    else {
        short_name += "-CS";
    }

    std::transform(short_name.begin(), short_name.end(), short_name.begin(),
        [](unsigned char c) { return std::tolower(c); });
    return short_name;
}

namespace tuning {

    using Clock = std::chrono::steady_clock;
    constexpr double kFailPenalty = 2.0;   // gap charged when a heuristic finds nothing feasible

    struct Options {
        std::vector<std::string> instances;      // tuning instances (NOT the test instances)
        int cases_per_instance = 3;              // perturbed x's per instance (node / scenario tuners)
        int replicates = 3;                      // seeds per case (common random numbers)
        int evals_mrgap = 40;
        int evals_scenario = 60;
        int evals_node = 40;
        int evals_sa = 30;
        double time_limit_per_tuner_sec = 1800.0;   // wall clock cap per tuner (<= 0: none)
        double sa_eval_time_limit_sec = 30.0;       // deadline of ONE SA run inside tuner 4
        // How much one second of runtime is worth, in units of the score.
        double time_weight_mrgap = 0.05;
        double time_weight_scenario = 1.0;
        double time_weight_node = 0.02;
        double time_weight_sa = 0.0005;
        std::uint64_t seed = 12345;
    };

    // ------------------------------------------------------------------
    // Generic optimiser
    // ------------------------------------------------------------------
    struct Dim {
        const char* name;
        double lo, hi;
        bool is_int = false;
        bool log_scale = false;
    };

    inline double decode_dim(const Dim& d, double u) {
        double v = d.log_scale
            ? std::exp(std::log(d.lo) + u * (std::log(d.hi) - std::log(d.lo)))
            : d.lo + u * (d.hi - d.lo);
        if (d.is_int) v = std::round(v);
        return std::min(d.hi, std::max(d.lo, v));
    }

    inline double encode_dim(const Dim& d, double v) {
        v = std::min(d.hi, std::max(d.lo, v));
        const double u = d.log_scale
            ? (std::log(v) - std::log(d.lo)) / (std::log(d.hi) - std::log(d.lo))
            : (v - d.lo) / (d.hi - d.lo);
        return std::min(1.0, std::max(0.0, u));
    }

    inline double since(const Clock::time_point& t0) {
        return std::chrono::duration<double>(Clock::now() - t0).count();
    }

    // Returns the best decoded parameter vector found.
    inline std::vector<double> tune_parameters(const std::string& label,
        const std::vector<Dim>& dims, const std::vector<double>& start_values,
        const std::function<double(const std::vector<double>&)>& score_fn,
        int max_evals, double time_limit_sec, std::uint64_t seed) {

        const std::size_t D = dims.size();
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        std::normal_distribution<double> gauss(0.0, 1.0);
        std::map<std::vector<double>, double> memo;
        int evals = 0;
        const auto t0 = Clock::now();

        auto decode = [&](const std::vector<double>& u) {
            std::vector<double> v(D);
            for (std::size_t d = 0; d < D; ++d) v[d] = decode_dim(dims[d], u[d]);
            return v;
            };
        auto budget_left = [&]() {
            return evals < max_evals && (time_limit_sec <= 0.0 || since(t0) < time_limit_sec);
            };

        std::vector<double> best_u(D);
        for (std::size_t d = 0; d < D; ++d) best_u[d] = encode_dim(dims[d], start_values[d]);
        double best_score = std::numeric_limits<double>::infinity();

        // Returns true iff the point was new AND improved the incumbent.
        auto try_point = [&](const std::vector<double>& u) -> bool {
            const std::vector<double> v = decode(u);
            if (memo.count(v)) return false;
            double s = score_fn(v);
            if (!std::isfinite(s)) s = 1e9;
            memo[v] = s;
            ++evals;
            const bool improved = s < best_score;
            if (improved) { best_score = s; best_u = u; }
            std::cout << "[tune:" << label << "] eval " << evals << "/" << max_evals
                << "  score = " << s << "  best = " << best_score
                << (improved ? "  *" : "") << "\n";
            return improved;
            };

        std::cout << "\n[tune:" << label << "] starting from the current defaults\n";
        try_point(best_u);   // the defaults are always the first candidate

        // Phase 1: random exploration (about a third of the budget).
        const int n_random = std::max(1, max_evals / 3) - 1;
        for (int i = 0; i < n_random && budget_left(); ++i) {
            std::vector<double> u(D);
            for (std::size_t d = 0; d < D; ++d) u[d] = unit(rng);
            try_point(u);
        }

        // Phase 2: local search around the incumbent, step shrinks on stalls.
        double sigma = 0.25;
        int stall = 0;
        for (int iter = 0; iter < 50 * std::max(1, max_evals) && budget_left(); ++iter) {
            std::vector<double> u = best_u;
            bool changed = false;
            const double p_change = std::max(0.3, 1.0 / static_cast<double>(D));
            for (std::size_t d = 0; d < D; ++d) {
                if (unit(rng) < p_change) {
                    u[d] = std::min(1.0, std::max(0.0, u[d] + sigma * gauss(rng)));
                    changed = true;
                }
            }
            if (!changed) {
                const std::size_t d = rng() % D;
                u[d] = std::min(1.0, std::max(0.0, u[d] + sigma * gauss(rng)));
            }
            if (try_point(u)) stall = 0;
            else if (++stall >= 5) { sigma = std::max(0.03, sigma * 0.6); stall = 0; }
        }

        const std::vector<double> best = decode(best_u);
        std::cout << "[tune:" << label << "] DONE  best score = " << best_score
            << "  (" << evals << " evaluations, " << since(t0) << "s)\n";
        for (std::size_t d = 0; d < D; ++d)
            std::cout << "    " << dims[d].name << " = " << best[d] << "\n";
        return best;
    }

    // ------------------------------------------------------------------
    // Shared helpers
    // ------------------------------------------------------------------
    inline void derive_stagnation(int generations, double stop_frac, double worse_frac,
        int& stop, int& worse) {
        stop = std::clamp(static_cast<int>(std::lround(stop_frac * generations)), 2, std::max(2, generations - 1));
        worse = std::clamp(static_cast<int>(std::lround(worse_frac * stop)), 1, std::max(1, stop - 1));
    }

    inline double revenue_of(const Instance& inst, const std::vector<int>& owner) {
        double rev = 0.0;
        for (int r = 0; r < inst.nR; ++r) rev += inst.a[owner[r]][r];
        return rev;
    }

    // Exact Q(x) via the classic per-branch MIPs; -inf if infeasible.
    inline double exact_recourse(const Instance& inst, const std::vector<std::vector<double>>& x) {
        ScenarioTree tree(inst, x);
        tree.build_levels();
        const int branches = static_cast<int>(tree.expand_level(0, { -1 }).size());
        ClassicLBBDSolver solver(inst);
        solver.set_aggregate_trivial_paths(true);
        const ClassicLBBDResult r = solver.solve(x, branches);
        return r.any_infeasible ? -std::numeric_limits<double>::infinity() : r.recourse_cost;
    }

    // Exact (unweighted) reallocation cost of ONE scenario gamma; -inf if infeasible.
    inline double exact_scenario_cost(const Instance& inst, const std::vector<std::vector<double>>& x,
        const std::vector<int>& gamma) {
        SAASample sample;
        sample.gamma = { gamma };
        sample.weight = { 1.0 };
        SAARecourse saa(inst, x, sample);
        saa.build();
        if (!saa.solve()) return -std::numeric_limits<double>::infinity();
        return saa.get_solution().recourse_cost;
    }

    struct InstanceData {
        std::string name;
        Instance inst;
        std::vector<std::vector<double>> x_mrgap;   // exact MRGAP optimum (CPLEX)
        double mrgap_revenue = 0.0;
    };

    struct XCase {          // a first-stage x with a known exact Q(x)
        int idx;
        std::vector<std::vector<double>> x;
        std::vector<int> owner;
        double exact_Q;
    };

    struct ScenCase {       // one (owner, gamma) with a known exact cost
        int idx;
        std::vector<int> owner;
        std::vector<int> gamma;
        double exact_cost;
    };

    // ------------------------------------------------------------------
    // 1. MRGAP GA
    // ------------------------------------------------------------------
    inline std::vector<Dim> mrgap_dims() {
        return {
            {"population_size", 10, 100, true, false},
            {"generations",     50, 1000, true, true},
            {"mutation_rate",   0.05, 0.5, false, false},
        };
    }
    inline MrgapGAParams decode_mrgap(const std::vector<double>& v) {
        MrgapGAParams p;
        p.population_size = static_cast<int>(v[0]);
        p.generations = static_cast<int>(v[1]);
        p.mutation_rate = v[2];
        p.verbose = false;
        return p;
    }
    inline std::vector<double> mrgap_start() {
        const MrgapGAParams p;
        return { double(p.population_size), double(p.generations), p.mutation_rate };
    }

    // ------------------------------------------------------------------
    // 2. Scenario GA (ga_scenario::Params)
    // ------------------------------------------------------------------
    inline std::vector<Dim> scenario_dims() {
        return {
            {"population_size", 5, 40, true, false},
            {"generations", 10, 60, true, false},
            {"mutation_rate", 0.05, 0.5, false, false},
            {"decrease_rate", 0.005, 0.1, false, true},
            {"growth_period", 2, 10, true, false},
            {"max_m", 1, 6, true, false},
            {"max_k", 1, 4, true, false},
            {"stagnation_fraction", 0.2, 0.8, false, false},
            {"worse_fraction", 0.2, 0.8, false, false},
            {"max_excluded", 10, 80, true, false},
            {"retries", 0, 4, true, false},
        };
    }
    inline ga_scenario::Params decode_scenario(const std::vector<double>& v) {
        ga_scenario::Params p;
        p.population_size = static_cast<int>(v[0]);
        p.generations = static_cast<int>(v[1]);
        p.mutation_rate = v[2];
        p.decrease_rate = v[3];
        p.growth_period = static_cast<int>(v[4]);
        p.max_m = static_cast<int>(v[5]);
        p.max_k = static_cast<int>(v[6]);
        derive_stagnation(p.generations, v[7], v[8], p.stop_after_stagnation, p.threshold_for_worse);
        p.max_excluded = static_cast<std::size_t>(v[9]);
        p.retries = static_cast<int>(v[10]);
        return p;
    }
    inline std::vector<double> scenario_start() {
        const ga_scenario::Params p;
        return { double(p.population_size), double(p.generations), p.mutation_rate, p.decrease_rate,
                 double(p.growth_period), double(p.max_m), double(p.max_k),
                 double(p.stop_after_stagnation) / p.generations,
                 double(p.threshold_for_worse) / p.stop_after_stagnation,
                 double(p.max_excluded), double(p.retries) };
    }

    // ------------------------------------------------------------------
    // 3. Node-level GA (GAHeuristicParams)
    // ------------------------------------------------------------------
    inline std::vector<Dim> node_dims() {
        return {
            {"ga_population_size", 10, 40, true, false},
            {"ga_generations", 15, 80, true, false},
            {"ga_mutation_rate", 0.05, 0.5, false, false},
            {"ga_decrease_rate", 0.005, 0.1, false, true},
            {"ga_growth_period", 2, 10, true, false},
            {"ga_max_m", 1, 6, true, false},
            {"ga_max_k", 1, 4, true, false},
            {"stagnation_fraction", 0.2, 0.8, false, false},
            {"worse_fraction", 0.2, 0.8, false, false},
            {"ga_max_excluded", 10, 80, true, false},
            {"ga_max_backtrack_attempts_per_node", 1, 6, true, false},
            {"ga_max_total_backtracks", 10, 150, true, false},
        };
    }
    inline GAHeuristicParams decode_node(const std::vector<double>& v) {
        GAHeuristicParams p;
        p.ga_population_size = static_cast<int>(v[0]);
        p.ga_generations = static_cast<int>(v[1]);
        p.ga_mutation_rate = v[2];
        p.ga_decrease_rate = v[3];
        p.ga_growth_period = static_cast<int>(v[4]);
        p.ga_max_m = static_cast<int>(v[5]);
        p.ga_max_k = static_cast<int>(v[6]);
        derive_stagnation(p.ga_generations, v[7], v[8], p.ga_stop_after_stagnation, p.ga_threshold_for_worse);
        p.ga_max_excluded = static_cast<std::size_t>(v[9]);
        p.ga_max_backtrack_attempts_per_node = static_cast<int>(v[10]);
        p.ga_max_total_backtracks = static_cast<int>(v[11]);
        p.ga_aggregate_trivial_paths = true;
        return p;
    }
    inline std::vector<double> node_start() {
        const GAHeuristicParams p;
        return { double(p.ga_population_size), double(p.ga_generations), p.ga_mutation_rate, p.ga_decrease_rate,
                 double(p.ga_growth_period), double(p.ga_max_m), double(p.ga_max_k),
                 double(p.ga_stop_after_stagnation) / p.ga_generations,
                 double(p.ga_threshold_for_worse) / p.ga_stop_after_stagnation,
                 double(p.ga_max_excluded), double(p.ga_max_backtrack_attempts_per_node),
                 double(p.ga_max_total_backtracks) };
    }

    // ------------------------------------------------------------------
    // 4. Simulated annealing (+ the SAA sample size of its proxy)
    // ------------------------------------------------------------------
    inline std::vector<Dim> sa_dims() {
        return {
            {"max_iterations", 300, 8000, true, true},
            {"initial_accept_prob", 0.1, 0.9, false, false},
            {"final_temperature_ratio", 0.001, 0.2, false, true},
            {"swap_move_probability", 0.0, 0.7, false, false},
            {"elite_size", 1, 10, true, false},
            {"saa_scenarios", 10, 100, true, false},
        };
    }
    inline SAHeuristicParams decode_sa(const std::vector<double>& v) {
        SAHeuristicParams p;
        p.max_iterations = static_cast<int>(v[0]);
        p.initial_accept_prob = v[1];
        p.final_temperature_ratio = v[2];
        p.swap_move_probability = v[3];
        p.elite_size = static_cast<int>(v[4]);
        p.verbose = false;
        return p;
    }
    inline std::vector<double> sa_start() {
        const SAHeuristicParams p;
        const HeuristicRunnerParams rp;
        return { double(p.max_iterations), p.initial_accept_prob, p.final_temperature_ratio,
                 p.swap_move_probability, double(p.elite_size), double(rp.saa_scenarios) };
    }

    // ------------------------------------------------------------------
    // Reporting
    // ------------------------------------------------------------------
    inline std::string describe(const HeuristicRunnerParams& h) {
        std::ostringstream o;
        o << "// ---- tuned heuristic parameters ----\n";
        o << "params.mrgap_ga_params.population_size = " << h.mrgap_ga_params.population_size << ";\n";
        o << "params.mrgap_ga_params.generations = " << h.mrgap_ga_params.generations << ";\n";
        o << "params.mrgap_ga_params.mutation_rate = " << h.mrgap_ga_params.mutation_rate << ";\n";
        const auto& s = h.scenario_ga_params;
        o << "params.scenario_ga_params.population_size = " << s.population_size << ";\n"
            << "params.scenario_ga_params.generations = " << s.generations << ";\n"
            << "params.scenario_ga_params.mutation_rate = " << s.mutation_rate << ";\n"
            << "params.scenario_ga_params.decrease_rate = " << s.decrease_rate << ";\n"
            << "params.scenario_ga_params.growth_period = " << s.growth_period << ";\n"
            << "params.scenario_ga_params.max_m = " << s.max_m << ";\n"
            << "params.scenario_ga_params.max_k = " << s.max_k << ";\n"
            << "params.scenario_ga_params.stop_after_stagnation = " << s.stop_after_stagnation << ";\n"
            << "params.scenario_ga_params.threshold_for_worse = " << s.threshold_for_worse << ";\n"
            << "params.scenario_ga_params.max_excluded = " << s.max_excluded << ";\n"
            << "params.scenario_ga_params.retries = " << s.retries << ";\n";
        const auto& g = h.ga_params;
        o << "params.ga_params.ga_population_size = " << g.ga_population_size << ";\n"
            << "params.ga_params.ga_generations = " << g.ga_generations << ";\n"
            << "params.ga_params.ga_mutation_rate = " << g.ga_mutation_rate << ";\n"
            << "params.ga_params.ga_decrease_rate = " << g.ga_decrease_rate << ";\n"
            << "params.ga_params.ga_growth_period = " << g.ga_growth_period << ";\n"
            << "params.ga_params.ga_max_m = " << g.ga_max_m << ";\n"
            << "params.ga_params.ga_max_k = " << g.ga_max_k << ";\n"
            << "params.ga_params.ga_stop_after_stagnation = " << g.ga_stop_after_stagnation << ";\n"
            << "params.ga_params.ga_threshold_for_worse = " << g.ga_threshold_for_worse << ";\n"
            << "params.ga_params.ga_max_excluded = " << g.ga_max_excluded << ";\n"
            << "params.ga_params.ga_max_backtrack_attempts_per_node = " << g.ga_max_backtrack_attempts_per_node << ";\n"
            << "params.ga_params.ga_max_total_backtracks = " << g.ga_max_total_backtracks << ";\n";
        const auto& a = h.sa_params;
        o << "params.sa_params.max_iterations = " << a.max_iterations << ";\n"
            << "params.sa_params.initial_accept_prob = " << a.initial_accept_prob << ";\n"
            << "params.sa_params.final_temperature_ratio = " << a.final_temperature_ratio << ";\n"
            << "params.sa_params.swap_move_probability = " << a.swap_move_probability << ";\n"
            << "params.sa_params.elite_size = " << a.elite_size << ";\n"
            << "params.saa_scenarios = " << h.saa_scenarios << ";\n";
        return o.str();
    }

    // ------------------------------------------------------------------
    // Entry point: runs the four tuners and returns the tuned parameters.
    // Call AFTER the thread setup block in main() (uses worker_threads).
    // ------------------------------------------------------------------
    inline HeuristicRunnerParams tune_heuristic_parameters(const Options& opt) {
        const double inf = std::numeric_limits<double>::infinity();
        std::mt19937_64 master_rng(opt.seed);

        // ---- Load instances + exact MRGAP optimum --------------------------------
        std::vector<InstanceData> data;
        data.reserve(opt.instances.size());
        for (const std::string& name : opt.instances) {
            try {
                InstanceData d;
                d.name = name;
                d.inst = read_instance(name);
                d.x_mrgap = solve_mrgap(d.inst);
                const std::vector<int> owner = owner_of_from_x(d.inst, d.x_mrgap);
                d.mrgap_revenue = revenue_of(d.inst, owner);
                data.push_back(std::move(d));
            }
            catch (const std::exception& e) {
                std::cerr << "[tune] skipping '" << name << "': " << e.what() << "\n";
            }
        }
        if (data.empty()) throw std::runtime_error("tune_heuristic_parameters: no usable tuning instance.");

        HeuristicRunnerParams best;   // starts at the library defaults

        // ======================= 1. MRGAP GA ======================================
        {
            auto score = [&](const std::vector<double>& v) {
                const MrgapGAParams p = decode_mrgap(v);
                double gap_sum = 0.0, time_sum = 0.0;
                int n = 0;
                for (std::size_t i = 0; i < data.size(); ++i) {
                    const double opt_val = std::max(1.0, std::abs(data[i].mrgap_revenue));
                    for (int r = 0; r < opt.replicates; ++r) {
                        std::mt19937_64 rng(ga_scenario::mix_seed(opt.seed, 1000 * (i + 1) + r));
                        const auto t0 = Clock::now();
                        double gap;
                        try {
                            const MRGAPHeuristicResult res = solve_mrgap_ga(data[i].inst, rng, p);
                            gap = std::max(0.0, (data[i].mrgap_revenue - res.objective_value) / opt_val);
                        }
                        catch (const std::exception&) { gap = kFailPenalty; }
                        time_sum += since(t0);
                        gap_sum += gap;
                        ++n;
                    }
                }
                return gap_sum / n + opt.time_weight_mrgap * time_sum / n;
                };
            best.mrgap_ga_params = decode_mrgap(tune_parameters("mrgap", mrgap_dims(), mrgap_start(),
                score, opt.evals_mrgap, opt.time_limit_per_tuner_sec, master_rng()));
        }

        // ======================= Build exact-reference cases ======================
        std::vector<XCase> x_cases;
        for (std::size_t i = 0; i < data.size(); ++i) {
            const Instance& inst = data[i].inst;
            std::uniform_int_distribution<int> job_dist(0, inst.nR - 1);
            std::uniform_int_distribution<int> agent_dist(0, inst.nN - 1);
            int found = 0;
            for (int tries = 0; found < opt.cases_per_instance && tries < 40 * opt.cases_per_instance; ++tries) {
                std::vector<int> owner = owner_of_from_x(inst, data[i].x_mrgap);
                const int moves = 1 + static_cast<int>(master_rng() % std::max(1, inst.nR / 3));
                for (int m = 0; m < moves; ++m) owner[job_dist(master_rng)] = agent_dist(master_rng);
                std::vector<std::vector<double>> x = dense_x_from_owner(inst, owner);
                const double Q = exact_recourse(inst, x);
                if (!std::isfinite(Q) || Q <= EPS) continue;   // infeasible or nothing to learn from
                x_cases.push_back({ static_cast<int>(i), std::move(x), std::move(owner), Q });
                ++found;
            }
            if (found == 0) std::cerr << "[tune] no informative x found for '" << data[i].name << "'.\n";
        }
        if (x_cases.empty()) throw std::runtime_error("tune_heuristic_parameters: could not build any x case.");

        std::vector<ScenCase> scen_cases;
        for (const XCase& xc : x_cases) {
            const Instance& inst = data[xc.idx].inst;
            std::vector<std::vector<int>> gammas;
            gammas.push_back(std::vector<int>(inst.nR, 1));   // the relaxed-bound scenario
            std::uniform_real_distribution<double> unit(0.0, 1.0);
            for (int k = 0; k < 2; ++k) {                      // plus sampled scenarios (SAA proxy)
                std::vector<int> g(inst.nR);
                for (int r = 0; r < inst.nR; ++r) g[r] = unit(master_rng) < inst.p[r] ? 1 : 0;
                gammas.push_back(std::move(g));
            }
            for (auto& g : gammas) {
                const double c = exact_scenario_cost(inst, xc.x, g);
                if (std::isfinite(c) && c > EPS) scen_cases.push_back({ xc.idx, xc.owner, g, c });
            }
        }
        std::cout << "\n[tune] " << x_cases.size() << " x-cases, " << scen_cases.size() << " scenario-cases.\n";

        // ======================= 2. Scenario GA ===================================
        if (!scen_cases.empty()) {
            auto score = [&](const std::vector<double>& v) {
                const ga_scenario::Params p = decode_scenario(v);
                double gap_sum = 0.0, time_sum = 0.0;
                int n = 0;
                for (std::size_t c = 0; c < scen_cases.size(); ++c) {
                    const ScenCase& sc = scen_cases[c];
                    for (int r = 0; r < opt.replicates; ++r) {
                        const std::uint64_t seed = ga_scenario::mix_seed(opt.seed + 7, 1000 * (c + 1) + r);
                        const auto t0 = Clock::now();
                        const double q = ga_scenario::solve_scenario(data[sc.idx].inst, sc.owner, sc.gamma, seed, p);
                        time_sum += since(t0);
                        gap_sum += (q == -inf) ? kFailPenalty : std::max(0.0, (q - sc.exact_cost) / sc.exact_cost);
                        ++n;
                    }
                }
                return gap_sum / n + opt.time_weight_scenario * time_sum / n;
                };
            best.scenario_ga_params = decode_scenario(tune_parameters("scenario", scenario_dims(), scenario_start(),
                score, opt.evals_scenario, opt.time_limit_per_tuner_sec, master_rng()));
        }

        // ======================= 3. Node-level GA =================================
        {
            auto score = [&](const std::vector<double>& v) {
                const GAHeuristicParams p = decode_node(v);
                double gap_sum = 0.0, time_sum = 0.0;
                int n = 0;
                for (std::size_t c = 0; c < x_cases.size(); ++c) {
                    const XCase& xc = x_cases[c];
                    const Instance& inst = data[xc.idx].inst;
                    for (int r = 0; r < opt.replicates; ++r) {
                        std::mt19937_64 rng(ga_scenario::mix_seed(opt.seed + 13, 1000 * (c + 1) + r));
                        ScenarioTree tree(inst, xc.x);   // fresh tree per call (nodes are appended)
                        tree.build_levels();
                        ga_recourse::RecourseEstimator estimator(inst, tree);
                        const auto t0 = Clock::now();
                        const double q = estimator.solve(rng, p, false);
                        time_sum += since(t0);
                        gap_sum += (q == -inf) ? kFailPenalty : std::max(0.0, (q - xc.exact_Q) / xc.exact_Q);
                        ++n;
                    }
                }
                return gap_sum / n + opt.time_weight_node * time_sum / n;
                };
            best.ga_params = decode_node(tune_parameters("node_ga", node_dims(), node_start(),
                score, opt.evals_node, opt.time_limit_per_tuner_sec, master_rng()));
        }

        // ======================= 4. Simulated annealing ===========================
        {
            std::map<std::pair<int, std::vector<int>>, double> value_cache;   // exact f(x)-Q(x)
            auto exact_value = [&](int idx, const std::vector<int>& owner) {
                const auto key = std::make_pair(idx, owner);
                auto it = value_cache.find(key);
                if (it != value_cache.end()) return it->second;
                const Instance& inst = data[idx].inst;
                const std::vector<std::vector<double>> x = dense_x_from_owner(inst, owner);
                const double Q = exact_recourse(inst, x);
                const double val = std::isfinite(Q) ? revenue_of(inst, owner) - Q : -inf;
                value_cache[key] = val;
                return val;
                };

            auto score = [&](const std::vector<double>& v) {
                SAHeuristicParams sp = decode_sa(v);
                const int saa_k = static_cast<int>(v[5]);
                double impr_sum = 0.0, time_sum = 0.0;
                int n = 0;
                for (std::size_t i = 0; i < data.size(); ++i) {
                    const Instance& inst = data[i].inst;
                    const double baseline = data[i].mrgap_revenue;   // MRGAP x has Q = 0
                    const std::vector<int> owner0 = owner_of_from_x(inst, data[i].x_mrgap);
                    for (int r = 0; r < opt.replicates; ++r) {
                        std::mt19937_64 rng(ga_scenario::mix_seed(opt.seed + 29, 1000 * (i + 1) + r));

                        // Same proxy construction as run_heuristic().
                        const std::uint64_t scenario_base_seed = rng();
                        double rho_all = 1.0;
                        for (int j = 0; j < inst.nR; ++j) rho_all *= inst.p[j];
                        const std::vector<int> all_ones(inst.nR, 1);
                        std::unordered_map<std::vector<int>, double, OwnerOfHash> proxy_cache;
                        RecourseProxy relaxed_lb = [&](const std::vector<int>& owner) {
                            auto [it, inserted] = proxy_cache.try_emplace(owner, 0.0);
                            if (inserted) {
                                const double c = ga_scenario::solve_scenario(inst, owner, all_ones,
                                    ga_scenario::mix_seed(scenario_base_seed, OwnerOfHash{}(owner)),
                                    best.scenario_ga_params);
                                it->second = (c == -inf) ? c : rho_all * c;
                            }
                            return it->second;
                            };
                        SAAProxy saa(inst, saa_k, rng, best.scenario_ga_params);
                        RecourseProxy proxy = [&](const std::vector<int>& owner) {
                            const double lb = relaxed_lb(owner);
                            if (lb == -inf) return lb;
                            const double q = saa(owner);
                            if (q == -inf) return q;
                            return std::max(q, lb);
                            };
                        RecourseCache cache;
                        cache[owner0] = 0.0;

                        sp.deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                            std::chrono::duration<double>(opt.sa_eval_time_limit_sec));

                        const auto t0 = Clock::now();
                        const SAHeuristicResult res = solve_sa_heuristic(inst, proxy, data[i].x_mrgap,
                            rng, sp, &cache, &relaxed_lb);
                        time_sum += since(t0);

                        // Judge SA's best x AND its elites by the TRUE objective (exact),
                        // exactly as the runner would pick among them. The MRGAP incumbent
                        // is kept unless something strictly better is found.
                        double best_val = baseline;
                        best_val = std::max(best_val, exact_value(static_cast<int>(i), owner_of_from_x(inst, res.x)));
                        for (const auto& e : res.elite_owner_of)
                            best_val = std::max(best_val, exact_value(static_cast<int>(i), e));

                        impr_sum += (best_val - baseline) / std::max(1.0, std::abs(baseline));
                        ++n;
                    }
                }
                return -(impr_sum / n) + opt.time_weight_sa * time_sum / n;
                };

            const std::vector<double> v = tune_parameters("sa", sa_dims(), sa_start(),
                score, opt.evals_sa, opt.time_limit_per_tuner_sec, master_rng());
            best.sa_params = decode_sa(v);
            best.saa_scenarios = static_cast<int>(v[5]);
        }

        // ---- Report -----------------------------------------------------------
        const std::string text = describe(best);
        std::cout << "\n" << text;
        std::filesystem::create_directories("output");
        std::ofstream("output/tuned_heuristic_params.txt") << text;
        return best;
    }

} // namespace tuning

int main() {

    std::vector<std::string> instance_types = {
        "benchmark_2_05_3-",
        "benchmark_2_08_3-",
        "benchmark_2_11_3-",
        "benchmark_3_08_3-",
    };
    int phase = -1; // Change this variable to switch between phases (0, 1, 2, 3, or 4)

    const bool export_models = false;
    const bool active_pruning_condition = true;
    const bool active_warm_start = true;
    const bool report_decomposition_stats = true;
    const double time_limit_seconds_exact = 60 * 60 * 3;
    const double time_limit_seconds_heuristic = 60 * 10;


    const int requested_threads = 0;

    // ======= Thread Setup =======
    	{
    		int t = requested_threads;
    		if (t <= 0) {
    			t = static_cast<int>(std::thread::hardware_concurrency());
    			const int v = env_int("SLURM_CPUS_PER_TASK");
    			if (v > 0) t = v;
    		}
    		t = std::max(1, t);
    		worker_threads = t;          // Parallel tree/GA/Classic LBBD workers
    		master_threads = t;          // Master problem and DE CPLEX threads
    		n_threads = 1;               // Subproblem threads (keep serial for now)
    		collect_decomposition_stats = report_decomposition_stats;   // see decomposition_stats.h
    		std::cout << "Using " << t << " thread(s).\n";
    	}

    HeuristicRunnerParams heuristic_params;          // library defaults
    const bool tune_heuristic = true;                // set false to skip tuning
    if (tune_heuristic) {
        tuning::Options topt;
        topt.instances = { 
            "inst_04_02_10_03_Mixed-1",
            "inst_04_02_10_03_Mixed-2",
            "inst_04_02_10_03_Mixed-3",
            "inst_04_02_10_03_Mixed-4",
            "inst_04_02_10_03_Mixed-5",
            "inst_05_03_20_03_Mixed-1",
            "inst_05_03_20_03_Mixed-2",
            "inst_05_03_20_03_Mixed-3",
            "inst_05_03_20_03_Mixed-4",
            "inst_05_03_20_03_Mixed-5",
            "inst_06_03_15_03_Mixed-1",
            "inst_06_03_15_03_Mixed-2",
            "inst_06_03_15_03_Mixed-3",
            "inst_06_03_15_03_Mixed-4",
            "inst_06_03_15_03_Mixed-5",
        };  // NOT your test instances
        heuristic_params = tuning::tune_heuristic_parameters(topt);
    }

	for (const std::string& type : instance_types) {
		for (int i = 1; i <= 5; ++i) {
			const std::string full_name = type + std::to_string(i);
			std::cout << "\n\n=== Instance: " << full_name << " ===\n";
			try {
                run_heuristic(full_name, heuristic_params, time_limit_seconds_heuristic);
			}
			catch (const std::exception& e) {
				std::cerr << "Exact failed for " << full_name << ": " << e.what() << "\n";
			}
		}
	}

    return 0;
}

// ============================================================================
// CHANGES INSIDE main():
//
//   1) after the "Thread Setup" block:
//
//        HeuristicRunnerParams heuristic_params;          // library defaults
//        const bool tune_heuristic = true;                // set false to skip tuning
//        if (tune_heuristic) {
//            tuning::Options topt;
//            topt.instances = { "benchmark_2_05_3-1", "benchmark_2_05_3-2" };  // NOT your test instances
//            heuristic_params = tuning::tune_heuristic_parameters(topt);
//        }
//
//   2) in the instance loop, replace HeuristicRunnerParams() by heuristic_params:
//
//        run_heuristic(full_name, heuristic_params, time_limit_seconds_heuristic);
//
//   3) run_SAA / other methods are untouched.
// ============================================================================
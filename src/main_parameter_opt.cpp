//// ============================================================================
//// HEURISTIC PARAMETER TUNING + HELD-OUT VALIDATION
//// (drop-in replacement for main.cpp, or copy `namespace tuning` into it)
//// ============================================================================
////
//// DESIGN
////   Four independent tuners, one per component, each with its OWN objective
////   and an EXACT reference (so the score is a true optimality gap, not a
////   noisy heuristic-vs-heuristic comparison):
////
////   1. MRGAP GA      (MrgapGAParams)         gap to solve_mrgap() (CPLEX)
////   2. Scenario GA   (ga_scenario::Params)   gap to a 1-scenario SAARecourse MIP
////   3. Node GA       (GAHeuristicParams)     gap to the exact Q(x) (ClassicLBBDSolver)
////   4. Simulated Annealing (SAHeuristicParams + saa_scenarios)
////                                            improvement of the TRUE objective
////                                            f(x)-Q(x) over the MRGAP start, for the
////                                            x the PIPELINE would actually pick
////
////   They run in dependency order (1 -> 2 -> 3 -> 4). Tuner 4 uses the already
////   tuned scenario GA (SA's proxy is built on it) and node GA (the pipeline
////   re-evaluates SA's candidates with it).
////
////   score (minimised) = quality + time_weight * mean_seconds
////     quality, tuners 1-3 : mean relative gap (each case capped at kFailPenalty)
////     quality, tuner 4    : -mean_improvement + truncation_penalty * P(truncated)
////   Both terms are printed separately at every evaluation, so the effect of the
////   (hand-set) time weights is visible in the log.
////   A call that returns no feasible solution is charged kFailPenalty.
////
////   Optimiser: generic, derivative-free (start at current defaults ->
////   random exploration -> Gaussian local search with shrinking step).
////   Common random numbers: every configuration is evaluated with the SAME
////   seeds. The time budget is enforced BEFORE starting an evaluation, using
////   the mean duration of the evaluations so far.
////
//// CHANGES vs. THE PREVIOUS VERSION
////   * SA tuner budget: runs on an evenly spaced SUBSET of the tuning instances
////     with fewer replicates, a shorter per-run deadline, and its own time
////     limit; the optimiser no longer starts an evaluation it cannot finish.
////   * SA deadline is now a CONSTRAINT: a run cut short by the deadline ends
////     hot (the cooling schedule is derived from max_iterations), so it is
////     charged `sa_truncation_penalty` instead of silently rewarding small
////     max_iterations.
////   * SA scoring mirrors run_heuristic(): SA's best x and its elites are
////     evaluated with the node GA (strong version), the best GA-estimated one
////     is selected, and THAT x is scored with the exact objective. The GA
////     evaluation time is charged, so elite_size is no longer free.
////   * max_m / max_k are tuned as fractions of the growth schedule's reach
////     (1 + (generations-1)/growth_period), so no dimension is dead; the memo
////     is keyed on the EFFECTIVE parameters, so equivalent configurations are
////     not re-evaluated.
////   * Per-case gaps are capped (tiny denominators can't dominate the mean).
////   * x-cases for tuners 2/3 mix random perturbations with revenue-biased ones
////     (closer to what SA actually visits).
////   * validate_and_select(): re-runs run_heuristic() with DEFAULT vs TUNED
////     parameters on held-out instances, against the NLBBD optimum, with fresh
////     seeds, and keeps the tuned set only if it is really better.
////
//// NOT TUNED: MrgapGAParams only exposes population / generations / mutation;
//// tuning its other GA settings requires exposing them in ga_mrgap.h/.cpp.
////
//// USE small/medium instances (nR small enough that exact Q(x) is cheap) that
//// are DISJOINT from the instances you report results on. Validation instances
//// must be disjoint from both the tuning and the reported instances.
//// ============================================================================
//
//#include "../include/read_instance.h"
//#include "../include/mrgap.h"
//#include "../include/ga_mrgap.h"
//#include "../include/ga_scenario.h"
//#include "../include/ga_heuristic.h"
//#include "../include/sa_heuristic.h"
//#include "../include/saa_proxy.h"
//#include "../include/saa_recourse.h"
//#include "../include/scenario_tree.h"
//#include "../include/classic_lbbd_solver.h"
//#include "../include/nlbbd_runner.h"
//#include "../include/sa_ga_runner.h"
//#include "../include/constants.h"
//#include "../include/parallel_for.h"
//#include <vector>
//#include <string>
//#include <iostream>
//#include <algorithm>
//#include <cstdint>
//#include <cstdlib>
//#include <thread>
//#include <functional>
//#include <map>
//#include <random>
//#include <cmath>
//#include <chrono>
//#include <fstream>
//#include <sstream>
//#include <filesystem>
//#include <limits>
//#include <stdexcept>
//#include <unordered_map>
//
//// ============================================================================
//// env_int: Read an integer environment variable (0 if unset or invalid).
//// Uses _dupenv_s on Windows/MSVC to avoid the C4996 warning from getenv.
//// ============================================================================
//static int env_int(const char* name) {
//#ifdef _WIN32
//    char* buffer = nullptr;
//    size_t length = 0;
//    int value = 0;
//    if (_dupenv_s(&buffer, &length, name) == 0 && buffer != nullptr) {
//        value = std::atoi(buffer);
//        std::free(buffer);
//    }
//    return value;
//#else
//    const char* text = std::getenv(name);
//    return text ? std::atoi(text) : 0;
//#endif
//}
//
//namespace tuning {
//
//    using Clock = std::chrono::steady_clock;
//    constexpr double kFailPenalty = 2.0;   // gap charged when a heuristic finds nothing feasible
//
//    struct Options {
//        std::vector<std::string> instances;             // tuning instances (NOT the test instances)
//        std::vector<std::string> validation_instances;  // held-out instances (NOT tuning, NOT test); empty = skip validation
//        int cases_per_instance = 3;              // perturbed x's per instance (node / scenario tuners)
//        int replicates = 3;                      // seeds per case (common random numbers)
//        int evals_mrgap = 40;
//        int evals_scenario = 60;
//        int evals_node = 40;
//        int evals_sa = 30;
//
//        // --- Node GA tuner (tuner 3): smaller evaluation + its own time budget ---
//        int node_cases_per_instance = 2;            // x-cases per instance used by tuner 3 (<= cases_per_instance)
//        int node_replicates = 1;                    // seeds per case in tuner 3
//        double time_limit_node_sec = 7200.0;        // own wall-clock cap for tuner 3 (<= 0: none)
//        double time_limit_per_tuner_sec = 1800.0;   // wall clock cap per tuner 1-3 (<= 0: none)
//
//        // --- SA tuner (the expensive one) ---
//        double time_limit_sa_sec = 3600.0;          // wall clock cap for tuner 4
//        int sa_max_instances = 4;                   // evenly spaced subset of `instances`
//        int sa_replicates = 2;
//        double sa_eval_time_limit_sec = 10.0;       // deadline of ONE SA run; runs hitting it are penalised
//        double sa_truncation_penalty = 0.05;        // quality charged per fully-truncated run (averaged)
//
//        // How much one second of runtime is worth, in units of the quality term.
//        double time_weight_mrgap = 0.05;
//        double time_weight_scenario = 1.0;
//        double time_weight_node = 0.02;
//        double time_weight_sa = 0.0005;
//
//        // --- Held-out validation ---
//        int validation_replicates = 2;
//        double validation_time_limit_sec = 120.0;        // per run_heuristic() call
//        double validation_exact_time_limit_sec = 1800.0; // per NLBBD reference solve
//        double validation_tolerance = 1e-3;              // tuned must beat defaults by more than this gap
//
//        std::uint64_t seed = 12345;
//    };
//
//    // ------------------------------------------------------------------
//    // Generic optimiser
//    // ------------------------------------------------------------------
//    struct Dim {
//        const char* name;
//        double lo, hi;
//        bool is_int = false;
//        bool log_scale = false;
//    };
//
//    struct Score {
//        double quality = 0.0;   // gap / negative improvement / ...
//        double seconds = 0.0;   // mean runtime of one call
//    };
//    using ScoreFn = std::function<Score(const std::vector<double>&)>;
//    using CanonFn = std::function<std::vector<double>(const std::vector<double>&)>;
//
//    inline double decode_dim(const Dim& d, double u) {
//        double v = d.log_scale
//            ? std::exp(std::log(d.lo) + u * (std::log(d.hi) - std::log(d.lo)))
//            : d.lo + u * (d.hi - d.lo);
//        if (d.is_int) v = std::round(v);
//        return std::min(d.hi, std::max(d.lo, v));
//    }
//
//    inline double encode_dim(const Dim& d, double v) {
//        v = std::min(d.hi, std::max(d.lo, v));
//        const double u = d.log_scale
//            ? (std::log(v) - std::log(d.lo)) / (std::log(d.hi) - std::log(d.lo))
//            : (v - d.lo) / (d.hi - d.lo);
//        return std::min(1.0, std::max(0.0, u));
//    }
//
//    inline double since(const Clock::time_point& t0) {
//        return std::chrono::duration<double>(Clock::now() - t0).count();
//    }
//
//    // Returns the best decoded parameter vector found.
//    // `canonical` (optional) maps a decoded vector to the EFFECTIVE parameters;
//    // it is the memo key, so configurations that behave identically are only
//    // evaluated once.
//    inline std::vector<double> tune_parameters(const std::string& label,
//        const std::vector<Dim>& dims, const std::vector<double>& start_values,
//        const ScoreFn& score_fn, double time_weight,
//        int max_evals, double time_limit_sec, std::uint64_t seed,
//        const CanonFn& canonical = nullptr) {
//
//        const std::size_t D = dims.size();
//        std::mt19937_64 rng(seed);
//        std::uniform_real_distribution<double> unit(0.0, 1.0);
//        std::normal_distribution<double> gauss(0.0, 1.0);
//        std::map<std::vector<double>, double> memo;
//        int evals = 0;
//        double total_eval_sec = 0.0;
//        const auto t0 = Clock::now();
//
//        auto decode = [&](const std::vector<double>& u) {
//            std::vector<double> v(D);
//            for (std::size_t d = 0; d < D; ++d) v[d] = decode_dim(dims[d], u[d]);
//            return v;
//            };
//
//        // Never START an evaluation that is expected to overshoot the limit
//        // (expected duration = mean of the evaluations so far).
//        auto budget_left = [&]() {
//            if (evals >= max_evals) return false;
//            if (time_limit_sec <= 0.0) return true;
//            const double expected = evals > 0 ? total_eval_sec / evals : 0.0;
//            return since(t0) + expected <= time_limit_sec;
//            };
//
//        std::vector<double> best_u(D);
//        for (std::size_t d = 0; d < D; ++d) best_u[d] = encode_dim(dims[d], start_values[d]);
//        double best_score = std::numeric_limits<double>::infinity();
//
//        // Returns true iff the point was new AND improved the incumbent.
//        auto try_point = [&](const std::vector<double>& u) -> bool {
//            const std::vector<double> v = decode(u);
//            const std::vector<double> key = canonical ? canonical(v) : v;
//            if (memo.count(key)) return false;
//
//            const auto te = Clock::now();
//            const Score sc = score_fn(v);
//            total_eval_sec += since(te);
//
//            double s = sc.quality + time_weight * sc.seconds;
//            if (!std::isfinite(s)) s = 1e9;
//            memo[key] = s;
//            ++evals;
//            const bool improved = s < best_score;
//            if (improved) { best_score = s; best_u = u; }
//            std::cout << "[tune:" << label << "] eval " << evals << "/" << max_evals
//                << "  score = " << s << " (quality " << sc.quality << " + "
//                << time_weight << " * " << sc.seconds << "s)"
//                << "  best = " << best_score
//                << "  [" << since(te) << "s, " << since(t0) << "s total]"
//                << (improved ? "  *" : "") << "\n";
//            return improved;
//            };
//
//        std::cout << "\n[tune:" << label << "] starting from the current defaults\n";
//        try_point(best_u);   // the defaults are always the first candidate
//
//        // Phase 1: random exploration (about a third of the budget).
//        const int n_random = std::max(1, max_evals / 3) - 1;
//        for (int i = 0; i < n_random && budget_left(); ++i) {
//            std::vector<double> u(D);
//            for (std::size_t d = 0; d < D; ++d) u[d] = unit(rng);
//            try_point(u);
//        }
//
//        // Phase 2: local search around the incumbent, step shrinks on stalls.
//        double sigma = 0.25;
//        int stall = 0;
//        for (int iter = 0; iter < 50 * std::max(1, max_evals) && budget_left(); ++iter) {
//            std::vector<double> u = best_u;
//            bool changed = false;
//            const double p_change = std::max(0.3, 1.0 / static_cast<double>(D));
//            for (std::size_t d = 0; d < D; ++d) {
//                if (unit(rng) < p_change) {
//                    u[d] = std::min(1.0, std::max(0.0, u[d] + sigma * gauss(rng)));
//                    changed = true;
//                }
//            }
//            if (!changed) {
//                const std::size_t d = rng() % D;
//                u[d] = std::min(1.0, std::max(0.0, u[d] + sigma * gauss(rng)));
//            }
//            if (try_point(u)) stall = 0;
//            else if (++stall >= 5) { sigma = std::max(0.03, sigma * 0.6); stall = 0; }
//        }
//
//        const std::vector<double> best = decode(best_u);
//        std::cout << "[tune:" << label << "] DONE  best score = " << best_score
//            << "  (" << evals << " evaluations, " << since(t0) << "s"
//            << (evals < max_evals ? ", stopped by the time budget / search exhausted" : "") << ")\n";
//        for (std::size_t d = 0; d < D; ++d)
//            std::cout << "    " << dims[d].name << " = " << best[d] << "\n";
//        return best;
//    }
//
//    // ------------------------------------------------------------------
//    // Shared helpers
//    // ------------------------------------------------------------------
//    inline void derive_stagnation(int generations, double stop_frac, double worse_frac,
//        int& stop, int& worse) {
//        stop = std::clamp(static_cast<int>(std::lround(stop_frac * generations)), 2, std::max(2, generations - 1));
//        worse = std::clamp(static_cast<int>(std::lround(worse_frac * stop)), 1, std::max(1, stop - 1));
//    }
//
//    // m and k grow as 1 + generation / growth_period, so they never exceed this.
//    inline int growth_reach(int generations, int growth_period) {
//        return 1 + (generations - 1) / std::max(1, growth_period);
//    }
//
//    // max_m / max_k as fractions of the reachable range: no dead dimension.
//    inline void derive_growth_caps(int generations, int growth_period, double m_frac, double k_frac,
//        int max_m_cap, int max_k_cap, int& max_m, int& max_k) {
//        const int reach = growth_reach(generations, growth_period);
//        max_m = std::clamp(static_cast<int>(std::lround(m_frac * reach)), 1, max_m_cap);
//        max_k = std::clamp(static_cast<int>(std::lround(k_frac * reach)), 1, max_k_cap);
//    }
//
//    inline double cap_fraction(int cap, int generations, int growth_period) {
//        return std::clamp(static_cast<double>(cap) / growth_reach(generations, growth_period), 0.2, 1.0);
//    }
//
//    inline double revenue_of(const Instance& inst, const std::vector<int>& owner) {
//        double rev = 0.0;
//        for (int r = 0; r < inst.nR; ++r) rev += inst.a[owner[r]][r];
//        return rev;
//    }
//
//    // Exact Q(x) via the classic per-branch MIPs; -inf if infeasible.
//    inline double exact_recourse(const Instance& inst, const std::vector<std::vector<double>>& x) {
//        ScenarioTree tree(inst, x);
//        tree.build_levels();
//        const int branches = static_cast<int>(tree.expand_level(0, { -1 }).size());
//        ClassicLBBDSolver solver(inst);
//        solver.set_aggregate_trivial_paths(true);
//        const ClassicLBBDResult r = solver.solve(x, branches);
//        return r.any_infeasible ? -std::numeric_limits<double>::infinity() : r.recourse_cost;
//    }
//
//    // Exact (unweighted) reallocation cost of ONE scenario gamma; -inf if infeasible.
//    inline double exact_scenario_cost(const Instance& inst, const std::vector<std::vector<double>>& x,
//        const std::vector<int>& gamma) {
//        SAASample sample;
//        sample.gamma = { gamma };
//        sample.weight = { 1.0 };
//        SAARecourse saa(inst, x, sample);
//        saa.build();
//        if (!saa.solve()) return -std::numeric_limits<double>::infinity();
//        return saa.get_solution().recourse_cost;
//    }
//
//    // Same "strong" node-GA setting run_heuristic() uses for its TRUE evaluations.
//    inline GAHeuristicParams strong_version(GAHeuristicParams p) {
//        p.ga_population_size *= 2;
//        p.ga_generations *= 2;
//        p.ga_max_total_backtracks *= 2;
//        return p;
//    }
//
//    // One random neighbour-ish owner vector. revenue_biased moves pull a job
//    // towards its highest-revenue agent (what SA drifts towards), which pushes
//    // agents to their capacity limits and creates informative recourse cases.
//    inline std::vector<int> perturb_owner(const Instance& inst, std::vector<int> owner,
//        bool revenue_biased, std::mt19937_64& rng) {
//        std::uniform_int_distribution<int> job_dist(0, inst.nR - 1);
//        std::uniform_int_distribution<int> agent_dist(0, inst.nN - 1);
//        std::uniform_real_distribution<double> unit(0.0, 1.0);
//        const int max_moves = std::max(1, revenue_biased ? inst.nR / 2 : inst.nR / 3);
//        const int moves = 1 + static_cast<int>(rng() % static_cast<std::uint64_t>(max_moves));
//        for (int m = 0; m < moves; ++m) {
//            const int r = job_dist(rng);
//            int to = agent_dist(rng);
//            if (revenue_biased && unit(rng) < 0.7) {
//                int best = owner[r];
//                for (int a = 0; a < inst.nN; ++a)
//                    if (inst.a[a][r] > inst.a[best][r]) best = a;
//                to = best;
//            }
//            owner[r] = to;
//        }
//        return owner;
//    }
//
//    struct InstanceData {
//        std::string name;
//        Instance inst;
//        std::vector<std::vector<double>> x_mrgap;   // exact MRGAP optimum (CPLEX)
//        double mrgap_revenue = 0.0;
//    };
//
//    struct XCase {          // a first-stage x with a known exact Q(x)
//        int idx;
//        std::vector<std::vector<double>> x;
//        std::vector<int> owner;
//        double exact_Q;
//        bool biased = false;   // revenue-biased perturbation (vs random)
//    };
//
//    struct ScenCase {       // one (owner, gamma) with a known exact cost
//        int idx;
//        std::vector<int> owner;
//        std::vector<int> gamma;
//        double exact_cost;
//    };
//
//    // ------------------------------------------------------------------
//    // Parallel evaluation of the node GA against the exact (CPLEX) Q(x)
//    // ------------------------------------------------------------------
//    // While alive, worker_threads == 1 so the GA's own parallel_for is serial;
//    // `outer` (the original value) is then used as the thread count of the
//    // OUTER parallel_for over (case, replicate) pairs.
//    struct InnerSerial {
//        int outer;
//        InnerSerial() : outer(std::max(1, worker_threads)) { worker_threads = 1; }
//        ~InnerSerial() { worker_threads = outer; }
//    };
//
//    struct CaseResult {
//        double mean_Q = 0.0;     // mean GA estimate over feasible replicates (NaN if none)
//        double mean_gap = 0.0;   // mean relative gap to exact Q (failures charged kFailPenalty)
//        double mean_sec = 0.0;   // mean wall time of ONE (single-threaded) GA call
//        int fails = 0;
//    };
//
//    // Runs the node GA on every x-case (cases x replicates in parallel) and
//    // compares with the exact Q(x) computed by CPLEX (XCase::exact_Q).
//    inline std::vector<CaseResult> run_node_cases(const std::vector<InstanceData>& data,
//        const std::vector<XCase>& cases, const GAHeuristicParams& p, int replicates, std::uint64_t seed) {
//
//        const double inf = std::numeric_limits<double>::infinity();
//        const int R = std::max(1, replicates);
//        const int total = static_cast<int>(cases.size()) * R;
//        std::vector<double> q(total, inf), sec(total, 0.0);
//
//        {
//            InnerSerial guard;
//            parallel_for(total, [&](int k) {
//                const std::size_t c = static_cast<std::size_t>(k / R);
//                const int r = k % R;
//                const XCase& xc = cases[c];
//                const Instance& inst = data[xc.idx].inst;
//                std::mt19937_64 rng(ga_scenario::mix_seed(seed + 13, 1000 * (c + 1) + r));
//                ScenarioTree tree(inst, xc.x);   // private tree per call (nodes are appended)
//                tree.build_levels();
//                ga_recourse::RecourseEstimator estimator(inst, tree);
//                const auto t0 = Clock::now();
//                const double v = estimator.solve(rng, p, false);
//                sec[k] = since(t0);
//                q[k] = (v == -inf) ? inf : v;    // +inf marks a failed (infeasible) run
//                }, guard.outer);
//        }
//
//        std::vector<CaseResult> out(cases.size());
//        for (std::size_t c = 0; c < cases.size(); ++c) {
//            CaseResult& cr = out[c];
//            int ok = 0;
//            double q_sum = 0.0;
//            for (int r = 0; r < R; ++r) {
//                const int k = static_cast<int>(c) * R + r;
//                cr.mean_sec += sec[k] / R;
//                if (!std::isfinite(q[k])) { cr.mean_gap += kFailPenalty / R; ++cr.fails; continue; }
//                q_sum += q[k];
//                cr.mean_gap += std::min(kFailPenalty,
//                    std::max(0.0, (q[k] - cases[c].exact_Q) / cases[c].exact_Q)) / R;
//                ++ok;
//            }
//            cr.mean_Q = ok ? q_sum / ok : std::numeric_limits<double>::quiet_NaN();
//        }
//        return out;
//    }
//
//    // Logs which instances / x-cases the parameters are fitted on.
//    inline void print_tuning_set(const std::vector<InstanceData>& data,
//        const std::vector<XCase>& x_cases, const std::vector<ScenCase>& scen_cases) {
//        std::ostringstream o;
//        o << "\n==================== TUNING SET (parameters are fitted on these) ====================\n";
//        for (std::size_t i = 0; i < data.size(); ++i) {
//            const Instance& in = data[i].inst;
//            o << ">> INSTANCE " << data[i].name << "  (nN=" << in.nN << ", nR=" << in.nR
//                << ", nH=" << in.nH << ", nT=" << in.nT << ")  MRGAP revenue = " << data[i].mrgap_revenue << "\n";
//            int n = 0;
//            for (const XCase& xc : x_cases) {
//                if (xc.idx != static_cast<int>(i)) continue;
//                o << "     x-case " << ++n << (xc.biased ? " [revenue-biased]" : " [random]         ")
//                    << "  exact Q(x) (CPLEX) = " << xc.exact_Q << "\n";
//            }
//            int s = 0;
//            for (const ScenCase& sc : scen_cases)
//                if (sc.idx == static_cast<int>(i)) ++s;
//            o << "     scenario-cases: " << s << "\n";
//        }
//        o << "=====================================================================================\n";
//        std::cout << o.str();
//        std::filesystem::create_directories("output");
//        std::ofstream("output/tuning_cases.txt") << o.str();
//    }
//
//    // Per-case table: exact CPLEX Q vs GA Q, for one parameter set (CSV + console).
//    inline void write_node_comparison(const std::string& path, const std::string& label,
//        const std::vector<InstanceData>& data, const std::vector<XCase>& cases,
//        const std::vector<CaseResult>& res, bool append) {
//        std::filesystem::create_directories("output");
//        std::ofstream f(path, append ? std::ios::app : std::ios::trunc);
//        if (!append) f << "params,instance,case,biased,exact_Q,ga_Q,gap,sec,fails\n";
//        for (std::size_t c = 0; c < cases.size(); ++c) {
//            f << label << "," << data[cases[c].idx].name << "," << c << "," << cases[c].biased << ","
//                << cases[c].exact_Q << "," << res[c].mean_Q << "," << res[c].mean_gap << ","
//                << res[c].mean_sec << "," << res[c].fails << "\n";
//            std::cout << "  [" << label << "] " << data[cases[c].idx].name << " case " << c
//                << ": exact Q = " << cases[c].exact_Q << ", GA Q = " << res[c].mean_Q
//                << ", gap = " << res[c].mean_gap << ", " << res[c].mean_sec << "s\n";
//        }
//    }
//
//    // ------------------------------------------------------------------
//    // 1. MRGAP GA
//    // ------------------------------------------------------------------
//    inline std::vector<Dim> mrgap_dims() {
//        return {
//            {"population_size", 10, 100, true, false},
//            {"generations",     50, 1000, true, true},
//            {"mutation_rate",   0.05, 0.5, false, false},
//        };
//    }
//    inline MrgapGAParams decode_mrgap(const std::vector<double>& v) {
//        MrgapGAParams p;
//        p.population_size = static_cast<int>(v[0]);
//        p.generations = static_cast<int>(v[1]);
//        p.mutation_rate = v[2];
//        p.verbose = false;
//        return p;
//    }
//    inline std::vector<double> mrgap_start() {
//        const MrgapGAParams p;
//        return { double(p.population_size), double(p.generations), p.mutation_rate };
//    }
//
//    // ------------------------------------------------------------------
//    // 2. Scenario GA (ga_scenario::Params)
//    //    v = pop, gens, mut, decrease, growth_period, m_frac, k_frac,
//    //        stagnation_frac, worse_frac, max_excluded, retries
//    // ------------------------------------------------------------------
//    inline std::vector<Dim> scenario_dims() {
//        return {
//            {"population_size", 5, 40, true, false},
//            {"generations", 10, 60, true, false},
//            {"mutation_rate", 0.05, 0.5, false, false},
//            {"decrease_rate", 0.005, 0.1, false, true},
//            {"growth_period", 2, 10, true, false},
//            {"max_m_fraction", 0.2, 1.0, false, false},
//            {"max_k_fraction", 0.2, 1.0, false, false},
//            {"stagnation_fraction", 0.2, 0.8, false, false},
//            {"worse_fraction", 0.2, 0.8, false, false},
//            {"max_excluded", 10, 80, true, false},
//            {"retries", 0, 4, true, false},
//        };
//    }
//    inline ga_scenario::Params decode_scenario(const std::vector<double>& v) {
//        ga_scenario::Params p;
//        p.population_size = static_cast<int>(v[0]);
//        p.generations = static_cast<int>(v[1]);
//        p.mutation_rate = v[2];
//        p.decrease_rate = v[3];
//        p.growth_period = static_cast<int>(v[4]);
//        derive_growth_caps(p.generations, p.growth_period, v[5], v[6], 6, 4, p.max_m, p.max_k);
//        derive_stagnation(p.generations, v[7], v[8], p.stop_after_stagnation, p.threshold_for_worse);
//        p.max_excluded = static_cast<std::size_t>(v[9]);
//        p.retries = static_cast<int>(v[10]);
//        return p;
//    }
//    inline std::vector<double> canonical_scenario(const std::vector<double>& v) {
//        const ga_scenario::Params p = decode_scenario(v);
//        return { double(p.population_size), double(p.generations), p.mutation_rate, p.decrease_rate,
//                 double(p.growth_period), double(p.max_m), double(p.max_k),
//                 double(p.stop_after_stagnation), double(p.threshold_for_worse),
//                 double(p.max_excluded), double(p.retries) };
//    }
//    inline std::vector<double> scenario_start() {
//        const ga_scenario::Params p;
//        return { double(p.population_size), double(p.generations), p.mutation_rate, p.decrease_rate,
//                 double(p.growth_period),
//                 cap_fraction(p.max_m, p.generations, p.growth_period),
//                 cap_fraction(p.max_k, p.generations, p.growth_period),
//                 double(p.stop_after_stagnation) / p.generations,
//                 double(p.threshold_for_worse) / p.stop_after_stagnation,
//                 double(p.max_excluded), double(p.retries) };
//    }
//
//    // ------------------------------------------------------------------
//    // 3. Node-level GA (GAHeuristicParams)
//    //    v = pop, gens, mut, decrease, growth_period, m_frac, k_frac,
//    //        stagnation_frac, worse_frac, max_excluded, backtrack_attempts, total_backtracks
//    // ------------------------------------------------------------------
//    inline std::vector<Dim> node_dims() {
//        return {
//            {"ga_population_size", 10, 40, true, false},
//            {"ga_generations", 15, 80, true, false},
//            {"ga_mutation_rate", 0.05, 0.5, false, false},
//            {"ga_decrease_rate", 0.005, 0.1, false, true},
//            {"ga_growth_period", 2, 10, true, false},
//            {"ga_max_m_fraction", 0.2, 1.0, false, false},
//            {"ga_max_k_fraction", 0.2, 1.0, false, false},
//            {"stagnation_fraction", 0.2, 0.8, false, false},
//            {"worse_fraction", 0.2, 0.8, false, false},
//            {"ga_max_excluded", 10, 80, true, false},
//            {"ga_max_backtrack_attempts_per_node", 1, 6, true, false},
//            {"ga_max_total_backtracks", 10, 150, true, false},
//        };
//    }
//    inline GAHeuristicParams decode_node(const std::vector<double>& v) {
//        GAHeuristicParams p;
//        p.ga_population_size = static_cast<int>(v[0]);
//        p.ga_generations = static_cast<int>(v[1]);
//        p.ga_mutation_rate = v[2];
//        p.ga_decrease_rate = v[3];
//        p.ga_growth_period = static_cast<int>(v[4]);
//        derive_growth_caps(p.ga_generations, p.ga_growth_period, v[5], v[6], 6, 4, p.ga_max_m, p.ga_max_k);
//        derive_stagnation(p.ga_generations, v[7], v[8], p.ga_stop_after_stagnation, p.ga_threshold_for_worse);
//        p.ga_max_excluded = static_cast<std::size_t>(v[9]);
//        p.ga_max_backtrack_attempts_per_node = static_cast<int>(v[10]);
//        p.ga_max_total_backtracks = static_cast<int>(v[11]);
//        p.ga_aggregate_trivial_paths = true;
//        return p;
//    }
//    inline std::vector<double> canonical_node(const std::vector<double>& v) {
//        const GAHeuristicParams p = decode_node(v);
//        return { double(p.ga_population_size), double(p.ga_generations), p.ga_mutation_rate, p.ga_decrease_rate,
//                 double(p.ga_growth_period), double(p.ga_max_m), double(p.ga_max_k),
//                 double(p.ga_stop_after_stagnation), double(p.ga_threshold_for_worse),
//                 double(p.ga_max_excluded), double(p.ga_max_backtrack_attempts_per_node),
//                 double(p.ga_max_total_backtracks) };
//    }
//    inline std::vector<double> node_start() {
//        const GAHeuristicParams p;
//        return { double(p.ga_population_size), double(p.ga_generations), p.ga_mutation_rate, p.ga_decrease_rate,
//                 double(p.ga_growth_period),
//                 cap_fraction(p.ga_max_m, p.ga_generations, p.ga_growth_period),
//                 cap_fraction(p.ga_max_k, p.ga_generations, p.ga_growth_period),
//                 double(p.ga_stop_after_stagnation) / p.ga_generations,
//                 double(p.ga_threshold_for_worse) / p.ga_stop_after_stagnation,
//                 double(p.ga_max_excluded), double(p.ga_max_backtrack_attempts_per_node),
//                 double(p.ga_max_total_backtracks) };
//    }
//
//    // ------------------------------------------------------------------
//    // 4. Simulated annealing (+ the SAA sample size of its proxy)
//    // ------------------------------------------------------------------
//    inline std::vector<Dim> sa_dims() {
//        return {
//            {"max_iterations", 300, 8000, true, true},
//            {"initial_accept_prob", 0.1, 0.9, false, false},
//            {"final_temperature_ratio", 0.001, 0.2, false, true},
//            {"swap_move_probability", 0.0, 0.7, false, false},
//            {"elite_size", 1, 10, true, false},
//            {"saa_scenarios", 10, 100, true, false},
//        };
//    }
//    inline SAHeuristicParams decode_sa(const std::vector<double>& v) {
//        SAHeuristicParams p;
//        p.max_iterations = static_cast<int>(v[0]);
//        p.initial_accept_prob = v[1];
//        p.final_temperature_ratio = v[2];
//        p.swap_move_probability = v[3];
//        p.elite_size = static_cast<int>(v[4]);
//        p.verbose = false;
//        return p;
//    }
//    inline std::vector<double> sa_start() {
//        const SAHeuristicParams p;
//        const HeuristicRunnerParams rp;
//        return { double(p.max_iterations), p.initial_accept_prob, p.final_temperature_ratio,
//                 p.swap_move_probability, double(p.elite_size), double(rp.saa_scenarios) };
//    }
//
//    // ------------------------------------------------------------------
//    // Reporting
//    // ------------------------------------------------------------------
//    inline std::string describe(const HeuristicRunnerParams& h) {
//        std::ostringstream o;
//        o << "// ---- tuned heuristic parameters ----\n";
//        o << "params.mrgap_ga_params.population_size = " << h.mrgap_ga_params.population_size << ";\n";
//        o << "params.mrgap_ga_params.generations = " << h.mrgap_ga_params.generations << ";\n";
//        o << "params.mrgap_ga_params.mutation_rate = " << h.mrgap_ga_params.mutation_rate << ";\n";
//        const auto& s = h.scenario_ga_params;
//        o << "params.scenario_ga_params.population_size = " << s.population_size << ";\n"
//            << "params.scenario_ga_params.generations = " << s.generations << ";\n"
//            << "params.scenario_ga_params.mutation_rate = " << s.mutation_rate << ";\n"
//            << "params.scenario_ga_params.decrease_rate = " << s.decrease_rate << ";\n"
//            << "params.scenario_ga_params.growth_period = " << s.growth_period << ";\n"
//            << "params.scenario_ga_params.max_m = " << s.max_m << ";\n"
//            << "params.scenario_ga_params.max_k = " << s.max_k << ";\n"
//            << "params.scenario_ga_params.stop_after_stagnation = " << s.stop_after_stagnation << ";\n"
//            << "params.scenario_ga_params.threshold_for_worse = " << s.threshold_for_worse << ";\n"
//            << "params.scenario_ga_params.max_excluded = " << s.max_excluded << ";\n"
//            << "params.scenario_ga_params.retries = " << s.retries << ";\n";
//        const auto& g = h.ga_params;
//        o << "params.ga_params.ga_population_size = " << g.ga_population_size << ";\n"
//            << "params.ga_params.ga_generations = " << g.ga_generations << ";\n"
//            << "params.ga_params.ga_mutation_rate = " << g.ga_mutation_rate << ";\n"
//            << "params.ga_params.ga_decrease_rate = " << g.ga_decrease_rate << ";\n"
//            << "params.ga_params.ga_growth_period = " << g.ga_growth_period << ";\n"
//            << "params.ga_params.ga_max_m = " << g.ga_max_m << ";\n"
//            << "params.ga_params.ga_max_k = " << g.ga_max_k << ";\n"
//            << "params.ga_params.ga_stop_after_stagnation = " << g.ga_stop_after_stagnation << ";\n"
//            << "params.ga_params.ga_threshold_for_worse = " << g.ga_threshold_for_worse << ";\n"
//            << "params.ga_params.ga_max_excluded = " << g.ga_max_excluded << ";\n"
//            << "params.ga_params.ga_max_backtrack_attempts_per_node = " << g.ga_max_backtrack_attempts_per_node << ";\n"
//            << "params.ga_params.ga_max_total_backtracks = " << g.ga_max_total_backtracks << ";\n";
//        const auto& a = h.sa_params;
//        o << "params.sa_params.max_iterations = " << a.max_iterations << ";\n"
//            << "params.sa_params.initial_accept_prob = " << a.initial_accept_prob << ";\n"
//            << "params.sa_params.final_temperature_ratio = " << a.final_temperature_ratio << ";\n"
//            << "params.sa_params.swap_move_probability = " << a.swap_move_probability << ";\n"
//            << "params.sa_params.elite_size = " << a.elite_size << ";\n"
//            << "params.saa_scenarios = " << h.saa_scenarios << ";\n";
//        return o.str();
//    }
//
//    // ------------------------------------------------------------------
//    // Entry point: runs the four tuners and returns the tuned parameters.
//    // Call AFTER the thread setup block in main() (uses worker_threads).
//    // ------------------------------------------------------------------
//    inline HeuristicRunnerParams tune_heuristic_parameters(const Options& opt) {
//        const double inf = std::numeric_limits<double>::infinity();
//        std::mt19937_64 master_rng(opt.seed);
//
//        // ---- Load instances + exact MRGAP optimum --------------------------------
//        std::vector<InstanceData> data;
//        data.reserve(opt.instances.size());
//        for (const std::string& name : opt.instances) {
//            try {
//                InstanceData d;
//                d.name = name;
//                d.inst = read_instance(name);
//                d.x_mrgap = solve_mrgap(d.inst);
//                const std::vector<int> owner = owner_of_from_x(d.inst, d.x_mrgap);
//                d.mrgap_revenue = revenue_of(d.inst, owner);
//                data.push_back(std::move(d));
//            }
//            catch (const std::exception& e) {
//                std::cerr << "[tune] skipping '" << name << "': " << e.what() << "\n";
//            }
//        }
//        if (data.empty()) throw std::runtime_error("tune_heuristic_parameters: no usable tuning instance.");
//
//        HeuristicRunnerParams best;   // starts at the library defaults
//
//        // ======================= 1. MRGAP GA ======================================
//        {
//            auto score = [&](const std::vector<double>& v) -> Score {
//                const MrgapGAParams p = decode_mrgap(v);
//                double gap_sum = 0.0, time_sum = 0.0;
//                int n = 0;
//                for (std::size_t i = 0; i < data.size(); ++i) {
//                    const double opt_val = std::max(1.0, std::abs(data[i].mrgap_revenue));
//                    for (int r = 0; r < opt.replicates; ++r) {
//                        std::mt19937_64 rng(ga_scenario::mix_seed(opt.seed, 1000 * (i + 1) + r));
//                        const auto t0 = Clock::now();
//                        double gap;
//                        try {
//                            const MRGAPHeuristicResult res = solve_mrgap_ga(data[i].inst, rng, p);
//                            gap = std::min(kFailPenalty,
//                                std::max(0.0, (data[i].mrgap_revenue - res.objective_value) / opt_val));
//                        }
//                        catch (const std::exception&) { gap = kFailPenalty; }
//                        time_sum += since(t0);
//                        gap_sum += gap;
//                        ++n;
//                    }
//                }
//                return { gap_sum / n, time_sum / n };
//                };
//            best.mrgap_ga_params = decode_mrgap(tune_parameters("mrgap", mrgap_dims(), mrgap_start(),
//                score, opt.time_weight_mrgap, opt.evals_mrgap, opt.time_limit_per_tuner_sec, master_rng()));
//        }
//
//        // ======================= Build exact-reference cases ======================
//        // Half random perturbations of the MRGAP x, half revenue-biased ones.
//        std::vector<XCase> x_cases;
//        for (std::size_t i = 0; i < data.size(); ++i) {
//            const Instance& inst = data[i].inst;
//            const std::vector<int> base_owner = owner_of_from_x(inst, data[i].x_mrgap);
//            int found = 0;
//            for (int tries = 0; found < opt.cases_per_instance && tries < 40 * opt.cases_per_instance; ++tries) {
//                const bool biased = (tries % 2 == 1);
//                std::vector<int> owner = perturb_owner(inst, base_owner, biased, master_rng);
//                std::vector<std::vector<double>> x = dense_x_from_owner(inst, owner);
//                const double Q = exact_recourse(inst, x);
//                if (!std::isfinite(Q) || Q <= EPS) continue;   // infeasible or nothing to learn from
//                x_cases.push_back({ static_cast<int>(i), std::move(x), std::move(owner), Q, biased });
//                ++found;
//            }
//            if (found == 0) std::cerr << "[tune] no informative x found for '" << data[i].name << "'.\n";
//        }
//        if (x_cases.empty()) throw std::runtime_error("tune_heuristic_parameters: could not build any x case.");
//
//        std::vector<ScenCase> scen_cases;
//        for (const XCase& xc : x_cases) {
//            const Instance& inst = data[xc.idx].inst;
//            std::vector<std::vector<int>> gammas;
//            gammas.push_back(std::vector<int>(inst.nR, 1));   // the relaxed-bound scenario
//            std::uniform_real_distribution<double> unit(0.0, 1.0);
//            for (int k = 0; k < 2; ++k) {                      // plus sampled scenarios (SAA proxy)
//                std::vector<int> g(inst.nR);
//                for (int r = 0; r < inst.nR; ++r) g[r] = unit(master_rng) < inst.p[r] ? 1 : 0;
//                gammas.push_back(std::move(g));
//            }
//            for (auto& g : gammas) {
//                const double c = exact_scenario_cost(inst, xc.x, g);
//                if (std::isfinite(c) && c > EPS) scen_cases.push_back({ xc.idx, xc.owner, g, c });
//            }
//        }
//        std::cout << "\n[tune] " << x_cases.size() << " x-cases, " << scen_cases.size() << " scenario-cases.\n";
//
//        // Smaller subset for the (expensive) node-GA tuner: first N cases of each instance
//        // (cases alternate random / revenue-biased, so both kinds are kept).
//        std::vector<XCase> node_cases;
//        {
//            std::vector<int> cnt(data.size(), 0);
//            for (const XCase& xc : x_cases)
//                if (cnt[xc.idx]++ < opt.node_cases_per_instance) node_cases.push_back(xc);
//        }
//        print_tuning_set(data, x_cases, scen_cases);
//
//        // ======================= 2. Scenario GA ===================================
//        if (!scen_cases.empty()) {
//            auto score = [&](const std::vector<double>& v) -> Score {
//                const ga_scenario::Params p = decode_scenario(v);
//                const int R = std::max(1, opt.replicates);
//                const int total = static_cast<int>(scen_cases.size()) * R;
//                std::vector<double> gap(total, 0.0), sec(total, 0.0);
//                {
//                    InnerSerial guard;   // scenario GA runs serially inside; parallelism is across cases
//                    parallel_for(total, [&](int k) {
//                        const std::size_t c = static_cast<std::size_t>(k / R);
//                        const int r = k % R;
//                        const ScenCase& sc = scen_cases[c];
//                        const std::uint64_t seed = ga_scenario::mix_seed(opt.seed + 7, 1000 * (c + 1) + r);
//                        const auto t0 = Clock::now();
//                        const double q = ga_scenario::solve_scenario(data[sc.idx].inst, sc.owner, sc.gamma, seed, p);
//                        sec[k] = since(t0);
//                        gap[k] = (q == -inf) ? kFailPenalty
//                            : std::min(kFailPenalty, std::max(0.0, (q - sc.exact_cost) / sc.exact_cost));
//                        }, guard.outer);
//                }
//                double gap_sum = 0.0, time_sum = 0.0;
//                for (int k = 0; k < total; ++k) { gap_sum += gap[k]; time_sum += sec[k]; }
//                return { gap_sum / total, time_sum / total };
//                };
//            best.scenario_ga_params = decode_scenario(tune_parameters("scenario", scenario_dims(), scenario_start(),
//                score, opt.time_weight_scenario, opt.evals_scenario, opt.time_limit_per_tuner_sec, master_rng(),
//                canonical_scenario));
//        }
//
//        // ======================= 3. Node-level GA =================================
//        // Score = mean relative gap of the GA's Q(x) to the exact CPLEX Q(x), over the
//        // node_cases (cases x replicates evaluated in parallel).
//        {
//            auto score = [&](const std::vector<double>& v) -> Score {
//                const GAHeuristicParams p = decode_node(v);
//                const std::vector<CaseResult> res = run_node_cases(data, node_cases, p,
//                    opt.node_replicates, opt.seed);
//                double gap = 0.0, sec = 0.0;
//                for (const CaseResult& r : res) { gap += r.mean_gap; sec += r.mean_sec; }
//                return { gap / res.size(), sec / res.size() };   // seconds = mean of ONE GA call
//                };
//            best.ga_params = decode_node(tune_parameters("node_ga", node_dims(), node_start(),
//                score, opt.time_weight_node, opt.evals_node, opt.time_limit_node_sec, master_rng(),
//                canonical_node));
//
//            // Final exact-vs-GA comparison, defaults vs tuned, same cases, FRESH seeds
//            // (different from the ones the optimiser fitted on).
//            const std::vector<CaseResult> r_def = run_node_cases(data, node_cases, GAHeuristicParams(),
//                opt.node_replicates, opt.seed + 999);
//            const std::vector<CaseResult> r_tun = run_node_cases(data, node_cases, best.ga_params,
//                opt.node_replicates, opt.seed + 999);
//            std::cout << "\n[node_ga] exact (CPLEX) Q vs GA Q\n";
//            write_node_comparison("output/node_ga_comparison.csv", "default", data, node_cases, r_def, false);
//            write_node_comparison("output/node_ga_comparison.csv", "tuned", data, node_cases, r_tun, true);
//        }
//
//        // ======================= 4. Simulated annealing ===========================
//        {
//            // Evenly spaced subset of the tuning instances (keeps the size mix).
//            std::vector<int> sa_idx;
//            {
//                const int total = static_cast<int>(data.size());
//                const int n_sel = std::max(1, std::min(opt.sa_max_instances, total));
//                for (int k = 0; k < n_sel; ++k) sa_idx.push_back(k * total / n_sel);
//            }
//            const GAHeuristicParams strong_ga = strong_version(best.ga_params);
//
//            std::cout << "\n[tune:sa] " << sa_idx.size() << " instance(s) x " << opt.sa_replicates
//                << " replicate(s), deadline " << opt.sa_eval_time_limit_sec << "s per run -> worst case "
//                << sa_idx.size() * opt.sa_replicates * opt.sa_eval_time_limit_sec
//                << "s per evaluation (limit for the whole tuner: " << opt.time_limit_sa_sec << "s)\n";
//
//            std::map<std::pair<int, std::vector<int>>, double> value_cache;   // exact f(x)-Q(x)
//            auto exact_value = [&](int idx, const std::vector<int>& owner) {
//                const auto key = std::make_pair(idx, owner);
//                auto it = value_cache.find(key);
//                if (it != value_cache.end()) return it->second;
//                const Instance& inst = data[idx].inst;
//                const std::vector<std::vector<double>> x = dense_x_from_owner(inst, owner);
//                const double Q = exact_recourse(inst, x);
//                const double val = std::isfinite(Q) ? revenue_of(inst, owner) - Q : -inf;
//                value_cache[key] = val;
//                return val;
//                };
//
//            auto score = [&](const std::vector<double>& v) -> Score {
//                SAHeuristicParams sp = decode_sa(v);
//                const int saa_k = static_cast<int>(v[5]);
//                double impr_sum = 0.0, time_sum = 0.0;
//                int n = 0, truncated = 0;
//                for (int i : sa_idx) {
//                    const Instance& inst = data[i].inst;
//                    const double baseline = data[i].mrgap_revenue;   // MRGAP x has Q = 0
//                    const double denom = std::max(1.0, std::abs(baseline));
//                    const std::vector<int> owner0 = owner_of_from_x(inst, data[i].x_mrgap);
//                    for (int r = 0; r < opt.sa_replicates; ++r) {
//                        std::mt19937_64 rng(ga_scenario::mix_seed(opt.seed + 29, 1000 * (i + 1) + r));
//
//                        // Same proxy construction as run_heuristic().
//                        const std::uint64_t scenario_base_seed = rng();
//                        double rho_all = 1.0;
//                        for (int j = 0; j < inst.nR; ++j) rho_all *= inst.p[j];
//                        const std::vector<int> all_ones(inst.nR, 1);
//                        std::unordered_map<std::vector<int>, double, OwnerOfHash> proxy_cache;
//                        RecourseProxy relaxed_lb = [&](const std::vector<int>& owner) {
//                            auto [it, inserted] = proxy_cache.try_emplace(owner, 0.0);
//                            if (inserted) {
//                                const double c = ga_scenario::solve_scenario(inst, owner, all_ones,
//                                    ga_scenario::mix_seed(scenario_base_seed, OwnerOfHash{}(owner)),
//                                    best.scenario_ga_params);
//                                it->second = (c == -inf) ? c : rho_all * c;
//                            }
//                            return it->second;
//                            };
//                        SAAProxy saa(inst, saa_k, rng, best.scenario_ga_params);
//                        RecourseProxy proxy = [&](const std::vector<int>& owner) {
//                            const double lb = relaxed_lb(owner);
//                            if (lb == -inf) return lb;
//                            const double q = saa(owner);
//                            if (q == -inf) return q;
//                            return std::max(q, lb);
//                            };
//                        RecourseCache cache;
//                        cache[owner0] = 0.0;
//
//                        sp.deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(
//                            std::chrono::duration<double>(opt.sa_eval_time_limit_sec));
//
//                        // ---- timed: SA + the pipeline's own GA evaluation of its candidates ----
//                        const auto t0 = Clock::now();
//                        const SAHeuristicResult res = solve_sa_heuristic(inst, proxy, data[i].x_mrgap,
//                            rng, sp, &cache, &relaxed_lb);
//                        // A run cut by the deadline ends hot (cooling is derived from
//                        // max_iterations) -- it does not represent this configuration.
//                        if (res.iterations_run < sp.max_iterations) ++truncated;
//
//                        std::vector<std::vector<int>> candidates = { owner_of_from_x(inst, res.x) };
//                        for (const auto& e : res.elite_owner_of)
//                            if (e != candidates[0]) candidates.push_back(e);
//
//                        // Mirrors run_heuristic(): keep the incumbent unless a candidate
//                        // has a strictly better GA-ESTIMATED objective.
//                        std::vector<int> chosen = owner0;
//                        double chosen_obj = baseline;
//                        for (const auto& cand : candidates) {
//                            double q;
//                            auto it = cache.find(cand);
//                            if (it != cache.end()) {
//                                q = it->second;
//                            }
//                            else {
//                                const std::vector<std::vector<double>> cand_x = dense_x_from_owner(inst, cand);
//                                ScenarioTree tree(inst, cand_x);
//                                tree.build_levels();
//                                ga_recourse::RecourseEstimator estimator(inst, tree);
//                                q = estimator.solve(rng, strong_ga, false);
//                                cache[cand] = q;
//                            }
//                            if (q == -inf) continue;
//                            const double obj = revenue_of(inst, cand) - q;
//                            if (obj > chosen_obj) { chosen_obj = obj; chosen = cand; }
//                        }
//                        time_sum += since(t0);
//                        // ---- end timed ----
//
//                        // Score the pipeline's choice with the EXACT objective (untimed).
//                        double impr;
//                        if (chosen == owner0) {
//                            impr = 0.0;
//                        }
//                        else {
//                            const double val = exact_value(i, chosen);
//                            impr = std::isfinite(val)
//                                ? std::max(-kFailPenalty, (val - baseline) / denom)
//                                : -kFailPenalty;   // GA said feasible, exact says not
//                        }
//                        impr_sum += impr;
//                        ++n;
//                    }
//                }
//                return { -(impr_sum / n) + opt.sa_truncation_penalty * truncated / n, time_sum / n };
//                };
//
//            const std::vector<double> v = tune_parameters("sa", sa_dims(), sa_start(),
//                score, opt.time_weight_sa, opt.evals_sa, opt.time_limit_sa_sec, master_rng());
//            best.sa_params = decode_sa(v);
//            best.saa_scenarios = static_cast<int>(v[5]);
//        }
//
//        // ---- Report -----------------------------------------------------------
//        const std::string text = describe(best);
//        std::cout << "\n" << text;
//        std::filesystem::create_directories("output");
//        std::ofstream("output/tuned_heuristic_params.txt") << text;
//        return best;
//    }
//
//    // ------------------------------------------------------------------
//    // Held-out validation: DEFAULT vs TUNED, end to end through run_heuristic(),
//    // against the NLBBD optimum, fresh seeds, exact re-evaluation of the x each
//    // run returns. Returns whichever parameter set is really better.
//    // ------------------------------------------------------------------
//    struct ValidationInstance {
//        std::string name;
//        Instance inst;
//        double reference = 0.0;       // NLBBD objective
//        bool reference_converged = true;
//    };
//
//    struct ValidationReport {
//        double mean_gap = 0.0;
//        double mean_sec = 0.0;
//        int runs = 0;
//    };
//
//    inline ValidationReport evaluate_on_validation(const Options& opt,
//        const std::vector<ValidationInstance>& vi, const HeuristicRunnerParams& params,
//        const std::string& label, std::ostream& log) {
//
//        ValidationReport rep;
//        double gap_sum = 0.0, sec_sum = 0.0;
//        for (std::size_t k = 0; k < vi.size(); ++k) {
//            const ValidationInstance& v = vi[k];
//            for (int r = 0; r < opt.validation_replicates; ++r) {
//                HeuristicRunnerParams p = params;
//                p.verbose = false;
//                p.global_seed = ga_scenario::mix_seed(opt.seed + 101, 1000 * (k + 1) + r);
//
//                HeuristicRunnerResult hr;
//                int rc = 1;
//                const auto t0 = Clock::now();
//                try {
//                    rc = run_heuristic(v.name, p, opt.validation_time_limit_sec, &hr);
//                }
//                catch (const std::exception& e) {
//                    std::cerr << "[validate] heuristic failed on " << v.name << ": " << e.what() << "\n";
//                }
//                const double sec = since(t0);
//
//                double gap = kFailPenalty;
//                if (rc == 0 && hr.feasible && !hr.x.empty()) {
//                    const double Q = exact_recourse(v.inst, hr.x);   // exact, NOT the GA estimate
//                    if (std::isfinite(Q)) {
//                        const double val = revenue_of(v.inst, owner_of_from_x(v.inst, hr.x)) - Q;
//                        gap = std::min(kFailPenalty,
//                            (v.reference - val) / std::max(1.0, std::abs(v.reference)));
//                    }
//                }
//                log << "  [" << label << "] " << v.name << " rep " << r << ": gap = " << gap
//                    << ", time = " << sec << "s\n";
//                gap_sum += gap;
//                sec_sum += sec;
//                ++rep.runs;
//            }
//        }
//        if (rep.runs > 0) {
//            rep.mean_gap = gap_sum / rep.runs;
//            rep.mean_sec = sec_sum / rep.runs;
//        }
//        return rep;
//    }
//
//    inline HeuristicRunnerParams validate_and_select(const Options& opt,
//        const HeuristicRunnerParams& defaults, const HeuristicRunnerParams& tuned) {
//
//        std::vector<ValidationInstance> vi;
//        for (const std::string& name : opt.validation_instances) {
//            try {
//                ValidationInstance v;
//                v.name = name;
//                v.inst = read_instance(name);
//                RunResult rr;
//                run_nested_lbbd(name, opt.validation_exact_time_limit_sec, true, true, false, false, &rr);
//                if (!rr.nlbbd_feasible) {
//                    std::cerr << "[validate] skipping '" << name << "': no feasible NLBBD solution.\n";
//                    continue;
//                }
//                v.reference = rr.nlbbd_objective;
//                v.reference_converged = std::isfinite(rr.ub)
//                    && (rr.ub - rr.lb) <= 1e-4 * std::max(1.0, std::abs(rr.lb));
//                if (!v.reference_converged)
//                    std::cerr << "[validate] WARNING: NLBBD did not converge on '" << name
//                    << "' -- reference is only a lower bound; gaps may be negative.\n";
//                vi.push_back(std::move(v));
//            }
//            catch (const std::exception& e) {
//                std::cerr << "[validate] skipping '" << name << "': " << e.what() << "\n";
//            }
//        }
//        if (vi.empty()) {
//            std::cerr << "[validate] no usable validation instance -- keeping the TUNED parameters unvalidated.\n";
//            return tuned;
//        }
//
//        std::ostringstream log;
//        const ValidationReport rd = evaluate_on_validation(opt, vi, defaults, "default", log);
//        const ValidationReport rt = evaluate_on_validation(opt, vi, tuned, "tuned", log);
//
//        const bool tuned_better_gap = rt.mean_gap < rd.mean_gap - opt.validation_tolerance;
//        const bool tie = std::abs(rt.mean_gap - rd.mean_gap) <= opt.validation_tolerance;
//        const bool use_tuned = tuned_better_gap || (tie && rt.mean_sec < rd.mean_sec);
//
//        std::ostringstream summary;
//        summary << "\n=== Held-out validation (" << vi.size() << " instance(s), "
//            << opt.validation_replicates << " replicate(s), vs NLBBD optimum) ===\n"
//            << log.str()
//            << "  DEFAULT: mean gap = " << rd.mean_gap << ", mean time = " << rd.mean_sec << "s\n"
//            << "  TUNED  : mean gap = " << rt.mean_gap << ", mean time = " << rt.mean_sec << "s\n"
//            << "  -> using the " << (use_tuned ? "TUNED" : "DEFAULT") << " parameters"
//            << (use_tuned ? "" : " (tuning did not generalise)") << "\n";
//        std::cout << summary.str();
//        std::filesystem::create_directories("output");
//        std::ofstream("output/tuning_validation.txt") << summary.str();
//
//        return use_tuned ? tuned : defaults;
//    }
//
//} // namespace tuning
//
//int main() {
//
//    const bool report_decomposition_stats = true;
//    const double time_limit_seconds_heuristic = 60 * 10;
//    const int requested_threads = 0;
//
//    // ======= Thread Setup =======
//    {
//        int t = requested_threads;
//        if (t <= 0) {
//            t = static_cast<int>(std::thread::hardware_concurrency());
//            const int v = env_int("SLURM_CPUS_PER_TASK");
//            if (v > 0) t = v;
//        }
//        t = std::max(1, t);
//        worker_threads = t;          // Parallel tree/GA/Classic LBBD workers
//        master_threads = t;          // Master problem and DE CPLEX threads
//        n_threads = 1;               // Subproblem threads (keep serial for now)
//        collect_decomposition_stats = report_decomposition_stats;   // see decomposition_stats.h
//        std::cout << "Using " << t << " thread(s).\n";
//    }
//
//    HeuristicRunnerParams heuristic_params;          // library defaults
//    const bool tune_heuristic = true;                // set false to skip tuning
//    if (tune_heuristic) {
//        tuning::Options topt;
//        // Tuning instances: NOT your test instances.
//        topt.instances = {
//            "inst_04_02_10_03_Mixed-1",
//            "inst_04_02_10_03_Mixed-2",
//            "inst_04_02_10_03_Mixed-3",
//            "inst_04_02_10_03_Mixed-4",
//            "inst_04_02_10_03_Mixed-5",
//            "inst_02_02_05_10_Mixed-1",
//            "inst_02_02_05_10_Mixed-2",
//            "inst_02_02_05_10_Mixed-3",
//            "inst_02_02_05_10_Mixed-4",
//            "inst_02_02_05_10_Mixed-5",
//            "inst_03_03_08_05_Mixed-1",
//            "inst_03_03_08_05_Mixed-2",
//            "inst_03_03_08_05_Mixed-3",
//            "inst_03_03_08_05_Mixed-4",
//            "inst_03_03_08_05_Mixed-5",
//        };
//        // Held-out validation instances: disjoint from BOTH the tuning and the
//        // test instances (adjust to files that exist; missing ones are skipped).
//        // Include sizes close to your test instances to check that the tuned
//        // parameters transfer. Leave empty to skip validation.
//        topt.validation_instances = {};
//
//        // Node-GA tuner: 5 instances x 2 cases x 1 replicate = 10 GA calls per evaluation,
//        // run in parallel across worker_threads (was 45 sequential calls).
//        topt.node_cases_per_instance = 2;
//        topt.node_replicates = 1;
//        topt.time_limit_node_sec = 7200;
//
//        const HeuristicRunnerParams tuned = tuning::tune_heuristic_parameters(topt);
//        heuristic_params = topt.validation_instances.empty()
//            ? tuned
//            : tuning::validate_and_select(topt, HeuristicRunnerParams(), tuned);
//    }
//
//    return 0;
//}
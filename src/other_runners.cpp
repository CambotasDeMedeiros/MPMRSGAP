#include "../include/other_runners.h"
#include "../include/other_runners_results_export.h"
#include "../include/classic_lbbd_solver.h"
#include "../include/scenario_tree.h"
#include "../include/constants.h"
#include "../include/saa_recourse.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {

    // later[i] = valid reassignment targets of agent i: every OTHER agent j
    // with t_j >= t_i (same-period peers bidirectional, later periods
    // one-directional). Purely period-based.
    std::vector<std::vector<int>> build_later(const Instance& inst) {
        std::vector<std::vector<int>> later(inst.nN);
        for (int i = 0; i < inst.nN; ++i) {
            for (int j = 0; j < inst.nN; ++j) {
                if (j != i && inst.t[j] >= inst.t[i]) {
                    later[i].push_back(j);
                }
            }
        }
        return later;
    }

    double revenue_of(const Instance& inst, const std::vector<std::vector<double>>& x) {
        double revenue = 0.0;
        for (int i = 0; i < inst.nN; ++i)
            for (int r = 0; r < inst.nR; ++r)
                if (x[i][r] > 0.5) revenue += inst.a[i][r];
        return revenue;
    }

} // namespace

// ============================================================================
// IndividualWaitAndSee
// ============================================================================

IndividualWaitAndSee::IndividualWaitAndSee(const Instance& instance, const std::vector<int>& gamma)
    : instance_(instance),
    gamma_(gamma),
    env_(),
    model_(env_),
    cplex_(env_),
    x_(env_) {

    if (static_cast<int>(gamma_.size()) != instance_.nR) {
        throw std::invalid_argument("IndividualWaitAndSee: gamma has incorrect size.");
    }
    for (int r = 0; r < instance_.nR; ++r) {
        if (gamma_[r] != 0 && gamma_[r] != 1) {
            throw std::invalid_argument("IndividualWaitAndSee: gamma must contain only 0/1 values.");
        }
    }
}

IndividualWaitAndSee::~IndividualWaitAndSee() {
    env_.end();
}

void IndividualWaitAndSee::set_verbose(bool verbose) {
    verbose_ = verbose;
    if (verbose_) {
        cplex_.setOut(env_.out());
    }
    else {
        cplex_.setOut(env_.getNullStream());
    }
}

void IndividualWaitAndSee::set_time_limit(double seconds) {
    if (seconds > 0.0) {
        cplex_.setParam(IloCplex::Param::TimeLimit, seconds);
    }
}

void IndividualWaitAndSee::build() {
    if (built_) {
        throw std::logic_error("IndividualWaitAndSee::build() called more than once.");
    }

    const int nN = instance_.nN;
    const int nR = instance_.nR;
    const int nH = instance_.nH;
    const int nT = instance_.nT;

    const std::vector<std::vector<int>> later = build_later(instance_);

    // ---- x_ir ---------------------------------------------------------
    x_ = IloArray<IloBoolVarArray>(env_, nN);
    for (int i = 0; i < nN; ++i) {
        x_[i] = IloBoolVarArray(env_);
        for (int r = 0; r < nR; ++r) {
            x_[i].add(IloBoolVar(env_, (std::string("x_") + std::to_string(i) + "_" + std::to_string(r)).c_str()));
        }
    }

    // ---- w_[i][j][r], j in later[i] -----------------------------------
    for (int i = 0; i < nN; ++i) {
        for (int j : later[i]) {
            for (int r = 0; r < nR; ++r) {
                IloBoolVar var(env_, (std::string("w_") + std::to_string(i)
                    + "_" + std::to_string(j) + "_" + std::to_string(r)).c_str());
                w_[i][j][r] = var;
            }
        }
    }

    // ---- Objective: max sum a_ir x_ir - sum c_ijr w_ijr ----------------
    IloExpr obj(env_);
    for (int i = 0; i < nN; ++i)
        for (int r = 0; r < nR; ++r)
            obj += instance_.a[i][r] * x_[i][r];
    for (int i = 0; i < nN; ++i)
        for (int j : later[i])
            for (int r = 0; r < nR; ++r)
                obj -= instance_.c[i][j][r] * w_[i][j][r];
    model_.add(IloMaximize(env_, obj));
    obj.end();

    // ---- (1) sum_i x_ir = 1 ---------------------------------------------
    for (int r = 0; r < nR; ++r) {
        IloExpr expr(env_);
        for (int i = 0; i < nN; ++i) expr += x_[i][r];
        model_.add(expr == 1.0);
        expr.end();
    }

    // ---- Last-period hard cap (fidelity to MasterProblem::build()) -------
    // Only with EXACTLY ONE last-period agent. It is a constraint on x in
    // the original problem, so keeping it preserves WS >= SP.
    std::vector<int> last_period_agents;
    for (int i = 0; i < nN; ++i)
        if (instance_.t[i] == nT) last_period_agents.push_back(i);
    if (last_period_agents.size() == 1) {
        const int i = last_period_agents[0];
        for (int h = 0; h < nH; ++h) {
            IloExpr expr(env_);
            for (int r = 0; r < nR; ++r) expr += instance_.q[i][h][r] * x_[i][r];
            model_.add(expr <= instance_.Q[i][h]);
            expr.end();
        }
    }

    // ---- Eligibility: sum_j w_ijr <= gamma_r x_ir ------------------------
    for (int i = 0; i < nN; ++i) {
        if (later[i].empty()) continue;
        for (int r = 0; r < nR; ++r) {
            IloExpr transfers(env_);
            for (int j : later[i]) {
                transfers += w_.at(i).at(j).at(r);
                model_.add(w_.at(i).at(j).at(r) <= gamma_[r] * x_[i][r]);
            }
            model_.add(transfers <= gamma_[r] * x_[i][r]);
            transfers.end();
        }
    }

    // ---- Capacity after realization and recourse -------------------------
    for (int i = 0; i < nN; ++i) {
        for (int h = 0; h < nH; ++h) {
            IloExpr expr(env_);
            for (int r = 0; r < nR; ++r)
                expr += gamma_[r] * x_[i][r] * instance_.q[i][h][r];
            // inbound
            for (int j = 0; j < nN; ++j) {
                auto row_it = w_.find(j);
                if (row_it == w_.end()) continue;
                auto col_it = row_it->second.find(i);
                if (col_it == row_it->second.end()) continue;
                for (int r = 0; r < nR; ++r)
                    expr += instance_.q[i][h][r] * col_it->second.at(r);
            }
            // outbound
            for (int j : later[i])
                for (int r = 0; r < nR; ++r)
                    expr -= instance_.q[i][h][r] * w_.at(i).at(j).at(r);
            model_.add(expr <= instance_.Q[i][h]);
            expr.end();
        }
    }

    cplex_.extract(model_);
    cplex_.setParam(IloCplex::Param::Advance, 0);
    cplex_.setParam(IloCplex::Param::Threads, master_threads);
    cplex_.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, cplex_mip_gap);
    cplex_.setParam(IloCplex::Param::MIP::Tolerances::AbsMIPGap, cplex_mip_gap);
    cplex_.setParam(IloCplex::Param::MIP::Tolerances::Integrality, EPS);
    set_verbose(false);

    built_ = true;
}

bool IndividualWaitAndSee::solve() {
    if (!built_) {
        throw std::logic_error("IndividualWaitAndSee::solve() called before build().");
    }

    const bool ok = cplex_.solve();

    last_solution_ = IndividualWaitAndSeeSolution();
    last_solution_.feasible = ok;

    const IloCplex::CplexStatus cs = cplex_.getCplexStatus();
    last_solution_.time_limit_reached =
        (cs == IloCplex::AbortTimeLim || cs == IloCplex::AbortDetTimeLim);
    last_solution_.optimal = ok && (cplex_.getStatus() == IloAlgorithm::Optimal);

    last_solution_.best_bound = std::numeric_limits<double>::infinity();
    try {
        last_solution_.best_bound = cplex_.getBestObjValue();
    }
    catch (IloException&) {}
    if (ok) {
        last_solution_.mip_gap = std::numeric_limits<double>::infinity();
        try {
            last_solution_.mip_gap = cplex_.getMIPRelativeGap();
        }
        catch (IloException&) {}
        extract_solution();
        if (last_solution_.optimal) {
            last_solution_.best_bound = last_solution_.objective_value;
            last_solution_.mip_gap = 0.0;
        }
    }

    return ok;
}

void IndividualWaitAndSee::extract_solution() {
    const int nN = instance_.nN;
    const int nR = instance_.nR;

    last_solution_.objective_value = cplex_.getObjValue();
    last_solution_.x.assign(nN, std::vector<double>(nR, 0.0));
    for (int i = 0; i < nN; ++i) {
        for (int r = 0; r < nR; ++r) {
            double value = cplex_.getValue(x_[i][r]);
            if (value < EPS) value = 0.0;
            else if (value > 1.0 - EPS) value = 1.0;
            last_solution_.x[i][r] = value;
        }
    }

    last_solution_.w.assign(nN, std::vector<std::vector<double>>(nN, std::vector<double>(nR, 0.0)));
    for (const auto& [i, row] : w_) {
        for (const auto& [j, col] : row) {
            for (const auto& [r, var] : col) {
                double value = cplex_.getValue(var);
                if (value < EPS) value = 0.0;
                else if (value > 1.0 - EPS) value = 1.0;
                last_solution_.w[i][j][r] = value;
            }
        }
    }
}

double IndividualWaitAndSee::get_objective_value() const {
    if (!last_solution_.feasible) {
        throw std::logic_error("get_objective_value() called with no feasible solution available.");
    }
    return last_solution_.objective_value;
}

void IndividualWaitAndSee::export_model(const std::string& filename) {
    if (!built_) {
        throw std::logic_error("IndividualWaitAndSee::export_model called before build().");
    }
    cplex_.exportModel(filename.c_str());
}

// ============================================================================
// run_wait_and_see
// ============================================================================

int run_wait_and_see(const std::string& instance_name,
    double time_limit_seconds, bool export_model_flag, WaitAndSeeResult* out_result) {

    std::filesystem::create_directories("output");

    Instance inst = read_instance(instance_name);

    WaitAndSeeResult result;
    const auto start_time = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
        };

    if (inst.nR > 20) {
        std::cerr << "Refusing to build the wait-and-see problem for '" << instance_name
            << "': nR = " << inst.nR << " would need 2^" << inst.nR
            << " individual scenario solves. Use a smaller instance instead.\n";
        result.feasible = false;
        result.time_sec = elapsed();
        write_wait_and_see_results_json(inst, instance_name, result);
        if (out_result) *out_result = result;
        return 1;
    }

    const long long num_scenarios = (1LL << inst.nR);
    double ws_value = 0.0;        // sum prob * incumbent
    double ws_upper_bound = 0.0;  // sum prob * best_bound
    bool all_feasible = true;
    bool all_optimal = true;

    result.scenarios.reserve(static_cast<std::size_t>(num_scenarios));

    for (long long s = 0; s < num_scenarios; ++s) {
        double probability = 1.0;
        std::vector<int> gamma(inst.nR);
        for (int r = 0; r < inst.nR; ++r) {
            const int bit = static_cast<int>((s >> r) & 1LL);
            gamma[r] = bit;
            probability *= bit ? inst.p[r] : (1.0 - inst.p[r]);
        }

        WaitAndSeeScenarioResult scen;
        scen.probability = probability;
        scen.gamma = gamma;

        // Zero-probability scenario (some p_r exactly 0 or 1): contributes
        // nothing, and its (possible) infeasibility must not invalidate WS.
        if (probability <= 0.0) {
            scen.feasible = true;
            scen.objective_value = 0.0;
            result.scenarios.push_back(std::move(scen));
            continue;
        }

        IndividualWaitAndSee ws(inst, gamma);
        ws.build();
        ws.set_time_limit(time_limit_seconds);
        if (export_model_flag) {
            ws.export_model("output/wait_and_see_" + std::to_string(s) + "_" + instance_name + ".lp");
        }
        const bool ok = ws.solve();
        const IndividualWaitAndSeeSolution& sol = ws.get_solution();

        scen.feasible = ok;

        if (!ok) {
            std::cerr << "[wait_and_see] scenario " << s
                << (sol.time_limit_reached ? ": time limit reached with no feasible solution\n"
                    : " is infeasible\n");
            all_feasible = false;
            result.scenarios.push_back(std::move(scen));
            break;   // one scenario without a solution invalidates the whole expectation
        }

        scen.objective_value = sol.objective_value;
        scen.x = sol.x;
        scen.w = sol.w;
        ws_value += probability * sol.objective_value;
        ws_upper_bound += probability * sol.best_bound;
        if (!sol.optimal) {
            all_optimal = false;
        }
        result.scenarios.push_back(std::move(scen));
    }

    result.feasible = all_feasible;
    result.all_optimal = all_feasible && all_optimal;
    result.expected_value = all_feasible ? ws_value : 0.0;
    result.upper_bound = all_feasible ? ws_upper_bound : 0.0;
    result.time_sec = elapsed();

    write_wait_and_see_results_json(inst, instance_name, result);
    if (out_result) *out_result = result;

    if (!all_feasible) {
        std::cout << "[wait_and_see] The wait-and-see value is undefined: at least one scenario has no solution.\n";
        return 1;
    }

    std::cout << "[wait_and_see] value = " << ws_value;
    if (!result.all_optimal) {
        std::cout << " (NOT all scenarios optimal; valid upper bound = " << ws_upper_bound << ")";
    }
    std::cout << "  [upper bound on the stochastic optimum]" << std::endl;

    return 0;
}

// ============================================================================
// ExpectedValueProblem (mean-value problem, continuous recourse)
// ============================================================================

ExpectedValueProblem::ExpectedValueProblem(const Instance& instance)
    : instance_(instance),
    env_(),
    model_(env_),
    cplex_(env_),
    x_(env_) {}

ExpectedValueProblem::~ExpectedValueProblem() {
    env_.end();
}

void ExpectedValueProblem::set_verbose(bool verbose) {
    verbose_ = verbose;
    if (verbose_) {
        cplex_.setOut(env_.out());
    }
    else {
        cplex_.setOut(env_.getNullStream());
    }
}

void ExpectedValueProblem::set_time_limit(double seconds) {
    if (seconds > 0.0) {
        cplex_.setParam(IloCplex::Param::TimeLimit, seconds);
    }
}

void ExpectedValueProblem::build() {
    if (built_) {
        throw std::logic_error("ExpectedValueProblem::build() called more than once.");
    }

    const int nN = instance_.nN;
    const int nR = instance_.nR;
    const int nH = instance_.nH;
    const int nT = instance_.nT;

    const std::vector<std::vector<int>> later = build_later(instance_);

    // ---- x_ir (binary) ------------------------------------------------
    x_ = IloArray<IloBoolVarArray>(env_, nN);
    for (int i = 0; i < nN; ++i) {
        x_[i] = IloBoolVarArray(env_);
        for (int r = 0; r < nR; ++r) {
            x_[i].add(IloBoolVar(env_, (std::string("x_") + std::to_string(i) + "_" + std::to_string(r)).c_str()));
        }
    }

    // ---- w_[i][j][r] in [0,1], CONTINUOUS ------------------------------
    // In the mean-value model job r carries expected load p_r, so the
    // amount of it that can be moved is a fraction;
    for (int i = 0; i < nN; ++i) {
        for (int j : later[i]) {
            for (int r = 0; r < nR; ++r) {
                IloBoolVar var(env_, (std::string("w_") + std::to_string(i)
                    + "_" + std::to_string(j) + "_" + std::to_string(r)).c_str());
                w_[i][j][r] = var;
            }
        }
    }

    // ---- Objective ------------------------------------------------------
    IloExpr obj(env_);
    for (int i = 0; i < nN; ++i)
        for (int r = 0; r < nR; ++r)
            obj += instance_.a[i][r] * x_[i][r];
    for (int i = 0; i < nN; ++i)
        for (int j : later[i])
            for (int r = 0; r < nR; ++r)
                obj -= instance_.c[i][j][r] * w_[i][j][r];
    model_.add(IloMaximize(env_, obj));
    obj.end();

    // ---- (1) sum_i x_ir = 1 ---------------------------------------------
    for (int r = 0; r < nR; ++r) {
        IloExpr expr(env_);
        for (int i = 0; i < nN; ++i) expr += x_[i][r];
        model_.add(expr == 1.0);
        expr.end();
    }

    // ---- Last-period hard cap (only with exactly one last-period agent) --
    std::vector<int> last_period_agents;
    for (int i = 0; i < nN; ++i)
        if (instance_.t[i] == nT) last_period_agents.push_back(i);
    if (last_period_agents.size() == 1) {
        const int i = last_period_agents[0];
        for (int h = 0; h < nH; ++h) {
            IloExpr expr(env_);
            for (int r = 0; r < nR; ++r) expr += instance_.q[i][h][r] * x_[i][r];
            model_.add(expr <= instance_.Q[i][h]);
            expr.end();
        }
    }

    // ---- Eligibility: sum_j w_ijr <= p_r x_ir ------------------------------
    for (int i = 0; i < nN; ++i) {
        if (later[i].empty()) continue;
        for (int r = 0; r < nR; ++r) {
            IloExpr transfers(env_);
            for (int j : later[i]) {
                transfers += w_.at(i).at(j).at(r);
                model_.add(w_.at(i).at(j).at(r) <= instance_.p[r] * x_[i][r]);
            }
            model_.add(transfers <= 1); // instance_.p[r] * x_[i][r])
            transfers.end();
        }
    }

    // ---- Capacity on expected loads ------------------------------------------
    for (int i = 0; i < nN; ++i) {
        for (int h = 0; h < nH; ++h) {
            IloExpr expr(env_);
            for (int r = 0; r < nR; ++r)
                expr += instance_.p[r] * x_[i][r] * instance_.q[i][h][r];
            // inbound
            for (int j = 0; j < nN; ++j) {
                auto row_it = w_.find(j);
                if (row_it == w_.end()) continue;
                auto col_it = row_it->second.find(i);
                if (col_it == row_it->second.end()) continue;
                for (int r = 0; r < nR; ++r)
                    expr += instance_.q[i][h][r] * col_it->second.at(r);
            }
            // outbound
            for (int j : later[i])
                for (int r = 0; r < nR; ++r)
                    expr -= instance_.q[i][h][r] * w_.at(i).at(j).at(r);
            model_.add(expr <= instance_.Q[i][h]);
            expr.end();
        }
    }

    cplex_.extract(model_);
    cplex_.setParam(IloCplex::Param::Advance, 0);
    cplex_.setParam(IloCplex::Param::Threads, master_threads);
    cplex_.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, cplex_mip_gap);
    cplex_.setParam(IloCplex::Param::MIP::Tolerances::AbsMIPGap, cplex_mip_gap);
    cplex_.setParam(IloCplex::Param::MIP::Tolerances::Integrality, EPS);
    set_verbose(false);

    built_ = true;
}

bool ExpectedValueProblem::solve() {
    if (!built_) {
        throw std::logic_error("ExpectedValueProblem::solve() called before build().");
    }

    const bool ok = cplex_.solve();

    last_solution_ = ExpectedValueProblemSolution();
    last_solution_.feasible = ok;

    const IloCplex::CplexStatus cs = cplex_.getCplexStatus();
    last_solution_.time_limit_reached =
        (cs == IloCplex::AbortTimeLim || cs == IloCplex::AbortDetTimeLim);
    last_solution_.optimal = ok && (cplex_.getStatus() == IloAlgorithm::Optimal);

    last_solution_.best_bound = std::numeric_limits<double>::infinity();
    try {
        last_solution_.best_bound = cplex_.getBestObjValue();
    }
    catch (IloException&) {}
    if (ok) {
        last_solution_.mip_gap = std::numeric_limits<double>::infinity();
        try {
            last_solution_.mip_gap = cplex_.getMIPRelativeGap();
        }
        catch (IloException&) {}
        extract_solution();
        if (last_solution_.optimal) {
            last_solution_.best_bound = last_solution_.objective_value;
            last_solution_.mip_gap = 0.0;
        }
    }

    return ok;
}

void ExpectedValueProblem::extract_solution() {
    const int nN = instance_.nN;
    const int nR = instance_.nR;

    last_solution_.objective_value = cplex_.getObjValue();
    last_solution_.x.assign(nN, std::vector<double>(nR, 0.0));
    for (int i = 0; i < nN; ++i) {
        for (int r = 0; r < nR; ++r) {
            double value = cplex_.getValue(x_[i][r]);
            if (value < EPS) value = 0.0;
            else if (value > 1.0 - EPS) value = 1.0;
            last_solution_.x[i][r] = value;
        }
    }

    // w is continuous here: only clean numerical noise, never round to {0,1}.
    last_solution_.w.assign(nN, std::vector<std::vector<double>>(nN, std::vector<double>(nR, 0.0)));
    for (const auto& [i, row] : w_) {
        for (const auto& [j, col] : row) {
            for (const auto& [r, var] : col) {
                double value = cplex_.getValue(var);
                if (value < EPS) value = 0.0;
                last_solution_.w[i][j][r] = value;
            }
        }
    }
}

double ExpectedValueProblem::get_objective_value() const {
    if (!last_solution_.feasible) {
        throw std::logic_error("get_objective_value() called with no feasible solution available.");
    }
    return last_solution_.objective_value;
}

void ExpectedValueProblem::export_model(const std::string& filename) {
    if (!built_) {
        throw std::logic_error("ExpectedValueProblem::export_model called before build().");
    }
    cplex_.exportModel(filename.c_str());
}

// ============================================================================
// run_expected_value_problem: EV solve + EEV evaluation
// ============================================================================

int run_expected_value_problem(const std::string& instance_name,
    double time_limit_seconds, bool export_model_flag, ExpectedValueResult* out_result,
    bool evaluate_eev) {

    std::filesystem::create_directories("output");

    Instance inst = read_instance(instance_name);

    ExpectedValueResult result;
    const auto start_time = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
        };

    // The EV model itself is ONE small MIP: no size restriction needed.
    ExpectedValueProblem evp(inst);
    evp.build();
    evp.set_time_limit(time_limit_seconds);

    if (export_model_flag) {
        evp.export_model("output/expected_value_problem_" + instance_name + ".lp");
    }
    const bool ok = evp.solve();

    result.time_sec = elapsed();
    result.feasible = ok;

    if (!ok) {
        std::cerr << "[expected_value_problem] The mean-value problem is infeasible"
            << (evp.get_solution().time_limit_reached ? " (time limit reached without a solution)" : "") << "\n";
        write_expected_value_results_json(inst, instance_name, result);
        if (out_result) *out_result = result;
        return 1;
    }

    const ExpectedValueProblemSolution& sol = evp.get_solution();
    result.optimal = sol.optimal;
    result.time_limit_reached = sol.time_limit_reached;
    result.objective_value = sol.objective_value;
    result.best_bound = sol.best_bound;
    result.mip_gap = sol.mip_gap;
    result.x = sol.x;
    result.w = sol.w;

    std::cout << "[expected_value_problem] EV (mean-value model) = " << result.objective_value
        << "  [NOT a bound on the stochastic optimum]" << std::endl;

    // ---- EEV: evaluate x_bar exactly in the REAL stochastic problem --------
    if (evaluate_eev) {
        if (inst.nR > 20) {
            std::cerr << "[expected_value_problem] Skipping EEV: nR = " << inst.nR
                << " makes the exact scenario-tree evaluation impractical.\n";
        }
        else {
            const auto eev_start = std::chrono::steady_clock::now();

            // ScenarioTree keeps a reference to x: result.x outlives it.
            ScenarioTree tree(inst, result.x);
            tree.build_levels();
            const int num_level0_branches = static_cast<int>(tree.expand_level(0, { -1 }).size());

            ClassicLBBDSolver eval(inst);
            eval.set_aggregate_trivial_paths(true);
            if (time_limit_seconds > 0.0) {
                eval.set_deadline(start_time +
                    std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                        std::chrono::duration<double>(time_limit_seconds)));
            }
            const ClassicLBBDResult cl = eval.solve(result.x, num_level0_branches);

            result.eev_time_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - eev_start).count();

            if (cl.status == ClassicLBBDStatus::TimeLimit) {
                std::cerr << "[expected_value_problem] Time limit reached while evaluating EEV.\n";
            }
            else {
                result.eev_evaluated = true;
                result.eev_revenue = revenue_of(inst, result.x);
                if (cl.any_infeasible) {
                    result.eev_feasible = false;
                    result.eev = -std::numeric_limits<double>::infinity();
                    std::cout << "[expected_value_problem] EEV = -inf (x_bar has no feasible recourse in some scenario)\n";
                }
                else {
                    result.eev_feasible = true;
                    result.eev_recourse_cost = cl.recourse_cost;
                    result.eev = result.eev_revenue - cl.recourse_cost;
                    std::cout << "[expected_value_problem] EEV = " << result.eev
                        << " (revenue = " << result.eev_revenue
                        << ", Q(x_bar) = " << cl.recourse_cost
                        << ")  [lower bound on the stochastic optimum]" << std::endl;
                }
            }
        }
    }

    result.time_sec = elapsed();
    write_expected_value_results_json(inst, instance_name, result);
    if (out_result) *out_result = result;

    return 0;
}
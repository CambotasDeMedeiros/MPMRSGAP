#include "../include/other_runners.h"
#include "../include/other_runners_results_export.h"
#include "../include/constants.h"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <cmath>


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

void IndividualWaitAndSee::build() {
    if (built_) {
        throw std::logic_error("IndividualWaitAndSee::build() called more than once.");
    }

    const int nN = instance_.nN;
    const int nR = instance_.nR;
    const int nH = instance_.nH;
    const int nT = instance_.nT;


    // ---- later[i]: valid reassignment TARGETS from agent i -- every
    // OTHER agent j (j != i) with t_j >= t_i. Covers both same-period
    // peers (bidirectional: t_j == t_i satisfies this for BOTH i and j)
    // and strictly-later-period agents (one-directional). Purely
    // period-based, mirrors RelaxedSubproblem/Subproblem's own
    // eligibility exactly -- no agent index is ever compared. ----------
    std::vector<std::vector<int>> later(nN);
    for (int i = 0; i < nN; ++i) {
        for (int j = 0; j < nN; ++j) {
            if (j != i && instance_.t[j] >= instance_.t[i]) {
                later[i].push_back(j);
            }
        }
    }

    // ---- Decision variables x_ir -------------------------------------
    x_ = IloArray<IloBoolVarArray>(env_, nN);
    for (int i = 0; i < nN; ++i) {
        x_[i] = IloBoolVarArray(env_);
        for (int r = 0; r < nR; ++r) {
            x_[i].add(IloBoolVar(env_, (std::string("x_") + std::to_string(i) + "_" + std::to_string(r)).c_str()));
        }
    }

    // ---- Decision variables w_[s][i][j][r], j in later[i] -- one
    // independent copy per scenario s. A same-period pair (i, j) now
    // gets TWO independent variables, w_[s][i][j][*] and w_[s][j][i][*]
    // (i is in later[j] and j is in later[i] simultaneously) -- this is
    // correct, not a duplicate: each only ever carries jobs OWNED by its
    // own first index (enforced by the eligibility constraint below), so
    // there is no double-counting. --------------------------------------
    for (int i = 0; i < nN; ++i) {
        for (int j : later[i]) {
            for (int r = 0; r < nR; ++r) {
                IloBoolVar var(env_, (std::string("w_") + std::to_string(i)
                    + "_" + std::to_string(j) + "_" + std::to_string(r)).c_str());
                w_[i][j][r] = var;
            }
        }
    }

    // ---- Objective: max sum_ir a_ir x_ir
    //                  - sum_s rho^s * sum_{i, j in later[i], r} c_ijr * w[s][i][j][r] ---
    IloExpr obj(env_);
    for (int i = 0; i < nN; ++i) {
        for (int r = 0; r < nR; ++r) {
            obj += instance_.a[i][r] * x_[i][r];
        }
    }
    for (int i = 0; i < nN; ++i) {
        for (int j : later[i]) {
            for (int r = 0; r < nR; ++r) {
                obj -= instance_.c[i][j][r] * w_[i][j][r];
            }
        }
    }
    model_.add(IloMaximize(env_, obj));
    obj.end();

    // ---- Constraint (1): sum_i x_ir = 1, for all r --------------------
    for (int r = 0; r < nR; ++r) {
        IloExpr expr(env_);
        for (int i = 0; i < nN; ++i) {
            expr += x_[i][r];
        }
        model_.add(expr == 1.0);
        expr.end();
    }

    // ---- Hard deterministic (gamma = 1) capacity for the last-period
    // agent -- fidelity to MasterProblem::build(); see that class's own
    // comment for why this is part of the model itself. Added ONLY when
    // there is EXACTLY ONE last-period agent: with more than one, they
    // can trade jobs among themselves (later[] above already includes
    // same-period peers), so a hard per-agent cap would wrongly forbid
    // feasible, mutually-compensating assignments -- same reasoning as
    // MasterProblem::build()'s own conditional. -------------------------
    std::vector<int> last_period_agents;
    for (int i = 0; i < nN; ++i) {
        if (instance_.t[i] == nT) {
            last_period_agents.push_back(i);
        }
    }
    if (last_period_agents.size() == 1) {
        const int i = last_period_agents[0];
        for (int h = 0; h < nH; ++h) {
            IloExpr expr(env_);
            for (int r = 0; r < nR; ++r) {
                expr += instance_.q[i][h][r] * x_[i][r];
            }
            model_.add(expr <= instance_.Q[i][h]);
            expr.end();
        }
    }
    // else (zero, or more than one, last-period agent): no hard cap here
    // -- a multi-agent last-period group is left to its own later[]
    // trading, exactly like every other level.


    // ------------------------------------------------------------ 
    // Recourse conservation.
    // ------------------------------------------------------------ 
    for (int i = 0; i < nN; ++i) {
        for (int r = 0; r < nR; ++r) {
            IloExpr transfers(env_);
            for (int j : later[i]) {
                transfers += w_.at(i).at(j).at(r);
            }
            model_.add(transfers <= gamma_[r] * x_[i][r]);
            transfers.end();
        }
    }

    // ------------------------------------------------------------ 
    // A transfer can only happen if the corresponding request was 
    // initially assigned to i. 
    // w[i][j][r] <= x[i][r] 
    // ------------------------------------------------------------
    // NOTE: must iterate j over later[i] (the only targets w_[i] was
    // ever populated for), not every agent 0..nN-1 -- w_.at(i) throws
    // std::out_of_range for any i with no later agents at all, and
    // w_.at(i).at(j) throws for any j not in later[i].
    for (int i = 0; i < nN; ++i) {
        for (int j : later[i]) {
            for (int r = 0; r < nR; ++r) {
                model_.add(w_.at(i).at(j).at(r) <= gamma_[r] * x_[i][r]);
            }
        }
    }

    // ------------------------------------------------------------ 
    // Capacity after realization and recourse.
    // ------------------------------------------------------------ 
    for (int i = 0; i < nN; ++i) {
        for (int h = 0; h < nH; ++h) {
            IloExpr expr(env_);
            for (int r = 0; r < nR; ++r) {
                expr += gamma_[r] * x_[i][r] * instance_.q[i][h][r];
            }
            // Jobs transferred INTO i. 
            for (int j = 0; j < nN; ++j) {
                auto row_it = w_.find(j);
                if (row_it == w_.end()) {
                    continue;
                }
                auto col_it = row_it->second.find(i);
                if (col_it == row_it->second.end()) {
                    continue;
                }
                for (int r = 0; r < nR; ++r) {
                    expr += instance_.q[i][h][r] * col_it->second.at(r);
                }
            }
            // Jobs transferred OUT OF i. 
            for (int j : later[i]) {
                for (int r = 0; r < nR; ++r) {
                    expr -= instance_.q[i][h][r] * w_.at(i).at(j).at(r);
                }
            }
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

    const bool ok = cplex_.solve();   // true iff a feasible solution exists (also when stopped by the time limit)

    last_solution_ = IndividualWaitAndSeeSolution();
    last_solution_.feasible = ok;

    const IloCplex::CplexStatus cs = cplex_.getCplexStatus();
    last_solution_.time_limit_reached =
        (cs == IloCplex::AbortTimeLim || cs == IloCplex::AbortDetTimeLim);
    last_solution_.optimal = ok && (cplex_.getStatus() == IloAlgorithm::Optimal);

    // Best bound / gap: available even without an incumbent (bound only).
    try {
        last_solution_.best_bound = cplex_.getBestObjValue();
    }
    catch (IloException&) {
        // keep +infinity
    }
    if (ok) {
        try {
            last_solution_.mip_gap = cplex_.getMIPRelativeGap();
        }
        catch (IloException&) {
            // keep +infinity
        }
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
            if (value < EPS) {
                value = 0.0;
            }
            else if (value > 1.0 - EPS) {
                value = 1.0;
            }
            last_solution_.x[i][r] = value;
        }
    }

    last_solution_.w.clear();
    last_solution_.w.assign(nN, std::vector<std::vector<double>>(nN, std::vector<double>(nR, 0.0)));

    for (const auto& [i, row] : w_) {
        for (const auto& [j, col] : row) {
            for (const auto& [r, var] : col) {
                double value = cplex_.getValue(var);
                if (value < EPS) {
                    value = 0.0;
                }
                else if (value > 1.0 - EPS) {
                    value = 1.0;
                }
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

int run_wait_and_see(const std::string& instance_name,
    double time_limit_seconds, bool export_model_flag, WaitAndSeeResult* out_result) {

    std::filesystem::create_directories("output");

    Instance inst = read_instance(instance_name);

    WaitAndSeeResult result;
    const auto start_time = std::chrono::steady_clock::now();

    if (inst.nR > 20) {
        std::cerr << "Refusing to build the wait-and-see problem for '" << instance_name
            << "': nR = " << inst.nR << " would need 2^" << inst.nR
            << " individual scenario solves -- far beyond what this validation-only "
            "computation is meant for. Use a smaller instance instead.\n";
        result.feasible = false;
        result.time_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
        write_wait_and_see_results_json(inst, instance_name, result);
        if (out_result) *out_result = result;
        return 1;
    }

    const long long num_scenarios = (1ULL << inst.nR);
    double wait_and_see_objective = 0.0;
    bool all_feasible = true;

    result.scenarios.reserve(static_cast<std::size_t>(num_scenarios));

    for (long long s = 0; s < num_scenarios; ++s) {
        double probability = 1.0;
        std::vector<int> gamma(inst.nR);   // was left unsized -- gamma[r] below was an out-of-bounds write
        for (int r = 0; r < inst.nR; ++r) {
            const int bit = static_cast<int>((s >> r) & 1LL);
            gamma[r] = bit;
            probability *= bit ? inst.p[r] : (1.0 - inst.p[r]);
        }
        IndividualWaitAndSee ws(inst, gamma);
        ws.build();
        if (export_model_flag) {
            ws.export_model("output/wait_and_see_" + std::to_string(s) + "_" + instance_name + ".lp");
        }
        const bool ok = ws.solve();

        WaitAndSeeScenarioResult scen;
        scen.probability = probability;
        scen.gamma = gamma;
        scen.feasible = ok;

        if (!ok) {
            std::cerr << "[wait_and_see] scenario " << s << " is infeasible\n";
            all_feasible = false;
            result.scenarios.push_back(std::move(scen));
            break;   // same early-exit as before: one infeasible scenario invalidates the whole expectation
        }

        const IndividualWaitAndSeeSolution& sol = ws.get_solution();
        scen.objective_value = sol.objective_value;
        scen.x = sol.x;
        scen.w = sol.w;
        wait_and_see_objective += probability * sol.objective_value;
        result.scenarios.push_back(std::move(scen));
        //std::cout << "[wait_and_see] scenario=" << s << ", probability=" << probability << ", objective=" << sol.objective_value << std::endl;
    }

    result.feasible = all_feasible;
    result.expected_value = all_feasible ? wait_and_see_objective : 0.0;
    result.time_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();

    write_wait_and_see_results_json(inst, instance_name, result);
    if (out_result) *out_result = result;

    if (!all_feasible) {
        std::cout << "[wait_and_see] The wait-and-see value is undefined: at least one scenario is infeasible.\n";
        return 1;
    }

    std::cout << "[wait_and_see] value = " << wait_and_see_objective << std::endl;

    return 0;
}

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

void ExpectedValueProblem::build() {
    if (built_) {
        throw std::logic_error("IndividualWaitAndSee::build() called more than once.");
    }

    const int nN = instance_.nN;
    const int nR = instance_.nR;
    const int nH = instance_.nH;
    const int nT = instance_.nT;


    // ---- later[i]: valid reassignment TARGETS from agent i -- every
    // OTHER agent j (j != i) with t_j >= t_i. Covers both same-period
    // peers (bidirectional: t_j == t_i satisfies this for BOTH i and j)
    // and strictly-later-period agents (one-directional). Purely
    // period-based, mirrors RelaxedSubproblem/Subproblem's own
    // eligibility exactly -- no agent index is ever compared. ----------
    std::vector<std::vector<int>> later(nN);
    for (int i = 0; i < nN; ++i) {
        for (int j = 0; j < nN; ++j) {
            if (j != i && instance_.t[j] >= instance_.t[i]) {
                later[i].push_back(j);
            }
        }
    }

    // ---- Decision variables x_ir -------------------------------------
    x_ = IloArray<IloBoolVarArray>(env_, nN);
    for (int i = 0; i < nN; ++i) {
        x_[i] = IloBoolVarArray(env_);
        for (int r = 0; r < nR; ++r) {
            x_[i].add(IloBoolVar(env_, (std::string("x_") + std::to_string(i) + "_" + std::to_string(r)).c_str()));
        }
    }

    // ---- Decision variables w_[s][i][j][r], j in later[i] -- one
    // independent copy per scenario s. A same-period pair (i, j) now
    // gets TWO independent variables, w_[s][i][j][*] and w_[s][j][i][*]
    // (i is in later[j] and j is in later[i] simultaneously) -- this is
    // correct, not a duplicate: each only ever carries jobs OWNED by its
    // own first index (enforced by the eligibility constraint below), so
    // there is no double-counting. --------------------------------------
    for (int i = 0; i < nN; ++i) {
        for (int j : later[i]) {
            for (int r = 0; r < nR; ++r) {
                IloBoolVar var(env_, (std::string("w_") + std::to_string(i)
                    + "_" + std::to_string(j) + "_" + std::to_string(r)).c_str());
                w_[i][j][r] = var;
            }
        }
    }

    // ---- Objective: max sum_ir a_ir x_ir
    //                  - sum_s rho^s * sum_{i, j in later[i], r} c_ijr * w[s][i][j][r] ---
    IloExpr obj(env_);
    for (int i = 0; i < nN; ++i) {
        for (int r = 0; r < nR; ++r) {
            obj += instance_.a[i][r] * x_[i][r];
        }
    }
    for (int i = 0; i < nN; ++i) {
        for (int j : later[i]) {
            for (int r = 0; r < nR; ++r) {
                obj -= instance_.c[i][j][r] * w_[i][j][r];
            }
        }
    }
    model_.add(IloMaximize(env_, obj));
    obj.end();

    // ---- Constraint (1): sum_i x_ir = 1, for all r --------------------
    for (int r = 0; r < nR; ++r) {
        IloExpr expr(env_);
        for (int i = 0; i < nN; ++i) {
            expr += x_[i][r];
        }
        model_.add(expr == 1.0);
        expr.end();
    }

    // ---- Hard deterministic (gamma = 1) capacity for the last-period
    // agent -- fidelity to MasterProblem::build(); see that class's own
    // comment for why this is part of the model itself. Added ONLY when
    // there is EXACTLY ONE last-period agent: with more than one, they
    // can trade jobs among themselves (later[] above already includes
    // same-period peers), so a hard per-agent cap would wrongly forbid
    // feasible, mutually-compensating assignments -- same reasoning as
    // MasterProblem::build()'s own conditional. -------------------------
    std::vector<int> last_period_agents;
    for (int i = 0; i < nN; ++i) {
        if (instance_.t[i] == nT) {
            last_period_agents.push_back(i);
        }
    }
    if (last_period_agents.size() == 1) {
        const int i = last_period_agents[0];
        for (int h = 0; h < nH; ++h) {
            IloExpr expr(env_);
            for (int r = 0; r < nR; ++r) {
                expr += instance_.q[i][h][r] * x_[i][r];
            }
            model_.add(expr <= instance_.Q[i][h]);
            expr.end();
        }
    }
    // else (zero, or more than one, last-period agent): no hard cap here
    // -- a multi-agent last-period group is left to its own later[]
    // trading, exactly like every other level.


    // ------------------------------------------------------------ 
    // Recourse conservation.
    // ------------------------------------------------------------ 
    for (int i = 0; i < nN; ++i) {
        for (int r = 0; r < nR; ++r) {
            IloExpr transfers(env_);
            for (int j : later[i]) {
                transfers += w_.at(i).at(j).at(r);
            }
            model_.add(transfers <= instance_.p[r] * x_[i][r]);
            transfers.end();
        }
    }

    // ------------------------------------------------------------ 
    // A transfer can only happen if the corresponding request was 
    // initially assigned to i. 
    // w[i][j][r] <= x[i][r] 
    // ------------------------------------------------------------
    // NOTE: same fix as IndividualWaitAndSee::build() -- j must range
    // over later[i], not every agent, or w_.at(i)/.at(j) throws
    // std::out_of_range for agents/targets that were never given a
    // real w_ entry.
    for (int i = 0; i < nN; ++i) {
        for (int j : later[i]) {
            for (int r = 0; r < nR; ++r) {
                model_.add(w_.at(i).at(j).at(r) <= instance_.p[r] * x_[i][r]);
            }
        }
    }

    // ------------------------------------------------------------ 
    // Capacity after realization and recourse.
    // ------------------------------------------------------------ 
    for (int i = 0; i < nN; ++i) {
        for (int h = 0; h < nH; ++h) {
            IloExpr expr(env_);
            for (int r = 0; r < nR; ++r) {
                expr += instance_.p[r] * x_[i][r] * instance_.q[i][h][r];
            }
            // Jobs transferred INTO i. 
            for (int j = 0; j < nN; ++j) {
                auto row_it = w_.find(j);
                if (row_it == w_.end()) {
                    continue;
                }
                auto col_it = row_it->second.find(i);
                if (col_it == row_it->second.end()) {
                    continue;
                }
                for (int r = 0; r < nR; ++r) {
                    expr += instance_.q[i][h][r] * col_it->second.at(r);
                }
            }
            // Jobs transferred OUT OF i. 
            for (int j : later[i]) {
                for (int r = 0; r < nR; ++r) {
                    expr -= instance_.q[i][h][r] * w_.at(i).at(j).at(r);
                }
            }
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

    const bool ok = cplex_.solve();   // true iff a feasible solution exists (also when stopped by the time limit)

    last_solution_ = ExpectedValueProblemSolution();
    last_solution_.feasible = ok;

    const IloCplex::CplexStatus cs = cplex_.getCplexStatus();
    last_solution_.time_limit_reached =
        (cs == IloCplex::AbortTimeLim || cs == IloCplex::AbortDetTimeLim);
    last_solution_.optimal = ok && (cplex_.getStatus() == IloAlgorithm::Optimal);

    // Best bound / gap: available even without an incumbent (bound only).
    try {
        last_solution_.best_bound = cplex_.getBestObjValue();
    }
    catch (IloException&) {
        // keep +infinity
    }
    if (ok) {
        try {
            last_solution_.mip_gap = cplex_.getMIPRelativeGap();
        }
        catch (IloException&) {
            // keep +infinity
        }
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
            if (value < EPS) {
                value = 0.0;
            }
            else if (value > 1.0 - EPS) {
                value = 1.0;
            }
            last_solution_.x[i][r] = value;
        }
    }

    last_solution_.w.clear();
    last_solution_.w.assign(nN, std::vector<std::vector<double>>(nN, std::vector<double>(nR, 0.0)));

    for (const auto& [i, row] : w_) {
        for (const auto& [j, col] : row) {
            for (const auto& [r, var] : col) {
                double value = cplex_.getValue(var);
                if (value < EPS) {
                    value = 0.0;
                }
                else if (value > 1.0 - EPS) {
                    value = 1.0;
                }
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

int run_expected_value_problem(const std::string& instance_name,
    double time_limit_seconds, bool export_model_flag, ExpectedValueResult* out_result) {

    std::filesystem::create_directories("output");

    Instance inst = read_instance(instance_name);

    ExpectedValueResult result;
    const auto start_time = std::chrono::steady_clock::now();

    if (inst.nR > 20) {
        std::cerr << "Refusing to build the deterministic equivalent for '" << instance_name
            << "': nR = " << inst.nR << " would need on the order of 2^" << inst.nR
            << " scenarios plus a comparable multiple of non-anticipativity constraints -- "
            "far beyond what this validation-only formulation is meant for. Use a smaller "
            "instance instead.\n";
        result.feasible = false;
        result.time_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
        write_expected_value_results_json(inst, instance_name, result);
        if (out_result) *out_result = result;
        return 1;
    }

    ExpectedValueProblem evp(inst);
    evp.build();

    if (export_model_flag) {
        evp.export_model("output/expected_value_problem_" + instance_name + ".lp");
    }
    const bool ok = evp.solve();

    result.time_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
    result.feasible = ok;

    if (!ok) {
        std::cerr << "[expected_value_problem] The expected value problem is infeasible\n";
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

    write_expected_value_results_json(inst, instance_name, result);
    if (out_result) *out_result = result;

    std::cout << "[expected_value_problem] value = " << result.objective_value << std::endl;

    return 0;
}
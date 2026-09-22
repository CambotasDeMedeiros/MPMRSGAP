// deterministic_equivalent.cpp
// -----------------------------------------------------------------------
// See deterministic_equivalent.h for the model description, the
// endogenous-uncertainty subtlety it exists to handle, and the
// non-anticipativity derivation.
// -----------------------------------------------------------------------
#include "../include/deterministic_equivalent.h"
#include "../include/constants.h"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>

DeterministicEquivalent::DeterministicEquivalent(const Instance& instance)
    : instance_(instance),
    env_(),
    model_(env_),
    cplex_(env_),
    x_(env_) {
    // Same "agents sorted by non-decreasing period" sanity check as
    // RelaxedSubproblem -- "later agent" eligibility, AND the
    // non-anticipativity known_i() sum, are both decided by AGENT INDEX
    // (j > i / k <= i), not by period value. See class comment.
    for (int i = 1; i < instance_.nN; ++i) {
        if (instance_.t[i] < instance_.t[i - 1]) {
            std::cerr << "Warning: DeterministicEquivalent assumes agents are sorted by "
                "non-decreasing starting period (t), but agent " << i << " (t=" << instance_.t[i]
                << ") comes right after agent " << (i - 1) << " (t=" << instance_.t[i - 1]
                << "). Reallocation eligibility and non-anticipativity (both keyed on agent "
                "index) will not match period order for this instance.\n";
            break;
        }
    }
}

DeterministicEquivalent::~DeterministicEquivalent() {
    env_.end();
}

void DeterministicEquivalent::set_verbose(bool verbose) {
    verbose_ = verbose;
    if (verbose_) {
        cplex_.setOut(env_.out());
    }
    else {
        cplex_.setOut(env_.getNullStream());
    }
}

void DeterministicEquivalent::set_time_limit(double seconds) {
    if (seconds > 0.0) {
        cplex_.setParam(IloCplex::Param::TimeLimit, seconds);
    }
}

void DeterministicEquivalent::build_scenarios() {
    const int nR = instance_.nR;

    if (nR > 20) {
        // Same spirit as ScenarioTree::expand_level's own m > 20
        // warning -- this class enumerates the FULL sample space
        // unconditionally (there is no partial-expansion option here,
        // unlike the tree-based algorithm), so this threshold is hit
        // sooner.
        std::cerr << "Warning: DeterministicEquivalent is enumerating 2^" << nR << " = "
            << (1LL << nR) << " full scenarios, plus non-anticipativity constraints scaling "
            "roughly as nR * 2^(nR-1) * nN^2 -- this class is meant for SMALL validation "
            "instances only; expect this to be extremely slow or to exhaust memory at this size.\n";
    }

    num_scenarios_ = 1LL << nR;
    gamma_.assign(static_cast<std::size_t>(num_scenarios_), std::vector<int>(nR));
    scenario_prob_.assign(static_cast<std::size_t>(num_scenarios_), 1.0);

    for (long long s = 0; s < num_scenarios_; ++s) {
        double prob = 1.0;
        for (int r = 0; r < nR; ++r) {
            const int bit = static_cast<int>((s >> r) & 1LL);
            gamma_[s][r] = bit;
            prob *= bit ? instance_.p[r] : (1.0 - instance_.p[r]);
        }
        scenario_prob_[s] = prob;
    }
}

void DeterministicEquivalent::build() {
    if (built_) {
        throw std::logic_error("DeterministicEquivalent::build() called more than once.");
    }

    const int nN = instance_.nN;
    const int nR = instance_.nR;
    const int nH = instance_.nH;
    const int nT = instance_.nT;

    build_scenarios();

    // ---- Decision variables x_ir -------------------------------------
    x_ = IloArray<IloBoolVarArray>(env_, nN);
    for (int i = 0; i < nN; ++i) {
        x_[i] = IloBoolVarArray(env_);
        for (int r = 0; r < nR; ++r) {
            x_[i].add(IloBoolVar(env_, (std::string("x_") + std::to_string(i) + "_" + std::to_string(r)).c_str()));
        }
    }

    // ---- Decision variables w_[s][i][j][r], j strictly later AGENT
    // INDEX than i -- one independent copy per scenario s. ------------
    w_.assign(static_cast<std::size_t>(num_scenarios_), {});
    for (long long s = 0; s < num_scenarios_; ++s) {
        for (int i = 0; i < nN; ++i) {
            for (int j = i + 1; j < nN; ++j) {
                for (int r = 0; r < nR; ++r) {
                    IloBoolVar var(env_, (std::string("w_") + std::to_string(s) + "_" + std::to_string(i)
                        + "_" + std::to_string(j) + "_" + std::to_string(r)).c_str());
                    w_[s][i][j][r] = var;
                }
            }
        }
    }

    // ---- Objective: max sum_ir a_ir x_ir
    //                  - sum_s rho^s * sum_{i,j>i,r} c_ijr * w[s][i][j][r] ---
    IloExpr obj(env_);
    for (int i = 0; i < nN; ++i) {
        for (int r = 0; r < nR; ++r) {
            obj += instance_.a[i][r] * x_[i][r];
        }
    }
    for (long long s = 0; s < num_scenarios_; ++s) {
        const double rho = scenario_prob_[s];
        if (rho <= 0.0) {
            continue;   // zero-probability scenario (e.g. p_r exactly 0 or 1) contributes nothing
        }
        for (int i = 0; i < nN; ++i) {
            for (int j = i + 1; j < nN; ++j) {
                for (int r = 0; r < nR; ++r) {
                    obj -= rho * instance_.c[i][j][r] * w_[s][i][j][r];
                }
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
    // agent(s) -- fidelity to MasterProblem::build(); see that class's
    // own comment for why this is part of the model itself. -----------
    std::vector<int> last_period_agents;
    for (int i = 0; i < nN; ++i) {
        if (instance_.t[i] == nT) {
            last_period_agents.push_back(i);
        }
    }
    for (int i : last_period_agents) {
        for (int h = 0; h < nH; ++h) {
            IloExpr expr(env_);
            for (int r = 0; r < nR; ++r) {
                expr += instance_.q[i][h][r] * x_[i][r];
            }
            model_.add(expr <= instance_.Q[i][h]);
            expr.end();
        }
    }

    // ---- Per-scenario eligibility + capacity --------------------------
    for (long long s = 0; s < num_scenarios_; ++s) {
        for (int i = 0; i < nN; ++i) {
            // Eligibility: sum_{j>i} w[s][i][j][r] <= gamma_r^s * x_ir.
            // gamma_r^s is a known 0/1 CONSTANT for this fixed s, so
            // this is linear in x_ir (skipped entirely if i has no
            // later agent at all -- nothing to constrain).
            if (i + 1 < nN) {
                for (int r = 0; r < nR; ++r) {
                    IloExpr expr(env_);
                    for (int j = i + 1; j < nN; ++j) {
                        expr += w_[s][i][j][r];
                    }
                    model_.add(expr <= static_cast<double>(gamma_[s][r]) * x_[i][r]);
                    expr.end();
                }
            }

            // Capacity, per resource h:
            //   sum_r q_i^h_r * gamma_r^s * x_ir      (this scenario's own realized demand)
            //   + sum_{k<i} sum_r q_i^h_r * w[s][k][i][r]   (inbound)
            //   - sum_{j>i} sum_r q_i^h_r * w[s][i][j][r]   (outbound)
            //   <= Q_i^h
            // Unlike RelaxedSubproblem/Subproblem (built for a FIXED
            // x), there is no "degenerate row" special case needed here:
            // x is a variable, so the baseline term is always a genuine
            // (possibly all-zero-coefficient) linear expression, never
            // a precomputed constant.
            for (int h = 0; h < nH; ++h) {
                IloExpr expr(env_);
                for (int r = 0; r < nR; ++r) {
                    if (gamma_[s][r]) {
                        expr += instance_.q[i][h][r] * x_[i][r];
                    }
                }
                for (int k = 0; k < i; ++k) {
                    for (int r = 0; r < nR; ++r) {
                        expr += instance_.q[i][h][r] * w_[s][k][i][r];
                    }
                }
                for (int j = i + 1; j < nN; ++j) {
                    for (int r = 0; r < nR; ++r) {
                        expr -= instance_.q[i][h][r] * w_[s][i][j][r];
                    }
                }
                model_.add(expr <= instance_.Q[i][h]);
                expr.end();
            }
        }
    }

    // ---- Non-anticipativity -------------------------------------------
    // For every agent i with at least one later agent (i.e. real w
    // variables to constrain), every job r2 whose materialization might
    // not yet be known to i, and every pair of scenarios differing only
    // in bit r2: force i's own w decisions identical across that pair
    // unless known_i(r2) = sum_{k<=i} x[k][r2] = 1. See class comment
    // for the full derivation.
    for (int i = 0; i < nN - 1; ++i) {   // i == nN-1 has no w variables at all (no j>i)
        for (int r2 = 0; r2 < nR; ++r2) {
            const long long bit = 1LL << r2;
            for (long long s = 0; s < num_scenarios_; ++s) {
                if (s & bit) {
                    continue;   // process each {s, s|bit} pair exactly once
                }
                const long long s2 = s | bit;

                for (int j = i + 1; j < nN; ++j) {
                    for (int r = 0; r < nR; ++r) {
                        IloExpr diff1(env_);
                        diff1 += w_[s][i][j][r];
                        diff1 -= w_[s2][i][j][r];
                        for (int k = 0; k <= i; ++k) {
                            diff1 -= x_[k][r2];
                        }
                        model_.add(diff1 <= 0.0);
                        diff1.end();

                        IloExpr diff2(env_);
                        diff2 += w_[s2][i][j][r];
                        diff2 -= w_[s][i][j][r];
                        for (int k = 0; k <= i; ++k) {
                            diff2 -= x_[k][r2];
                        }
                        model_.add(diff2 <= 0.0);
                        diff2.end();
                    }
                }
            }
        }
    }

    cplex_.extract(model_);
    cplex_.setParam(IloCplex::Param::Advance, 0);
    set_verbose(false);

    built_ = true;
}

bool DeterministicEquivalent::solve() {
    if (!built_) {
        throw std::logic_error("DeterministicEquivalent::solve() called before build().");
    }

    bool ok = cplex_.solve();
    last_solution_.feasible = ok;

    if (ok) {
        extract_solution();
    }
    else {
        last_solution_.objective_value = 0.0;
        last_solution_.x.clear();
        last_solution_.scenarios.clear();
    }

    return ok;
}

void DeterministicEquivalent::extract_solution() {
    const int nN = instance_.nN;
    const int nR = instance_.nR;

    last_solution_.objective_value = cplex_.getObjValue();
    last_solution_.x.assign(nN, std::vector<double>(nR));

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

    // Per-scenario w: one ScenarioSolution per FULL enumerated scenario
    // s = 0..num_scenarios_-1 (see class comment / build_scenarios()) --
    // nothing is skipped or aggregated here, unlike
    // TreeSolver::per_scenario_solutions(). Mirrors
    // RelaxedSubproblem::extract_solution()'s own read-every-variable-
    // back pattern, just once per scenario instead of once overall.
    last_solution_.scenarios.clear();
    last_solution_.scenarios.reserve(static_cast<std::size_t>(num_scenarios_));

    for (long long s = 0; s < num_scenarios_; ++s) {
        ScenarioSolution scen;
        scen.probability = scenario_prob_[static_cast<std::size_t>(s)];
        scen.gamma = gamma_[static_cast<std::size_t>(s)];
        scen.w.assign(nN, std::vector<std::vector<double>>(nN, std::vector<double>(nR, 0.0)));

        for (const auto& [i, row] : w_[static_cast<std::size_t>(s)]) {
            for (const auto& [j, col] : row) {
                for (const auto& [r, var] : col) {
                    double value = cplex_.getValue(var);
                    if (value < EPS) {
                        value = 0.0;
                    }
                    else if (value > 1.0 - EPS) {
                        value = 1.0;
                    }
                    scen.w[i][j][r] = value;
                }
            }
        }

        last_solution_.scenarios.push_back(std::move(scen));
    }
}

double DeterministicEquivalent::get_objective_value() const {
    if (!last_solution_.feasible) {
        throw std::logic_error("get_objective_value() called with no feasible solution available.");
    }
    return last_solution_.objective_value;
}

void DeterministicEquivalent::export_model(const std::string& filename) {
    if (!built_) {
        throw std::logic_error("DeterministicEquivalent::export_model called before build().");
    }
    cplex_.exportModel(filename.c_str());
}

int run_deterministic_equivalent(const std::string& instance_name,
    double time_limit_seconds, bool export_model_flag) {

    Instance inst = read_instance(instance_name);

    if (inst.nR > 20) {
        std::cerr << "Refusing to build the deterministic equivalent for '" << instance_name
            << "': nR = " << inst.nR << " would need on the order of 2^" << inst.nR
            << " scenarios plus a comparable multiple of non-anticipativity constraints -- "
            "far beyond what this validation-only formulation is meant for. Use a smaller "
            "instance instead.\n";
        return 1;
    }

    DeterministicEquivalent de(inst);
    de.set_time_limit(time_limit_seconds);
    de.build();

    if (export_model_flag) {
        std::filesystem::create_directories("output");
        de.export_model("output/deterministic_equivalent_" + instance_name + ".lp");
    }

    std::cout << "\n[deterministic_equivalent] '" << instance_name << "': built with "
        << de.num_scenarios() << " scenarios; solving...\n";

    const auto start = std::chrono::steady_clock::now();
    const bool ok = de.solve();
    const auto end = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(end - start).count();

    if (!ok) {
        std::cout << "[deterministic_equivalent] '" << instance_name
            << "': INFEASIBLE (or no solution found within the time limit) after "
            << elapsed << "s.\n";
        return 1;
    }

    const DeterministicEquivalentSolution& sol = de.get_solution();
    std::cout << "[deterministic_equivalent] '" << instance_name << "': objective = "
        << sol.objective_value << "  (solved in " << elapsed << "s)\n";

    return 0;
}
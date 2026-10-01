// saa_recourse.cpp
// -----------------------------------------------------------------------
// See saa_recourse.h to see why this exists.
// -----------------------------------------------------------------------
#include "../include/saa_recourse.h"
#include "../include/constants.h"

#include <map>
#include <stdexcept>
#include <string>

SAASample draw_saa_sample(const Instance& inst, int K, std::mt19937_64& rng) {
    if (K <= 0) throw std::invalid_argument("draw_saa_sample: K must be positive.");
    std::map<std::vector<int>, int> counts;
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    for (int k = 0; k < K; ++k) {
        std::vector<int> g(inst.nR);
        for (int r = 0; r < inst.nR; ++r) g[r] = (unit(rng) < inst.p[r]) ? 1 : 0;
        ++counts[g];
    }
    SAASample s;
    for (const auto& [g, c] : counts) {
        s.gamma.push_back(g);
        s.weight.push_back(static_cast<double>(c) / K);
    }
    return s;
}

SAARecourse::SAARecourse(const Instance& instance, const std::vector<std::vector<double>>& x,
    const SAASample& sample)
    : instance_(instance), x_(x), sample_(sample), env_(), model_(env_), cplex_(env_) {}

SAARecourse::~SAARecourse() { env_.end(); }

void SAARecourse::set_verbose(bool verbose) {
    verbose_ = verbose;
    cplex_.setOut(verbose ? env_.out() : env_.getNullStream());
}

void SAARecourse::set_time_limit(double seconds) {
    if (seconds > 0.0) cplex_.setParam(IloCplex::Param::TimeLimit, seconds);
}

void SAARecourse::build() {
    if (built_) throw std::logic_error("SAARecourse::build() called more than once.");

    const int nN = instance_.nN, nR = instance_.nR, nH = instance_.nH;
    const int S = static_cast<int>(sample_.gamma.size());

    std::vector<int> owner_of(nR, -1);
    std::vector<std::vector<int>> owned(nN);
    for (int i = 0; i < nN; ++i)
        for (int r = 0; r < nR; ++r)
            if (x_[i][r] > 0.5) { owner_of[r] = i; owned[i].push_back(r); }

    // later[i]: every other agent j with t_j >= t_i (peers bidirectional, later one-directional)
    std::vector<std::vector<int>> later(nN);
    for (int i = 0; i < nN; ++i)
        for (int j = 0; j < nN; ++j)
            if (j != i && instance_.t[j] >= instance_.t[i]) later[i].push_back(j);

    // ---- Variables ------------------------------------------------------
    w_.assign(S, {});
    for (int k = 0; k < S; ++k)
        for (int i = 0; i < nN; ++i) {
            if (owned[i].empty() || later[i].empty()) continue;
            for (int j : later[i])
                for (int r : owned[i]) {
                    w_[k][i][j][r] = IloBoolVar(env_, (std::string("w_") + std::to_string(k) + "_"
                        + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(r)).c_str());
                    has_variables_ = true;
                }
        }

    // ---- Objective: MIN expected reallocation cost -----------------------
    IloExpr obj(env_);
    for (int k = 0; k < S; ++k)
        for (const auto& [i, row] : w_[k])
            for (const auto& [j, col] : row)
                for (const auto& [r, var] : col)
                    obj += sample_.weight[k] * instance_.c[i][j][r] * var;
    model_.add(IloMinimize(env_, obj));
    obj.end();

    // ---- Eligibility: sum_j w[k][i][j][r] <= gamma^k_r --------------------
    for (int k = 0; k < S; ++k)
        for (int i = 0; i < nN; ++i) {
            if (owned[i].empty() || later[i].empty()) continue;
            for (int r : owned[i]) {
                IloExpr e(env_);
                for (int j : later[i]) e += w_[k][i].at(j).at(r);
                model_.add(e <= static_cast<double>(sample_.gamma[k][r]));
                e.end();
            }
        }

    // ---- Capacity per scenario, agent, resource ---------------------------
    for (int k = 0; k < S; ++k)
        for (int i = 0; i < nN; ++i)
            for (int h = 0; h < nH; ++h) {
                double demand = 0.0;
                for (int r : owned[i]) if (sample_.gamma[k][r]) demand += instance_.q[i][h][r];

                IloExpr e(env_);
                bool has_terms = false;
                if (!later[i].empty())
                    for (int j : later[i])
                        for (int r : owned[i]) { e -= instance_.q[i][h][r] * w_[k][i].at(j).at(r); has_terms = true; }
                for (int s = 0; s < nN; ++s) {
                    if (s == i || owned[s].empty() || instance_.t[i] < instance_.t[s]) continue;  // i not a target of s
                    for (int r : owned[s]) { e += instance_.q[i][h][r] * w_[k][s].at(i).at(r); has_terms = true; }
                }
                const double rhs = instance_.Q[i][h] - demand;
                if (has_terms) model_.add(e <= rhs);
                else if (rhs < -EPS) structurally_infeasible_ = true;
                e.end();
            }

    // ---- Non-anticipativity ----------------------------------------------
    // Agent i knows gamma_r for every job r whose owner o has t_o <= t_i.
    // Scenarios with the same "known" pattern must give identical w[.][i][.][.].
    for (int i = 0; i < nN; ++i) {
        if (owned[i].empty() || later[i].empty()) continue;

        std::vector<int> known_jobs;
        for (int r = 0; r < nR; ++r)
            if (owner_of[r] >= 0 && instance_.t[owner_of[r]] <= instance_.t[i]) known_jobs.push_back(r);

        std::map<std::vector<int>, int> first_of;
        for (int k = 0; k < S; ++k) {
            std::vector<int> sig;
            sig.reserve(known_jobs.size());
            for (int r : known_jobs) sig.push_back(sample_.gamma[k][r]);

            auto it = first_of.find(sig);
            if (it == first_of.end()) { first_of[sig] = k; continue; }
            const int k0 = it->second;
            for (int j : later[i])
                for (int r : owned[i]) {
                    if (!sample_.gamma[k][r]) continue;   // r is known to i => gamma equal => both forced 0
                    model_.add(w_[k][i].at(j).at(r) == w_[k0][i].at(j).at(r));
                }
        }
    }

    if (has_variables_ && !structurally_infeasible_) {
        cplex_.extract(model_);
        cplex_.setParam(IloCplex::Param::Advance, 0);
        cplex_.setParam(IloCplex::Param::Threads, master_threads);
        cplex_.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, cplex_mip_gap);
        cplex_.setParam(IloCplex::Param::MIP::Tolerances::AbsMIPGap, cplex_mip_gap);
        cplex_.setParam(IloCplex::Param::MIP::Tolerances::Integrality, EPS);
        set_verbose(false);
    }
    built_ = true;
}

bool SAARecourse::solve() {
    if (!built_) throw std::logic_error("SAARecourse::solve() called before build().");

    last_solution_ = SAARecourseSolution();

    if (structurally_infeasible_) return false;

    if (!has_variables_) {   // nothing to decide, everything fits
        last_solution_.feasible = true;
        last_solution_.optimal = true;
        last_solution_.best_bound = 0.0;
        extract_solution();
        return true;
    }

    const bool ok = cplex_.solve();
    last_solution_.feasible = ok;
    const IloCplex::CplexStatus cs = cplex_.getCplexStatus();
    last_solution_.time_limit_reached = (cs == IloCplex::AbortTimeLim || cs == IloCplex::AbortDetTimeLim);
    last_solution_.optimal = ok && cplex_.getStatus() == IloAlgorithm::Optimal;
    try { last_solution_.best_bound = cplex_.getBestObjValue(); }
    catch (IloException&) {}
    if (ok) {
        last_solution_.recourse_cost = cplex_.getObjValue();
        extract_solution();
    }
    return ok;
}

void SAARecourse::extract_solution() {
    const int nN = instance_.nN, nR = instance_.nR;
    const int S = static_cast<int>(sample_.gamma.size());
    last_solution_.scenarios.clear();
    last_solution_.scenarios.reserve(S);
    for (int k = 0; k < S; ++k) {
        ScenarioSolution scen;
        scen.probability = sample_.weight[k];
        scen.gamma = sample_.gamma[k];
        scen.w.assign(nN, std::vector<std::vector<double>>(nN, std::vector<double>(nR, 0.0)));
        if (has_variables_) {
            for (const auto& [i, row] : w_[k])
                for (const auto& [j, col] : row)
                    for (const auto& [r, var] : col) {
                        double v = cplex_.getValue(var);
                        scen.w[i][j][r] = (v > 0.5) ? 1.0 : 0.0;
                    }
        }
        last_solution_.scenarios.push_back(std::move(scen));
    }
}

void SAARecourse::export_model(const std::string& filename) {
    if (!built_) throw std::logic_error("SAARecourse::export_model called before build().");
    if (!has_variables_ || structurally_infeasible_) return;
    cplex_.exportModel(filename.c_str());
}
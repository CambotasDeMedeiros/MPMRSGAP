// read_instance.cpp
// -----------------------------------------------------------------------
// Reader for MPMRSGAP instances: Multi-Period Multi-Resource Stochastic Generalized Assignment Problem
//
// File format (flat token stream, whitespace/newlines are cosmetic only
// -- exactly like Beasley's OR-Library GAP files):
//
//   nN nR nH nT
//   t_1 ... t_nN
//   p_1 ... p_nR
//   a_{i,r}   for i=1..nN, r=1..nR      (nN rows of nR values)
//   Q_{i,h}   for i=1..nN, h=1..nH      (nN rows of nH values)
//   q_{i,r}^h for i=1..nN, h=1..nH, r=1..nR   (nN*nH rows of nR values)
//   c_{i,j,r} for i=1..nN, j=1..nN, r=1..nR   (nN*nN rows of nR values)
// 
// It is assumed that the agents are sorted by non-decreasing order of starting period.
//
// See generate_instance.py for the full description of every parameter.
// -----------------------------------------------------------------------

#include "../include/read_instance.h"
#include "../include/constants.h"
#include <filesystem>
#include <algorithm>


Instance read_instance(const std::string& instance_name) {

    const std::string path = "instances/" + instance_name + ".txt";

    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("Could not open instance file: " + path);
    }

    Instance inst;

    inst.nN = read_token<int>(in, "nN");
    inst.nR = read_token<int>(in, "nR");
    inst.nH = read_token<int>(in, "nH");
    inst.nT = read_token<int>(in, "nT");

    const int nN = inst.nN, nR = inst.nR, nH = inst.nH;

    // t_i
    inst.t.resize(nN);
    for (int i = 0; i < nN; ++i) {
        inst.t[i] = read_token<int>(in, "t_i"); 
    }

    // p_r
    inst.p.resize(nR);
    for (int r = 0; r < nR; ++r) {
        inst.p[r] = read_token<double>(in, "p_r");
    }

    // a_{ir}
    inst.a.assign(nN, std::vector<int>(nR));
    for (int i = 0; i < nN; ++i)
        for (int r = 0; r < nR; ++r)
            inst.a[i][r] = read_token<int>(in, "a_ir");

    // Q_i^h
    inst.Q.assign(nN, std::vector<int>(nH));
    for (int i = 0; i < nN; ++i)
        for (int h = 0; h < nH; ++h)
            inst.Q[i][h] = read_token<int>(in, "Q_i^h");

    // q_{ir}^h, laid out as nN * nH rows of nR values
    inst.q.assign(nN, std::vector<std::vector<int>>(nH, std::vector<int>(nR)));
    for (int i = 0; i < nN; ++i)
        for (int h = 0; h < nH; ++h)
            for (int r = 0; r < nR; ++r)
                inst.q[i][h][r] = read_token<int>(in, "q_ir^h");

    // c_{ijr}, laid out as nN * nN rows of nR values
    inst.c.assign(nN, std::vector<std::vector<int>>(nN, std::vector<int>(nR)));
    for (int i = 0; i < nN; ++i)
        for (int j = 0; j < nN; ++j)
            for (int r = 0; r < nR; ++r)
                inst.c[i][j][r] = read_token<int>(in, "c_ijr");

    return inst;
}

void print_summary(const Instance& inst) {
    std::cout << "Instance summary\n";
    std::cout << "  nN (agents)        = " << inst.nN << "\n";
    std::cout << "  nR (jobs)          = " << inst.nR << "\n";
    std::cout << "  nH (resource types)= " << inst.nH << "\n";
    std::cout << "  nT (periods)       = " << inst.nT << "\n\n";

    std::cout << "  t_i (starting period):\n    ";
    for (int v : inst.t) std::cout << v << " ";
    std::cout << "\n\n";

    std::cout << "  p_r (materialization probability):\n    ";
    for (double v : inst.p) std::cout << v << " ";
    std::cout << "\n\n";

    std::cout << "  a_ir (revenue), first agent's row:\n    ";
    for (int v : inst.a[0]) std::cout << v << " ";
    std::cout << "\n\n";

    std::cout << "  Q_i^h (capacity), all agents:\n";
    for (int i = 0; i < inst.nN; ++i) {
        std::cout << "    agent " << i << ": ";
        for (int v : inst.Q[i]) std::cout << v << " ";
        std::cout << "\n";
    }

    std::cout << "\n  q_ir^h, agent 0, resource 0:\n    ";
    for (int v : inst.q[0][0]) std::cout << v << " ";
    std::cout << "\n\n";

    std::cout << "  c_ijr, agent 0 -> agent 1:\n    ";
    if (inst.nN > 1) {
        for (int v : inst.c[0][1]) std::cout << v << " ";
    }
    std::cout << "\n";
}

std::string make_short_name(const std::string name, const bool active_pruning_condition, const bool active_warm_start, const bool active_lagrangian_cuts) {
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
    if (active_lagrangian_cuts) {
        short_name += "-L";
        if (lagrangian_all_ones_only) short_name += "1";   // keep the all-ones-only runs from overwriting the general ones	
    }   // keep Lagrangian runs from overwriting the plain ones
    if (name != "LBBD" && overassignment_cuts) {
        short_name += "-OVER_CUTS";
    }
    std::transform(short_name.begin(), short_name.end(), short_name.begin(),
        [](unsigned char c) { return std::tolower(c); });
    return short_name;
}

double first_stage_revenue(const Instance& inst, const std::vector<std::vector<double>>& x) {
    double f = 0.0;
    for (int i = 0; i < inst.nN; ++i) {
        for (int r = 0; r < inst.nR; ++r) {
            if (x[i][r] > 0.5) f += inst.a[i][r];
        }
    }
    if (bool_penalty_for_no_materialization) {
        for (int i = 0; i < inst.nN; ++i) {
            for (int r = 0; r < inst.nR; ++r) {
                f += -inst.a[i][r] * x[i][r] * value_penalty_for_no_materialization * (1 - inst.p[r]);
            }
        }
    }

    return f;
}
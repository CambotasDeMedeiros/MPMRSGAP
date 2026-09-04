#include "../include/read_instance.h"

Instance read_instance(const std::string& instance_name) {

    // read_instance.cpp
    // -----------------------------------------------------------------------
    // Reader for GAP-U instances: Generalized Assignment Problem with job
    // availability Uncertainty, multiple Resource types and multiple periods.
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
    // See generate_instance.py for the full description of every parameter.
    // -----------------------------------------------------------------------

    const std::string path = "instances\\" + instance_name + ".txt";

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

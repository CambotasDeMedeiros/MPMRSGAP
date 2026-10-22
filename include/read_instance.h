#pragma once
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <stdexcept>

struct Instance {
    int nN = 0;   // number of agents
    int nR = 0;   // number of jobs
    int nH = 0;   // number of resource types
    int nT = 0;   // number of periods

    std::vector<int>    t;   // t[i]              : starting period of agent i
    std::vector<double> p;   // p[r]              : probability job r materializes

    std::vector<std::vector<int>> a;   // a[i][r]        : revenue
    std::vector<std::vector<int>> Q;   // Q[i][h]        : capacity

    // q[i][h][r] : consumption of resource h by job r at agent i - NOTE: physically stored as [agent][resource][job], despite the q_ir^h notation used in comments elsewhere
    std::vector<std::vector<std::vector<int>>> q;

    // c[i][j][r] : cost of reassigning job r from agent i to agent j
    std::vector<std::vector<std::vector<int>>> c;
};

// Reads the next token as type T, throwing a descriptive error on failure/EOF.
template <typename T>
T read_token(std::istream& in, const std::string& what) {
    T value;
    if (!(in >> value)) {
        throw std::runtime_error("Unexpected end of file (or bad token) while reading: " + what);
    }
    return value;
}

Instance read_instance(const std::string& instance_name);

void print_summary(const Instance& inst);

std::string make_short_name(const std::string name, const bool active_pruning_condition, const bool active_warm_start, const bool active_lagrangian_cuts);

double first_stage_revenue(const Instance& inst, const std::vector<std::vector<double>>& x);
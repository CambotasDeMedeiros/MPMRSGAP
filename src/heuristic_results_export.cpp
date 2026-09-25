// heuristic_results_export.cpp
// -----------------------------------------------------------------------
// See heuristic_results_export.h for the shape of the output and why it
// isn't a byte-for-byte clone of write_results_json.
// -----------------------------------------------------------------------
#include "../include/heuristic_results_export.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace {

    // Duplicated from results_export.cpp rather than shared: both are
    // small, private helpers local to each exporter's own anonymous
    // namespace, same as results_export.cpp itself does.
    std::string json_escape(const std::string& s) {
        std::string out;
        out.reserve(s.size());
        for (char c : s) {
            switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            default:   out += c;
            }
        }
        return out;
    }

    std::string num(double v) {
        std::ostringstream oss;
        oss << std::setprecision(10) << v;
        return oss.str();
    }

    // sum_ir a_ir over the entries of x that are set -- same convention
    // solver_runner.cpp computes inline for its own MRGAP block, needed
    // here since HeuristicRunnerResult stores mrgap_x but not a
    // separately-tracked mrgap objective.
    double revenue_of(const Instance& instance, const std::vector<std::vector<double>>& x) {
        double revenue = 0.0;
        for (int i = 0; i < instance.nN && i < static_cast<int>(x.size()); ++i) {
            for (int r = 0; r < instance.nR && r < static_cast<int>(x[i].size()); ++r) {
                if (x[i][r] > 0.5) {
                    revenue += instance.a[i][r];
                }
            }
        }
        return revenue;
    }

    // Sparse {job, agent} list for every x_ir = 1 -- same convention as
    // results_export.cpp's own assignment blocks.
    void write_assignment(std::ofstream& out, const Instance& instance,
        const std::vector<std::vector<double>>& x) {
        out << "[";
        bool first = true;
        for (int i = 0; i < instance.nN && i < static_cast<int>(x.size()); ++i) {
            for (int r = 0; r < instance.nR && r < static_cast<int>(x[i].size()); ++r) {
                if (x[i][r] > 0.5) {
                    if (!first) out << ", ";
                    out << "{\"job\": " << r << ", \"agent\": " << i << "}";
                    first = false;
                }
            }
        }
        out << "]";
    }

} // namespace

void write_heuristic_results_json(const Instance& instance, const std::string& instance_name,
    const HeuristicRunnerResult& result, const std::string& output_dir) {

    std::filesystem::create_directories(output_dir);
    const std::string path = output_dir + "/" + instance_name + "_heuristic.json";

    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("write_heuristic_results_json: could not open " + path + " for writing.");
    }

    out << "{\n";
    out << "  \"instance\": \"" << json_escape(instance_name) << "\",\n";
    out << "  \"agent_period\": [";
    for (int i = 0; i < instance.nN; ++i) {
        out << instance.t[i];
        if (i + 1 < instance.nN) out << ", ";
    }
    out << "],\n";

    out << "  \"heuristic\": {\n"
        << "    \"feasible\": " << (result.feasible ? "true" : "false") << ",\n"
        << "    \"revenue\": " << num(result.revenue) << ",\n"
        << "    \"recourse_cost\": " << num(result.recourse_cost) << ",\n"
        << "    \"objective\": " << num(result.objective_value) << ",\n"
        << "    \"outer_rounds_run\": " << result.outer_rounds_run << ",\n"
        << "    \"cache_size\": " << result.cache_size << ",\n"
        << "    \"time_sec\": " << num(result.time_sec) << "\n"
        << "  },\n";

    out << "  \"mrgap\": {\n"
        << "    \"objective\": " << num(revenue_of(instance, result.mrgap_x)) << ",\n"
        << "    \"time_sec\": " << num(result.mrgap_time_sec) << "\n"
        << "  },\n";

    out << "  \"MPMRSGAP assignment\": ";
    if (result.feasible) {
        write_assignment(out, instance, result.x);
    }
    else {
        out << "[]";
    }
    out << ",\n";

    out << "  \"MRGAP assignment\": ";
    write_assignment(out, instance, result.mrgap_x);
    out << "\n";

    out << "}\n";
}
// other_runners_results_export.cpp
// -----------------------------------------------------------------------
// See other_runners_results_export.h for the shape of each output file
// and why it isn't a byte-for-byte clone of the other exporters.
// -----------------------------------------------------------------------
#include "../include/other_runners_results_export.h"
#include "../include/constants.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <cmath>
#include <stdexcept>

namespace {

    // Duplicated from results_export.cpp / heuristic_results_export.cpp /
    // deterministic_equivalent_results_export.cpp / classic_lbbd_results_export.cpp
    // rather than shared -- each exporter in this project keeps these as
    // small, private helpers local to its own anonymous namespace; same
    // convention already established by every other one.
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

    std::string num_or_null(double v) {
        return std::isfinite(v) ? num(v) : std::string("null");
    }

    void write_agent_period(std::ofstream& out, const Instance& instance) {
        out << "  \"agent_period\": [";
        for (int i = 0; i < instance.nN; ++i) {
            out << instance.t[i];
            if (i + 1 < instance.nN) out << ", ";
        }
        out << "],\n";
    }

    // Sparse {job, agent} list for every x_ir = 1 -- same convention as
    // every other exporter's own assignment blocks.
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

    // Sparse {job, from, to, type} list for every w_ijr = 1 -- same
    // convention as results_export.cpp / deterministic_equivalent_results_export.cpp.
    void write_reassignments(std::ofstream& out, const Instance& instance,
        const std::vector<std::vector<std::vector<double>>>& w) {
        out << "[";
        bool first = true;
        if (!w.empty()) {
            for (int i = 0; i < instance.nN; ++i) {
                for (int j = 0; j < instance.nN; ++j) {
                    for (int r = 0; r < instance.nR; ++r) {
                        if (w[i][j][r] > 0.5) {
                            if (!first) out << ", ";
                            const char* kind = (instance.t[i] == instance.t[j]) ? "peer" : "forward";
                            out << "{\"job\": " << r << ", \"from\": " << i << ", \"to\": " << j
                                << ", \"type\": \"" << kind << "\"}";
                            first = false;
                        }
                    }
                }
            }
        }
        out << "]";
    }

    // EV model only: w is CONTINUOUS (expected amount of job r moved), so
    // export the amount instead of thresholding at 0.5.
    void write_fractional_reassignments(std::ofstream& out, const Instance& instance,
        const std::vector<std::vector<std::vector<double>>>& w) {
        out << "[";
        bool first = true;
        if (!w.empty()) {
            for (int i = 0; i < instance.nN; ++i) {
                for (int j = 0; j < instance.nN; ++j) {
                    for (int r = 0; r < instance.nR; ++r) {
                        if (w[i][j][r] > EPS) {
                            if (!first) out << ", ";
                            const char* kind = (instance.t[i] == instance.t[j]) ? "peer" : "forward";
                            out << "{\"job\": " << r << ", \"from\": " << i << ", \"to\": " << j
                                << ", \"amount\": " << num(w[i][j][r])
                                << ", \"type\": \"" << kind << "\"}";
                            first = false;
                        }
                    }
                }
            }
        }
        out << "]";
    }

} // namespace

void write_wait_and_see_results_json(const Instance& instance, const std::string& instance_name,
    const WaitAndSeeResult& result, const std::string& output_dir) {

    std::filesystem::create_directories(output_dir);
    const std::string path = output_dir + "/" + instance_name + "_wait_and_see.json";

    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("write_wait_and_see_results_json: could not open " + path + " for writing.");
    }

    out << "{\n";
    out << "  \"instance\": \"" << json_escape(instance_name) << "\",\n";
    write_agent_period(out, instance);

    out << "  \"wait_and_see\": {\n"
        << "    \"feasible\": " << (result.feasible ? "true" : "false") << ",\n"
        << "    \"expected_value\": " << num_or_null(result.expected_value) << ",\n"
        << "    \"upper_bound\": " << num_or_null(result.upper_bound) << ",\n"
        << "    \"all_optimal\": " << (result.all_optimal ? "true" : "false") << ",\n"
        << "    \"time_sec\": " << num(result.time_sec) << ",\n"
        << "    \"num_scenarios\": " << result.scenarios.size() << "\n"
        << "  },\n";

    // scenarios: one entry per enumerated gamma, EACH with its own optimal
    // x (perfect information -- see header comment for why this differs
    // from every other exporter's single shared assignment).
    out << "  \"scenarios\": [\n";
    for (std::size_t s = 0; s < result.scenarios.size(); ++s) {
        const WaitAndSeeScenarioResult& scen = result.scenarios[s];
        out << "    {\n"
            << "      \"probability\": " << num(scen.probability) << ",\n"
            << "      \"feasible\": " << (scen.feasible ? "true" : "false") << ",\n"
            << "      \"objective\": " << (scen.feasible ? num(scen.objective_value) : std::string("null")) << ",\n";

        out << "      \"gamma\": [";
        for (int r = 0; r < instance.nR; ++r) {
            out << (r < static_cast<int>(scen.gamma.size()) ? scen.gamma[r] : 0);
            if (r + 1 < instance.nR) out << ", ";
        }
        out << "],\n";

        out << "      \"assignment\": ";
        if (scen.feasible) {
            write_assignment(out, instance, scen.x);
        }
        else {
            out << "[]";
        }
        out << ",\n";

        out << "      \"reassignments\": ";
        write_reassignments(out, instance, scen.w);
        out << "\n    }";
        if (s + 1 < result.scenarios.size()) out << ",";
        out << "\n";
    }
    out << "  ]\n";

    out << "}\n";
}

void write_expected_value_results_json(const Instance& instance, const std::string& instance_name,
    const ExpectedValueResult& result, const std::string& output_dir) {

    std::filesystem::create_directories(output_dir);
    const std::string path = output_dir + "/" + instance_name + "_expected_value.json";

    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("write_expected_value_results_json: could not open " + path + " for writing.");
    }

    out << "{\n";
    out << "  \"instance\": \"" << json_escape(instance_name) << "\",\n";
    write_agent_period(out, instance);

    out << "  \"expected_value\": {\n"
        << "    \"feasible\": " << (result.feasible ? "true" : "false") << ",\n"
        << "    \"optimal\": " << (result.optimal ? "true" : "false") << ",\n"
        << "    \"time_limit_reached\": " << (result.time_limit_reached ? "true" : "false") << ",\n"
        << "    \"objective\": " << (result.feasible ? num(result.objective_value) : std::string("null")) << ",\n"
        << "    \"best_bound\": " << num_or_null(result.best_bound) << ",\n"
        << "    \"mip_gap\": " << num_or_null(result.mip_gap) << ",\n"
        << "    \"time_sec\": " << num(result.time_sec) << "\n"
        << "  },\n";

    out << "  \"eev\": {\n"
        << "    \"evaluated\": " << (result.eev_evaluated ? "true" : "false") << ",\n"
        << "    \"feasible\": " << (result.eev_feasible ? "true" : "false") << ",\n"
        << "    \"revenue\": " << (result.eev_evaluated ? num(result.eev_revenue) : std::string("null")) << ",\n"
        << "    \"recourse_cost\": " << (result.eev_feasible ? num(result.eev_recourse_cost) : std::string("null")) << ",\n"
        << "    \"value\": " << num_or_null(result.eev) << ",\n"
        << "    \"time_sec\": " << num(result.eev_time_sec) << "\n"
        << "  },\n";

    out << "  \"assignment\": ";
    if (result.feasible) {
        write_assignment(out, instance, result.x);
    }
    else {
        out << "[]";
    }
    out << ",\n";

    out << "  \"reassignments\": ";
    if (result.feasible) {
        write_fractional_reassignments(out, instance, result.w);
    }
    else {
        out << "[]";
    }
    out << "\n";

    out << "}\n";
}
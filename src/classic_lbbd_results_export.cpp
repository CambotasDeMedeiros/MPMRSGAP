// classic_lbbd_results_export.cpp
// -----------------------------------------------------------------------
// See classic_lbbd_results_export.h for the shape of the output and why
// it isn't a byte-for-byte clone of write_results_json.
// -----------------------------------------------------------------------
#include "../include/classic_lbbd_results_export.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace {

    // Duplicated from results_export.cpp / heuristic_results_export.cpp /
    // deterministic_equivalent_results_export.cpp rather than shared --
    // each exporter keeps these as small, private helpers local to its
    // own anonymous namespace, same convention already established by
    // the other exporters in this project.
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

} // namespace

void write_classic_lbbd_results_json(const Instance& instance, const std::string& instance_name,
    const RunResult& result, const std::string& output_dir) {

    std::filesystem::create_directories(output_dir);
    const std::string path = output_dir + "/" + instance_name + "_" + result.solver_name + ".json";

    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("write_classic_lbbd_results_json: could not open " + path + " for writing.");
    }

    out << "{\n";
    out << "  \"instance\": \"" << json_escape(instance_name) << "\",\n";
    out << "  \"agent_period\": [";
    for (int i = 0; i < instance.nN; ++i) {
        out << instance.t[i];
        if (i + 1 < instance.nN) out << ", ";
    }
    out << "],\n";

    out << "  \"classic_lbbd\": {\n"
        << "    \"feasible\": " << (result.nlbbd_feasible ? "true" : "false") << ",\n"
        << "    \"objective\": " << num(result.nlbbd_objective) << ",\n"
        << "    \"time_sec\": " << num(result.nlbbd_time_sec) << ",\n"
        << "    \"iterations\": " << result.iterations << ",\n"
        << "    \"lb\": " << num(result.lb) << ",\n"
        << "    \"ub\": " << num(result.ub) << ",\n"
        << "    \"gap\": " << num(result.gap) << "\n"
        << "  },\n";

    out << "  \"mrgap\": {\n"
        << "    \"feasible\": " << (result.mrgap_feasible ? "true" : "false") << ",\n"
        << "    \"objective\": " << num(result.mrgap_objective) << ",\n"
        << "    \"time_sec\": " << num(result.mrgap_time_sec) << "\n"
        << "  },\n";

    out << "  \"MPMRSGAP assignment\": [";
    {
        bool first = true;
        if (result.nlbbd_feasible) {
            for (int i = 0; i < instance.nN; ++i) {
                for (int r = 0; r < instance.nR; ++r) {
                    if (i < static_cast<int>(result.mpmrsgap_x.size()) &&
                        r < static_cast<int>(result.mpmrsgap_x[i].size()) &&
                        result.mpmrsgap_x[i][r] > 0.5) {
                        if (!first) out << ", ";
                        out << "{\"job\": " << r << ", \"agent\": " << i << "}";
                        first = false;
                    }
                }
            }
        }
    }
    out << "],\n";

    // Scenarios: per root-to-leaf scenario, its full path probability,
    // its realized gamma vector (1 per job, in job-index order), and
    // every reassignment (job r moved from agent i to agent j at some
    // point along that path).
    const bool export_scenarios = instance.nR <= max_jobs_for_scenario_export;
    const std::size_t num_scenarios = export_scenarios ? result.scenarios.size() : 0;

    out << "  \"scenarios_exported\": " << (export_scenarios ? "true" : "false") << ",\n";
    out << "  \"scenarios\": [\n";
    for (std::size_t s = 0; s < result.scenarios.size(); ++s) {
        const ScenarioSolution& scen = result.scenarios[s];
        out << "    {\n"
            << "      \"probability\": " << num(scen.probability) << ",\n";

        // gamma: dense 0/1 vector, one entry per job r = 0..nR-1 -- 1 if
        // job r materialized along this scenario's path.
        out << "      \"gamma\": [";
        for (int r = 0; r < instance.nR; ++r) {
            out << (r < static_cast<int>(scen.gamma.size()) ? scen.gamma[r] : 0);
            if (r + 1 < instance.nR) out << ", ";
        }
        out << "],\n";

        out << "      \"reassignments\": [";
        bool first_r = true;
        for (int i = 0; i < instance.nN; ++i) {
            for (int j = 0; j < instance.nN; ++j) {
                for (int r = 0; r < instance.nR; ++r) {
                    if (scen.w[i][j][r] > 0.5) {
                        if (!first_r) out << ", ";
                        const char* kind = (instance.t[i] == instance.t[j]) ? "peer" : "forward";
                        out << "{\"job\": " << r << ", \"from\": " << i << ", \"to\": " << j
                            << ", \"type\": \"" << kind << "\"}";
                        first_r = false;
                    }
                }
            }
        }
        out << "]\n    }";
        if (s + 1 < result.scenarios.size()) out << ",";
        out << "\n";
    }
    out << "  ],\n";

    out << "  \"MRGAP assignment\": [";
    {
        bool first = true;
        for (int i = 0; i < instance.nN; ++i) {
            for (int r = 0; r < instance.nR; ++r) {
                if (i < static_cast<int>(result.mrgap_x.size()) &&
                    r < static_cast<int>(result.mrgap_x[i].size()) &&
                    result.mrgap_x[i][r] > 0.5) {
                    if (!first) out << ", ";
                    out << "{\"job\": " << r << ", \"agent\": " << i << "}";
                    first = false;
                }
            }
        }
    }
    out << "]\n";

    out << "}\n";
}

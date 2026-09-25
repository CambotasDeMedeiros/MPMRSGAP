// deterministic_equivalent_results_export.cpp
// -----------------------------------------------------------------------
// See deterministic_equivalent_results_export.h for the shape of the
// output and why it isn't a byte-for-byte clone of write_results_json.
// -----------------------------------------------------------------------
#include "../include/deterministic_equivalent_results_export.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <cmath>
#include <stdexcept>

namespace {

    // Duplicated from results_export.cpp / heuristic_results_export.cpp
    // rather than shared: each exporter keeps these as small, private
    // helpers local to its own anonymous namespace -- same convention
    // heuristic_results_export.cpp already established.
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

} // namespace

void write_deterministic_equivalent_results_json(const Instance& instance, const std::string& instance_name,
    const RunResult& result, const std::string& output_dir) {

    std::filesystem::create_directories(output_dir);
    const std::string path = output_dir + "/" + instance_name + "_deterministic_equivalent.json";

    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("write_deterministic_equivalent_results_json: could not open " + path + " for writing.");
    }

    out << "{\n";
    out << "  \"instance\": \"" << json_escape(instance_name) << "\",\n";
    out << "  \"agent_period\": [";
    for (int i = 0; i < instance.nN; ++i) {
        out << instance.t[i];
        if (i + 1 < instance.nN) out << ", ";
    }
    out << "],\n";

    // No "mrgap" block here -- the deterministic equivalent doesn't use
    // (or need) an MRGAP warm start; see the header comment.
    out << "  \"deterministic_equivalent\": {\n"
        << "    \"feasible\": " << (result.nlbbd_feasible ? "true" : "false") << ",\n"
        << "    \"optimal\": " << (result.proven_optimal ? "true" : "false") << ",\n"
        << "    \"time_limit_hit\": " << (result.time_limit_hit ? "true" : "false") << ",\n"
        << "    \"objective\": " << num_or_null(result.nlbbd_objective) << ",\n"
        << "    \"time_sec\": " << num(result.nlbbd_time_sec) << ",\n"
        << "    \"iterations\": " << result.iterations << ",\n"
        << "    \"lb\": " << num_or_null(result.lb) << ",\n"
        << "    \"ub\": " << num_or_null(result.ub) << ",\n"
        << "    \"gap\": " << num_or_null(result.gap) << "\n"
        << "  },\n";

    // Assignment (x): sparse list of {job, agent} for x_ir = 1.
    out << "  \"assignment\": [";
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

    // Scenarios: one entry per FULL enumerated scenario (see
    // DeterministicEquivalentSolution::scenarios) -- same shape as
    // write_results_json's own "scenarios" block (probability, dense
    // gamma, sparse reassignments), so the two can be diffed directly.
    out << "  \"scenarios\": [\n";
    for (std::size_t s = 0; s < result.scenarios.size(); ++s) {
        const ScenarioSolution& scen = result.scenarios[s];
        out << "    {\n"
            << "      \"probability\": " << num(scen.probability) << ",\n";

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
    out << "  ]\n";

    out << "}\n";
}

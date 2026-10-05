// saa_results_export.cpp
// -----------------------------------------------------------------------
// See saa_results_export.h to see why this exists.
// -----------------------------------------------------------------------
#include "../include/saa_results_export.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace {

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

//void write_saa_results_json(const Instance& instance, const std::string& instance_name, const SAAResults& info, const std::string& output_dir) {
//
//    std::filesystem::create_directories(output_dir);
//    const std::string path = output_dir + "/" + instance_name + "_saa.json";
//
//    std::ofstream out(path);
//    if (!out.is_open()) {
//        throw std::runtime_error("write_saa_results_json: could not open " + path + " for writing.");
//    }
//
//    out << "{\n";
//    out << "  \"instance\": \"" << json_escape(instance_name) << "\",\n";
//    out << "  \"agent_period\": [";
//    for (int i = 0; i < instance.nN; ++i) {
//        out << instance.t[i];
//        if (i + 1 < instance.nN) out << ", ";
//    }
//    out << "],\n";
//
//    out << "  \"saa\": {\n"
//        << "    \"feasible\": " << (info.nlbbd_feasible ? "true" : "false") << ",\n"
//        << "    \"objective_estimate\": " << (info.nlbbd_feasible ? num_or_null(info.nlbbd_objective) : std::string("null")) << ",\n"
//        << "    \"time_sec\": " << num(info.nlbbd_time_sec) << ",\n"
//        << "    \"time_limit_hit\": " << (info.time_limit_hit ? "true" : "false") << ",\n"
//        << "    \"iterations\": " << info.iterations << ",\n"
//        << "    \"lb\": " << num_or_null(info.lb) << ",\n"
//        << "    \"ub\": " << num_or_null(info.ub) << ",\n"
//        << "    \"gap\": " << num_or_null(info.gap) << ",\n"
//        << "    \"sample_size\": " << info.requested_scenarios << ",\n"
//        << "    \"distinct_scenarios\": " << info.distinct_scenarios << ",\n"
//        << "    \"seed\": " << info.seed << "\n"
//        << "  },\n";
//
//    out << "  \"mrgap\": {\n"
//        << "    \"feasible\": " << (info.mrgap_feasible ? "true" : "false") << ",\n"
//        << "    \"objective\": " << num(info.mrgap_objective) << ",\n"
//        << "    \"time_sec\": " << num(info.mrgap_time_sec) << "\n"
//        << "  },\n";
//
//    out << "  \"MPMRSGAP assignment\": ";
//    if (info.nlbbd_feasible) write_assignment(out, instance, info.mpmrsgap_x);
//    else out << "[]";
//    out << ",\n";
//
//    // Sampled scenarios only: probability = sample frequency.
//    out << "  \"scenarios\": [\n";
//    for (std::size_t s = 0; s < info.scenarios.size(); ++s) {
//        const ScenarioSolution& scen = info.scenarios[s];
//        out << "    {\n"
//            << "      \"probability\": " << num(scen.probability) << ",\n";
//
//        out << "      \"gamma\": [";
//        for (int r = 0; r < instance.nR; ++r) {
//            out << (r < static_cast<int>(scen.gamma.size()) ? scen.gamma[r] : 0);
//            if (r + 1 < instance.nR) out << ", ";
//        }
//        out << "],\n";
//
//        out << "      \"reassignments\": [";
//        bool first = true;
//        if (!scen.w.empty()) {
//            for (int i = 0; i < instance.nN; ++i)
//                for (int j = 0; j < instance.nN; ++j)
//                    for (int r = 0; r < instance.nR; ++r)
//                        if (scen.w[i][j][r] > 0.5) {
//                            if (!first) out << ", ";
//                            const char* kind = (instance.t[i] == instance.t[j]) ? "peer" : "forward";
//                            out << "{\"job\": " << r << ", \"from\": " << i << ", \"to\": " << j
//                                << ", \"type\": \"" << kind << "\"}";
//                            first = false;
//                        }
//        }
//        out << "]\n    }";
//        if (s + 1 < info.scenarios.size()) out << ",";
//        out << "\n";
//    }
//    out << "  ],\n";
//
//    out << "  \"MRGAP assignment\": ";
//    write_assignment(out, instance, info.mrgap_x);
//    out << "\n}\n";
//}
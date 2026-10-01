// decomposition_stats_export.h
// -----------------------------------------------------------------------
// Writes a DecompositionStats (decomposition_stats.h) to its OWN json file,
// separate from the solution file written by results_export.cpp /
// classic_lbbd_results_export.cpp:
//
//   output/<instance>_nlbbd_stats.json          (nested LBBD)
//   output/<instance>_classic_lbbd_stats.json   (classic LBBD)
//
// Both files share the same layout, so they can be compared directly. Header-only
// (inline) on purpose: nothing new has to be added to the build.
// -----------------------------------------------------------------------
#pragma once

#include "../include/constants.h"
#include "../include/decomposition_stats.h"
#include "../include/read_instance.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

namespace decomp_detail {
    inline std::string num(double v) {
        std::ostringstream oss;
        oss << std::setprecision(10) << v;
        return oss.str();
    }
    inline std::string esc(const std::string& s) {
        std::string out;
        for (char c : s) {
            if (c == '"' || c == '\\') out += '\\';
            out += c;
        }
        return out;
    }
}

//inline void write_decomposition_stats_json(const Instance& instance, const std::string& instance_name,
//    const std::string& short_name, double total_time_sec, const DecompositionStats& s,
//    const std::string& output_dir = "output") {
//    using decomp_detail::num;
//    using decomp_detail::esc;
//
//    std::filesystem::create_directories(output_dir);
//    const std::string path = output_dir + "/" + instance_name
//        + (s.is_classic ? "_classic_lbbd_stats.json" : "_nlbbd_stats.json");
//    std::ofstream out(path);
//    if (!out.is_open()) {
//        throw std::runtime_error("write_decomposition_stats_json: could not open " + path + " for writing.");
//    }
//
//    long long generated = 0, aggregated = 0, solves = 0;
//    for (const LevelStats& l : s.levels) {
//        generated += l.nodes_generated;
//        aggregated += l.nodes_aggregated;
//        solves += l.subproblem_solves;
//    }
//    // Every collapsed node stands for one scenario; every non-collapsed last-level node is one.
//    const long long scenarios = aggregated + (s.levels.empty() ? 0 : s.levels.back().nodes_generated);
//
//    const double accounted = s.master.wall_sec + s.pruning.wall_sec + s.tree_wall_sec;
//
//    out << "{\n"
//        << "  \"instance\": \"" << esc(instance_name) << "\",\n"
//        << "  \"algorithm\": \"" << esc(short_name) << "\",\n"
//        << "  \"periods\": " << instance.nT << ",\n"
//        << "  \"configuration\": {\"worker_threads\": " << worker_threads
//        << ", \"master_cplex_threads\": " << master_threads
//        << ", \"subproblem_cplex_threads\": " << n_threads << "},\n"
//        << "  \"total_time_sec\": " << num(total_time_sec) << ",\n"
//        << "  \"accounted_wall_sec\": " << num(accounted) << ",\n"
//        << "  \"unaccounted_wall_sec\": " << num(total_time_sec - accounted) << ",\n";
//
//    out << "  \"master\": {\n"
//        << "    \"iterations\": " << s.master.solves << ",\n"
//        << "    \"feasibility_cuts\": " << s.master.feasibility_cuts << ",\n"
//        << "    \"optimality_cuts\": " << s.master.optimality_cuts << ",\n"
//        << "    \"wall_sec\": " << num(s.master.wall_sec) << ",\n"
//        << "    \"cpu_sec\": " << num(s.master.cpu_sec) << "\n"
//        << "  },\n";
//
//    out << "  \"pruning\": {\n"
//        << "    \"relaxed_solves\": " << s.pruning.relaxed_solves << ",\n"
//        << "    \"pruned_relaxed_infeasible\": " << s.pruning.pruned_relaxed_infeasible << ",\n"
//        << "    \"pruned_relaxed_dominated\": " << s.pruning.pruned_relaxed_dominated << ",\n"
//        << "    \"pruned_group_check\": " << s.pruning.pruned_group_check << ",\n"
//        << "    \"wall_sec\": " << num(s.pruning.wall_sec) << ",\n"
//        << "    \"cpu_sec\": " << num(s.pruning.cpu_sec) << "\n"
//        << "  },\n";
//
//    out << "  \"recourse_evaluation\": {\n"
//        << "    \"evaluations\": " << s.tree_evaluations << ",\n"
//        << "    \"pruned_early\": " << s.tree_pruned_early << ",\n"
//        << "    \"nodes_generated\": " << generated << ",\n"
//        << "    \"nodes_aggregated\": " << aggregated << ",\n"
//        << "    \"scenarios_enumerated\": " << scenarios << ",\n"
//        << "    \"subproblem_solves\": " << solves << ",\n"
//        << "    \"wall_sec\": " << num(s.tree_wall_sec) << "\n"
//        << "  },\n";
//
//    if (s.is_classic) {
//        out << "  \"classic_branches\": {\n"
//            << "    \"branch_subproblems\": " << s.classic.branch_subproblems << ",\n"
//            << "    \"mip_solves\": " << s.classic.mip_solves << ",\n"
//            << "    \"build_cpu_sec\": " << num(s.classic.build_cpu_sec) << ",\n"
//            << "    \"solve_cpu_sec\": " << num(s.classic.solve_cpu_sec) << "\n"
//            << "  },\n";
//    }
//
//    out << "  \"levels\": [\n";
//    for (std::size_t l = 0; l < s.levels.size(); ++l) {
//        const LevelStats& ls = s.levels[l];
//        out << "    {\"period\": " << (l + 1)
//            << ", \"nodes_generated\": " << ls.nodes_generated
//            << ", \"nodes_aggregated\": " << ls.nodes_aggregated;
//        if (!s.is_classic) {
//            out << ", \"subproblem_solves\": " << ls.subproblem_solves
//                << ", \"forward_solves\": " << ls.forward_solves
//                << ", \"backward_solves\": " << ls.backward_solves
//                << ", \"optimality_cuts\": " << ls.optimality_cuts
//                << ", \"feasibility_cuts\": " << ls.feasibility_cuts
//                << ", \"build_sec\": " << num(ls.build_sec)
//                << ", \"wall_sec\": " << num(ls.wall_sec)
//                << ", \"cpu_sec\": " << num(ls.cpu_sec);
//        }
//        out << "}" << (l + 1 < s.levels.size() ? "," : "") << "\n";
//    }
//    out << "  ]\n}\n";
//}
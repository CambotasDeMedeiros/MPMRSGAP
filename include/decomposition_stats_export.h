// decomposition_stats_export.h
// -----------------------------------------------------------------------
// Writes a DecompositionStats (decomposition_stats.h) to its OWN json file,
// separate from the solution files:
//
//   output/stats_<instance>_nlbbd_<config>.json    (nested LBBD)
//   output/stats_<instance>_lbbd_<config>.json     (classic LBBD)
//
// <config> is the pruning / warm-start tag in lowercase, e.g. "p-ws", so the eight
// configurations of phase 1 never overwrite each other. Both files share
// the same layout and can be compared directly. Header-only (inline) on
// purpose: nothing new has to be added to the build.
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

inline void write_decomposition_stats_json(const Instance& instance, const std::string& instance_name,
    const std::string& short_name, const std::string& config, double total_time_sec,
    const DecompositionStats& s, const std::string& output_dir = "output") {
    using decomp_detail::num;
    using decomp_detail::esc;

    std::filesystem::create_directories(output_dir);
    const std::string path = output_dir + "/stats_" + instance_name
        + (s.is_classic ? "_lbbd_" : "_nlbbd_") + config + ".json";
    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("write_decomposition_stats_json: could not open " + path + " for writing.");
    }

    long long generated = 0, aggregated = 0, solves = 0;
    for (const decomp::LevelStats& l : s.levels) {
        generated += l.nodes_generated.get();
        aggregated += l.nodes_aggregated.get();
        solves += l.subproblem_solves.get();
    }
    // Every collapsed node stands for one scenario; every non-collapsed last-level node is one.
    const long long scenarios = aggregated + (s.levels.empty() ? 0 : s.levels.back().nodes_generated.get() - s.levels.back().nodes_aggregated.get());

    const double accounted = s.master.wall_ns.seconds() + s.pruning.wall_ns.seconds() + s.tree_wall_ns.seconds();

    out << "{\n"
        << "  \"instance\": \"" << esc(instance_name) << "\",\n"
        << "  \"algorithm\": \"" << esc(short_name) << "\",\n"
        << "  \"periods\": " << instance.nT << ",\n"
        << "  \"configuration\": {\"worker_threads\": " << worker_threads
        << ", \"master_cplex_threads\": " << master_threads
        << ", \"subproblem_cplex_threads\": " << n_threads << "},\n"
        << "  \"total_time_sec\": " << num(total_time_sec) << ",\n"
        << "  \"accounted_wall_sec\": " << num(accounted) << ",\n"
        << "  \"unaccounted_wall_sec\": " << num(total_time_sec - accounted) << ",\n";

    out << "  \"master\": {\n"
        << "    \"iterations\": " << s.master.solves.get() << ",\n"
        << "    \"feasibility_cuts\": " << s.master.feasibility_cuts.get() << ",\n"
        << "    \"optimality_cuts\": " << s.master.optimality_cuts.get() << ",\n"
        << "    \"lagrangian_cuts\": " << s.master.lagrangian_cuts.get() << ",\n"
        << "    \"overassign_cuts\": " << s.master.overassign_cuts.get() << ",\n"
        << "    \"wall_sec\": " << num(s.master.wall_ns.seconds()) << ",\n"
        << "    \"cpu_sec\": " << num(s.master.cpu_ns.seconds()) << "\n"
        << "  },\n";

    out << "  \"pruning\": {\n"
        << "    \"relaxed_solves\": " << s.pruning.relaxed_solves.get() << ",\n"
        << "    \"pruned_relaxed_infeasible\": " << s.pruning.pruned_relaxed_infeasible.get() << ",\n"
        << "    \"pruned_relaxed_dominated\": " << s.pruning.pruned_relaxed_dominated.get() << ",\n"
        << "    \"pruned_group_check\": " << s.pruning.pruned_group_check.get() << ",\n"
        << "    \"wall_sec\": " << num(s.pruning.wall_ns.seconds()) << ",\n"
        << "    \"cpu_sec\": " << num(s.pruning.cpu_ns.seconds()) << "\n"
        << "  },\n";

    out << "  \"recourse_evaluation\": {\n"
        << "    \"evaluations\": " << s.tree_evaluations.get() << ",\n"
        << "    \"pruned_early\": " << s.tree_pruned_early.get() << ",\n"
        << "    \"nodes_generated\": " << generated << ",\n"
        << "    \"nodes_aggregated\": " << aggregated << ",\n"
        << "    \"scenarios_enumerated\": " << scenarios << ",\n"
        << "    \"subproblem_solves\": " << solves << ",\n"
        << "    \"wall_sec\": " << num(s.tree_wall_ns.seconds()) << "\n"
        << "  },\n";

    if (s.is_classic) {
        out << "  \"classic_branches\": {\n"
            << "    \"branch_subproblems\": " << s.classic.branch_subproblems.get() << ",\n"
            << "    \"mip_solves\": " << s.classic.mip_solves.get() << ",\n"
            << "    \"build_cpu_sec\": " << num(s.classic.build_ns.seconds()) << ",\n"
            << "    \"solve_cpu_sec\": " << num(s.classic.solve_ns.seconds()) << "\n"
            << "  },\n";
    }

    out << "  \"levels\": [\n";
    for (std::size_t l = 0; l < s.levels.size(); ++l) {
        const decomp::LevelStats& ls = s.levels[l];
        out << "    {\"period\": " << (l + 1)
            << ", \"nodes_generated\": " << ls.nodes_generated.get()
            << ", \"nodes_aggregated\": " << ls.nodes_aggregated.get();
        if (!s.is_classic) {
            out << ", \"subproblem_solves\": " << ls.subproblem_solves.get()
                << ", \"forward_solves\": " << ls.forward_solves.get()
                << ", \"backward_solves\": " << ls.backward_solves.get()
                << ", \"optimality_cuts\": " << ls.optimality_cuts.get()
                << ", \"feasibility_cuts\": " << ls.feasibility_cuts.get()
                << ", \"lagrangian_cuts\": " << ls.lagrangian_cuts.get()
                << ", \"overassign_cuts\": " << ls.overassign_cuts.get()
                << ", \"build_sec\": " << num(ls.build_ns.seconds())
                << ", \"wall_sec\": " << num(ls.wall_ns.seconds())
                << ", \"cpu_sec\": " << num(ls.cpu_ns.seconds());
        }
        out << "}" << (l + 1 < s.levels.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
}
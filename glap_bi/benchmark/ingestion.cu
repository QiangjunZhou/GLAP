#include "config.h"
#include "graph/parser.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace
{

    struct Options
    {
        std::string sf;
        BI::LoadMode mode = BI::LoadMode::WithRange;
        int trial = 0;
        int run_order = 0;
        std::string commit = "unknown";
        std::filesystem::path output;
        std::filesystem::path save_graph;
        BI::CsvHeaderMode csv_header_mode = BI::CsvHeaderMode::Auto;
    };

    const char *modeName(const BI::LoadMode mode)
    {
        return mode == BI::LoadMode::WithRange ? "with_range" : "without_range";
    }

    BI::LoadMode parseMode(const std::string &value)
    {
        if (value == "with_range")
        {
            return BI::LoadMode::WithRange;
        }
        if (value == "without_range")
        {
            return BI::LoadMode::WithoutRange;
        }
        throw std::invalid_argument("Invalid mode: " + value + " (expected with_range or without_range)");
    }

    BI::CsvHeaderMode parseCsvHeaderMode(const std::string &value)
    {
        if (value == "true")
        {
            return BI::CsvHeaderMode::SkipFirstLine;
        }
        if (value == "false")
        {
            return BI::CsvHeaderMode::KeepFirstLine;
        }
        if (value == "auto")
        {
            return BI::CsvHeaderMode::Auto;
        }
        throw std::invalid_argument("Invalid --skip-first-line value: " + value + " (expected true, false, or auto)");
    }

    void printUsage(const char *program)
    {
        std::cerr << "Usage: " << program
                  << " --sf <scale_factor> --mode <with_range|without_range>"
                  << " [--trial <n>] [--run-order <n>] [--commit <id>]"
                  << " [--skip-first-line <true|false|auto>]"
                  << " [--output <raw.csv>] [--save-graph <graph.bin>]\n";
    }

    Options parseOptions(const int argc, char **argv)
    {
        Options options;
        bool mode_set = false;

        for (int i = 1; i < argc; ++i)
        {
            const std::string arg = argv[i];
            auto nextValue = [&]() -> std::string
            {
                if (i + 1 >= argc)
                {
                    throw std::invalid_argument(arg + " requires a value");
                }
                return argv[++i];
            };

            if (arg == "--sf")
            {
                options.sf = nextValue();
            }
            else if (arg == "--mode")
            {
                options.mode = parseMode(nextValue());
                mode_set = true;
            }
            else if (arg == "--trial")
            {
                options.trial = std::stoi(nextValue());
            }
            else if (arg == "--run-order")
            {
                options.run_order = std::stoi(nextValue());
            }
            else if (arg == "--commit")
            {
                options.commit = nextValue();
            }
            else if (arg == "--skip-first-line")
            {
                options.csv_header_mode = parseCsvHeaderMode(nextValue());
            }
            else if (arg == "--output")
            {
                options.output = nextValue();
            }
            else if (arg == "--save-graph")
            {
                options.save_graph = nextValue();
            }
            else if (arg == "--help" || arg == "-h")
            {
                printUsage(argv[0]);
                std::exit(0);
            }
            else
            {
                throw std::invalid_argument("Unknown argument: " + arg);
            }
        }

        if (options.sf.empty())
        {
            throw std::invalid_argument("--sf is required");
        }
        if (!mode_set)
        {
            throw std::invalid_argument("--mode is required");
        }
        if (options.trial < 0 || options.run_order < 0)
        {
            throw std::invalid_argument("--trial and --run-order must be non-negative");
        }
        if (!options.save_graph.empty())
        {
            if (options.mode != BI::LoadMode::WithRange)
            {
                throw std::invalid_argument("--save-graph requires --mode with_range");
            }
            if (std::filesystem::symlink_status(options.save_graph).type() != std::filesystem::file_type::not_found)
            {
                throw std::invalid_argument("Graph cache already exists: " + options.save_graph.string());
            }
        }

        return options;
    }

    void saveGraph(const BI::Graph &graph, const std::filesystem::path &destination)
    {
        // Stage on the same filesystem; never expose an incomplete graph.bin.
        const auto parent = std::filesystem::absolute(destination).parent_path();
        std::filesystem::create_directories(parent / "tmp");
        std::string temporary = (parent / "tmp" / "graph.bin.partial-XXXXXX").string();
        const int fd = mkstemp(temporary.data());
        if (fd == -1)
        {
            throw std::runtime_error("Cannot create graph staging file in " + parent.string());
        }
        close(fd);
        std::cerr << "Graph save started: temporary=" << temporary << "\n";
        const auto start = std::chrono::steady_clock::now();
        try
        {
            graph.save(temporary);
            const auto bytes = std::filesystem::file_size(temporary);
            // Linking publishes the completed file without replacing an existing cache.
            std::filesystem::create_hard_link(temporary, destination);
            std::filesystem::remove(temporary);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            std::cerr << "Graph saved: save_s=" << std::fixed << std::setprecision(6) << seconds
                      << " bytes=" << bytes << " path=" << destination << "\n";
        }
        catch (...)
        {
            std::cerr << "Graph save failed; inspect partial file: " << temporary << "\n";
            throw;
        }
    }

    void appendMetrics(const Options &options,
                       const BI::GraphLoadMetrics &metrics,
                       const std::string &status)
    {
        if (options.output.empty())
        {
            return;
        }

        if (!options.output.parent_path().empty())
        {
            std::filesystem::create_directories(options.output.parent_path());
        }
        const bool needs_header = !std::filesystem::exists(options.output) || std::filesystem::file_size(options.output) == 0;
        std::ofstream out(options.output, std::ios::app);
        if (!out)
        {
            throw std::runtime_error("Failed to open raw result file: " + options.output.string());
        }

        if (needs_header)
        {
            out << "sf,trial,mode,run_order,csv_parse_s,range_build_s,other_ingestion_s,total_s,vertex_count,edge_count,status,commit\n";
        }

        out << BI::csvEscape(options.sf) << ","
            << options.trial << ","
            << modeName(options.mode) << ","
            << options.run_order << ","
            << std::fixed << std::setprecision(9)
            << metrics.csv_parse_s << ","
            << metrics.range_build_s << ","
            << metrics.other_ingestion_s << ","
            << metrics.total_s << ","
            << metrics.vertex_count << ","
            << metrics.edge_count << ","
            << BI::csvEscape(status) << ","
            << BI::csvEscape(options.commit) << "\n";
    }

} // namespace

int main(int argc, char **argv)
{
    Options options;
    try
    {
        options = parseOptions(argc, argv);
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << "\n";
        printUsage(argv[0]);
        return 2;
    }

    BI::Graph graph;
    BI::GraphLoadMetrics metrics;
    bool ok = false;
    bool metrics_written = false;
    std::string status = "failed";

    try
    {
        ok = BI::loadGraphFromCsv(options.sf, graph, options.mode, metrics, options.csv_header_mode);
        status = ok ? "success" : "failed";
        appendMetrics(options, metrics, status);
        metrics_written = true;

        std::cerr << "Ingestion " << status
                  << ": sf=" << options.sf
                  << " mode=" << modeName(options.mode)
                  << " total_s=" << std::fixed << std::setprecision(6) << metrics.total_s
                  << " csv_parse_s=" << metrics.csv_parse_s
                  << " range_build_s=" << metrics.range_build_s
                  << " other_ingestion_s=" << metrics.other_ingestion_s
                  << " vertices=" << metrics.vertex_count
                  << " edges=" << metrics.edge_count << "\n";

        if (ok && !options.save_graph.empty())
        {
            saveGraph(graph, options.save_graph);
        }

    }
    catch (const std::exception &error)
    {
        try
        {
            if (!metrics_written)
            {
                appendMetrics(options, metrics, status);
            }
        }
        catch (const std::exception &write_error)
        {
            std::cerr << write_error.what() << "\n";
        }
        std::cerr << "Ingestion runner failed: " << error.what() << "\n";
        return 1;
    }

    return ok ? 0 : 1;
}

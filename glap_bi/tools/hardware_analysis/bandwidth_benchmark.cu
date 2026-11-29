#include <cuda_runtime.h>
#include <omp.h>

// Measure sustained CPU, GPU, and host-device copy bandwidth.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

struct Options
{
    std::size_t bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    std::size_t transfer_bytes = 512ULL * 1024ULL * 1024ULL;
    int warmups = 5;
    int repetitions = 20;
    std::vector<int> cpu_threads{1, 16};
    std::string output = "bandwidth_raw.csv";
};

struct Sample
{
    std::string benchmark;
    std::string device;
    int threads;
    std::size_t bytes_per_array;
    std::size_t traffic_bytes;
    int sample;
    bool warmup;
    double elapsed_ms;
    double effective_gbps;
};

void checkCuda(cudaError_t status, const char *operation)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

std::size_t parseBytes(const std::string &text)
{
    std::size_t consumed = 0;
    const unsigned long long value = std::stoull(text, &consumed);
    if (consumed == text.size())
    {
        return static_cast<std::size_t>(value);
    }

    const std::string suffix = text.substr(consumed);
    std::size_t multiplier = 1;
    if (suffix == "K" || suffix == "KiB")
    {
        multiplier = 1024ULL;
    }
    else if (suffix == "M" || suffix == "MiB")
    {
        multiplier = 1024ULL * 1024ULL;
    }
    else if (suffix == "G" || suffix == "GiB")
    {
        multiplier = 1024ULL * 1024ULL * 1024ULL;
    }
    else
    {
        throw std::invalid_argument("Unsupported byte suffix: " + suffix);
    }
    return static_cast<std::size_t>(value) * multiplier;
}

std::vector<int> parseThreads(const std::string &text)
{
    std::vector<int> values;
    std::size_t begin = 0;
    while (begin < text.size())
    {
        const std::size_t end = text.find(',', begin);
        const std::string token = text.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
        const int value = std::stoi(token);
        if (value <= 0)
        {
            throw std::invalid_argument("CPU thread counts must be positive");
        }
        values.push_back(value);
        if (end == std::string::npos)
        {
            break;
        }
        begin = end + 1;
    }
    if (values.empty())
    {
        throw std::invalid_argument("At least one CPU thread count is required");
    }
    return values;
}

Options parseOptions(int argc, char **argv)
{
    Options options;
    for (int index = 1; index < argc; ++index)
    {
        const std::string arg = argv[index];
        auto requireValue = [&]() -> std::string
        {
            if (++index >= argc)
            {
                throw std::invalid_argument(arg + " requires a value");
            }
            return argv[index];
        };

        if (arg == "--bytes")
        {
            options.bytes = parseBytes(requireValue());
        }
        else if (arg == "--transfer-bytes")
        {
            options.transfer_bytes = parseBytes(requireValue());
        }
        else if (arg == "--warmups")
        {
            options.warmups = std::stoi(requireValue());
        }
        else if (arg == "--repetitions")
        {
            options.repetitions = std::stoi(requireValue());
        }
        else if (arg == "--cpu-threads")
        {
            options.cpu_threads = parseThreads(requireValue());
        }
        else if (arg == "--output")
        {
            options.output = requireValue();
        }
        else if (arg == "--help")
        {
            std::cout << "Usage: bandwidth_benchmark [--bytes 2GiB] [--transfer-bytes 512MiB] "
                         "[--warmups 5] [--repetitions 20] [--cpu-threads 1,16] [--output FILE]\n";
            std::exit(0);
        }
        else
        {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }

    if (options.bytes == 0 || options.transfer_bytes == 0 || options.warmups < 0 || options.repetitions <= 0)
    {
        throw std::invalid_argument("Buffer sizes and repetition counts must be positive");
    }
    if (options.bytes % sizeof(std::uint64_t) != 0 || options.transfer_bytes % sizeof(std::uint64_t) != 0)
    {
        throw std::invalid_argument("Buffer sizes must be divisible by eight bytes");
    }
    return options;
}

std::uint64_t *allocateAligned(std::size_t bytes)
{
    void *pointer = nullptr;
    const int status = posix_memalign(&pointer, 4096, bytes);
    if (status != 0 || pointer == nullptr)
    {
        throw std::runtime_error("Failed to allocate aligned host memory");
    }
    return static_cast<std::uint64_t *>(pointer);
}

void initialize(std::uint64_t *data, std::size_t count)
{
#pragma omp parallel for schedule(static)
    for (std::size_t index = 0; index < count; ++index)
    {
        data[index] = static_cast<std::uint64_t>(index * 11400714819323198485ULL + 0x9e3779b97f4a7c15ULL);
    }
}

std::uint64_t sampledChecksum(const std::uint64_t *data, std::size_t count)
{
    constexpr std::size_t sample_count = 4096;
    const std::size_t stride = std::max<std::size_t>(1, count / sample_count);
    std::uint64_t checksum = 0;
    for (std::size_t index = 0; index < count; index += stride)
    {
        checksum ^= data[index] + 0x9e3779b97f4a7c15ULL + (checksum << 6U) + (checksum >> 2U);
    }
    return checksum;
}

double gbps(std::size_t traffic_bytes, double elapsed_ms)
{
    return static_cast<double>(traffic_bytes) / (elapsed_ms * 1.0e6);
}

__global__ void streamingCopyKernel(const std::uint64_t *__restrict__ source,
                                    std::uint64_t *__restrict__ destination,
                                    std::size_t count)
{
    const std::size_t first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = first; index < count; index += stride)
    {
        destination[index] = source[index];
    }
}

void appendCpuSamples(const Options &options,
                      const std::uint64_t *source,
                      std::uint64_t *destination,
                      std::vector<Sample> &samples)
{
    const std::size_t count = options.bytes / sizeof(std::uint64_t);
    const std::size_t traffic_bytes = options.bytes * 2ULL;
    for (const int threads : options.cpu_threads)
    {
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
        const int total = options.warmups + options.repetitions;
        for (int iteration = 0; iteration < total; ++iteration)
        {
            const auto start = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(static)
            for (std::size_t index = 0; index < count; ++index)
            {
                destination[index] = source[index];
            }
            const auto stop = std::chrono::steady_clock::now();
            const double elapsed_ms = std::chrono::duration<double, std::milli>(stop - start).count();
            const bool warmup = iteration < options.warmups;
            samples.push_back({"streaming_copy", "cpu", threads, options.bytes, traffic_bytes,
                               warmup ? iteration : iteration - options.warmups, warmup,
                               elapsed_ms, gbps(traffic_bytes, elapsed_ms)});
        }
    }
}

void appendGpuSamples(const Options &options,
                      const std::uint64_t *device_source,
                      std::uint64_t *device_destination,
                      cudaStream_t stream,
                      std::vector<Sample> &samples)
{
    cudaDeviceProp properties{};
    checkCuda(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
    const std::size_t count = options.bytes / sizeof(std::uint64_t);
    const int block_size = 256;
    const int blocks_needed = static_cast<int>((count + block_size - 1) / block_size);
    const int grid_size = std::min(blocks_needed, properties.multiProcessorCount * 32);
    const std::size_t traffic_bytes = options.bytes * 2ULL;

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    checkCuda(cudaEventCreate(&start), "cudaEventCreate(start)");
    checkCuda(cudaEventCreate(&stop), "cudaEventCreate(stop)");
    const int total = options.warmups + options.repetitions;
    for (int iteration = 0; iteration < total; ++iteration)
    {
        checkCuda(cudaEventRecord(start, stream), "cudaEventRecord(start)");
        streamingCopyKernel<<<grid_size, block_size, 0, stream>>>(device_source, device_destination, count);
        checkCuda(cudaGetLastError(), "streamingCopyKernel");
        checkCuda(cudaEventRecord(stop, stream), "cudaEventRecord(stop)");
        checkCuda(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");
        float elapsed_ms = 0.0F;
        checkCuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "cudaEventElapsedTime");
        const bool warmup = iteration < options.warmups;
        samples.push_back({"streaming_copy", "gpu", 0, options.bytes, traffic_bytes,
                           warmup ? iteration : iteration - options.warmups, warmup,
                           elapsed_ms, gbps(traffic_bytes, elapsed_ms)});
    }
    checkCuda(cudaEventDestroy(start), "cudaEventDestroy(start)");
    checkCuda(cudaEventDestroy(stop), "cudaEventDestroy(stop)");
}

void appendTransferSamples(const Options &options,
                           const std::uint64_t *host_source,
                           std::uint64_t *host_destination,
                           std::uint64_t *device_buffer,
                           cudaStream_t stream,
                           std::vector<Sample> &samples)
{
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    checkCuda(cudaEventCreate(&start), "cudaEventCreate(transfer start)");
    checkCuda(cudaEventCreate(&stop), "cudaEventCreate(transfer stop)");

    auto measure = [&](const std::string &name, cudaMemcpyKind kind, const void *source, void *destination)
    {
        const int total = options.warmups + options.repetitions;
        for (int iteration = 0; iteration < total; ++iteration)
        {
            checkCuda(cudaEventRecord(start, stream), "cudaEventRecord(transfer start)");
            checkCuda(cudaMemcpyAsync(destination, source, options.transfer_bytes, kind, stream), "cudaMemcpyAsync");
            checkCuda(cudaEventRecord(stop, stream), "cudaEventRecord(transfer stop)");
            checkCuda(cudaEventSynchronize(stop), "cudaEventSynchronize(transfer stop)");
            float elapsed_ms = 0.0F;
            checkCuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "cudaEventElapsedTime(transfer)");
            const bool warmup = iteration < options.warmups;
            samples.push_back({name, "pcie", 0, options.transfer_bytes, options.transfer_bytes,
                               warmup ? iteration : iteration - options.warmups, warmup,
                               elapsed_ms, gbps(options.transfer_bytes, elapsed_ms)});
        }
    };

    measure("h2d", cudaMemcpyHostToDevice, host_source, device_buffer);
    measure("d2h", cudaMemcpyDeviceToHost, device_buffer, host_destination);
    checkCuda(cudaEventDestroy(start), "cudaEventDestroy(transfer start)");
    checkCuda(cudaEventDestroy(stop), "cudaEventDestroy(transfer stop)");
}

void writeSamples(const Options &options,
                  const std::vector<Sample> &samples,
                  std::uint64_t expected_checksum,
                  std::uint64_t cpu_checksum,
                  std::uint64_t gpu_checksum)
{
    const std::filesystem::path output_path(options.output);
    if (!output_path.parent_path().empty())
    {
        std::filesystem::create_directories(output_path.parent_path());
    }
    std::ofstream output(output_path, std::ios::trunc);
    if (!output.is_open())
    {
        throw std::runtime_error("Failed to open output file: " + options.output);
    }
    output << "benchmark,device,threads,bytes_per_array,traffic_bytes,sample,is_warmup,elapsed_ms,effective_gbps,expected_checksum,cpu_checksum,gpu_checksum\n";
    output << std::fixed << std::setprecision(9);
    for (const auto &sample : samples)
    {
        output << sample.benchmark << ',' << sample.device << ',' << sample.threads << ','
               << sample.bytes_per_array << ',' << sample.traffic_bytes << ',' << sample.sample << ','
               << (sample.warmup ? "true" : "false") << ',' << sample.elapsed_ms << ','
               << sample.effective_gbps << ',' << expected_checksum << ',' << cpu_checksum << ','
               << gpu_checksum << '\n';
    }
}

} // namespace

int main(int argc, char **argv)
{
    try
    {
        const Options options = parseOptions(argc, argv);
        const std::size_t count = options.bytes / sizeof(std::uint64_t);
        const std::size_t transfer_count = options.transfer_bytes / sizeof(std::uint64_t);

        std::uint64_t *cpu_source = allocateAligned(options.bytes);
        std::uint64_t *cpu_destination = allocateAligned(options.bytes);
        initialize(cpu_source, count);
        std::fill_n(cpu_destination, count, 0ULL);
        const std::uint64_t expected_checksum = sampledChecksum(cpu_source, count);

        std::vector<Sample> samples;
        samples.reserve(static_cast<std::size_t>(options.warmups + options.repetitions) *
                        (options.cpu_threads.size() + 3ULL));
        appendCpuSamples(options, cpu_source, cpu_destination, samples);
        const std::uint64_t cpu_checksum = sampledChecksum(cpu_destination, count);

        std::uint64_t *device_source = nullptr;
        std::uint64_t *device_destination = nullptr;
        checkCuda(cudaMalloc(&device_source, options.bytes), "cudaMalloc(device source)");
        checkCuda(cudaMalloc(&device_destination, options.bytes), "cudaMalloc(device destination)");
        checkCuda(cudaMemcpy(device_source, cpu_source, options.bytes, cudaMemcpyHostToDevice), "cudaMemcpy(initial H2D)");

        cudaStream_t stream = nullptr;
        checkCuda(cudaStreamCreate(&stream), "cudaStreamCreate");
        appendGpuSamples(options, device_source, device_destination, stream, samples);

        std::uint64_t *gpu_validation = allocateAligned(options.bytes);
        checkCuda(cudaMemcpy(gpu_validation, device_destination, options.bytes, cudaMemcpyDeviceToHost),
                  "cudaMemcpy(validation D2H)");
        const std::uint64_t gpu_checksum = sampledChecksum(gpu_validation, count);

        std::uint64_t *pinned_source = nullptr;
        std::uint64_t *pinned_destination = nullptr;
        std::uint64_t *transfer_device = nullptr;
        checkCuda(cudaMallocHost(&pinned_source, options.transfer_bytes), "cudaMallocHost(source)");
        checkCuda(cudaMallocHost(&pinned_destination, options.transfer_bytes), "cudaMallocHost(destination)");
        checkCuda(cudaMalloc(&transfer_device, options.transfer_bytes), "cudaMalloc(transfer device)");
        initialize(pinned_source, transfer_count);
        appendTransferSamples(options, pinned_source, pinned_destination, transfer_device, stream, samples);

        if (expected_checksum != cpu_checksum || expected_checksum != gpu_checksum)
        {
            throw std::runtime_error("CPU/GPU streaming-copy checksum mismatch");
        }

        writeSamples(options, samples, expected_checksum, cpu_checksum, gpu_checksum);
        std::cout << "Wrote " << samples.size() << " samples to " << options.output
                  << "; checksum=" << expected_checksum << '\n';

        checkCuda(cudaFree(transfer_device), "cudaFree(transfer device)");
        checkCuda(cudaFreeHost(pinned_destination), "cudaFreeHost(destination)");
        checkCuda(cudaFreeHost(pinned_source), "cudaFreeHost(source)");
        checkCuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
        checkCuda(cudaFree(device_destination), "cudaFree(device destination)");
        checkCuda(cudaFree(device_source), "cudaFree(device source)");
        std::free(gpu_validation);
        std::free(cpu_destination);
        std::free(cpu_source);
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "bandwidth_benchmark: " << error.what() << '\n';
        return 1;
    }
}

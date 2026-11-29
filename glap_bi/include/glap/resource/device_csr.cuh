#pragma once

#include "device_buffer.cuh"

namespace GLAP
{
    namespace GPU
    {
        // DeviceEdge: Universal CSR edge storage for device (GPU) graph processing
        // CSR format:
        //   offsets: size = num_vertices + 1, row i's neighbors are value[offsets[i] ... offsets[i+1]-1]
        //   dst: size = num_edges, stores neighbor vertex id
        // This struct only stores topology (no edge data/weights).
        template <typename VertexIdType>
        struct DeviceEdgeCSR
        {

            DeviceVector<uint32_t> offsets; // size = num_vertices + 1, host-managed
            DeviceVector<VertexIdType> dst; // size = num_edges, host-managed

            DeviceEdgeCSR() {}

            // Construct from host-side CSR arrays
            DeviceEdgeCSR(const std::vector<uint32_t> &host_offsets,
                          const std::vector<VertexIdType> &host_dst,
                          cudaStream_t stream = 0)
            {
                offsets.copyFromHost(host_offsets, stream);
                dst.copyFromHost(host_dst, stream);
            }

            void allocate(uint32_t num_vertices, uint32_t num_edges, cudaStream_t stream = 0)
            {
                // Allocate device memory for offsets and dst
                offsets.allocate(num_vertices + 1, stream);
                dst.allocate(num_edges, stream);
                // Initialize first offset to 0 (leading 0)
                cudaMemsetAsync(offsets.data, 0, sizeof(uint32_t), stream);
            }

            void allocate(const uint32_t *host_offsets, uint32_t num_vertices, uint32_t num_edges, cudaStream_t stream = 0)
            {
                // Allocate device memory for offsets and dst
                offsets.allocate(num_vertices + 1, stream);
                dst.allocate(num_edges, stream);
                // Initialize offsets from host
                cudaMemcpyAsync(offsets.data, host_offsets, sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
            }

            void free(cudaStream_t stream = 0)
            {
                offsets.free(stream);
                dst.free(stream);
            }

            // Get number of vertices
            uint32_t numVertices() const { return offsets.size() - 1; }

            // Get number of edges
            uint32_t numEdges() const { return dst.size(); }

            // Simple device accessor: get neighbor range for a given vertex
            // Usage (in kernel): for (uint32_t i = offsets[v]; i < offsets[v+1]; ++i) { VertexIdType nbr = dst[i]; ... }
            __device__ __host__ inline void getNeighbors(uint32_t v, uint32_t &start, uint32_t &end) const
            {
                start = offsets[v];
                end = offsets[v + 1];
            }

            // Copy data from host (offsets: [num_vertices+1], dst: [num_edges])
            void copyFromHost(const std::vector<uint32_t> &host_offsets,
                              const std::vector<VertexIdType> &host_dst,
                              cudaStream_t stream = 0)
            {
                offsets.copyFromHost(host_offsets, stream);
                dst.copyFromHost(host_dst, stream);
            }

            void copyFromHost(const uint32_t *host_offsets,
                              const VertexIdType *host_dst,
                              uint32_t n, uint32_t n_dst,
                              cudaStream_t stream = 0)
            {
                offsets.copyFromHost(host_offsets, n, stream);
                dst.copyFromHost(host_dst, n_dst, stream);
            }

            // Copy data to host (offsets: [num_vertices+1], dst: [num_edges])
            void copyToHost(std::vector<uint32_t> &host_offsets, std::vector<VertexIdType> &host_dst, cudaStream_t stream = 0) const
            {
                offsets.copyToHost(host_offsets, stream);
                dst.copyToHost(host_dst, stream);
            }
        };
    } // namespace GPU
} // namespace GLAP

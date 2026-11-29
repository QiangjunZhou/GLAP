#pragma once

#include "mem_pool.cuh"

namespace GLAP
{
    namespace GPU
    {
        // Low-level device memory wrapper, does NOT manage size
        template <typename T>
        struct DeviceArray
        {
            T *data;

            DeviceArray() : data(nullptr) {}

            DeviceArray(uint32_t n, cudaStream_t stream = 0) : data(nullptr)
            {
                allocate(n, stream);
            }

            // Allocate device memory for n elements
            void allocate(uint32_t n, cudaStream_t stream = 0)
            {
                if (data)
                    // cudaFreeAsync(data, stream);
                    AsyncMemPool::Instance().free(data, stream);
                // cudaMallocAsync((void **)&data, n * sizeof(T), stream);
                AsyncMemPool::Instance().malloc((void **)&data, n * sizeof(T), stream);
            }

            // Free device memory
            void free(cudaStream_t stream = 0)
            {
                if (data)
                    // cudaFreeAsync(data, stream);
                    AsyncMemPool::Instance().free(data, stream);
                data = nullptr;
            }

            // Copy host memory to device (allocate beforehand)
            void copyFromHost(const T *host_ptr, uint32_t n, cudaStream_t stream = 0)
            {
                allocate(n, stream);
                cudaMemcpyAsync(data, host_ptr, n * sizeof(T), cudaMemcpyHostToDevice, stream);
            }

            void copyFromHost(const std::vector<T> &host, cudaStream_t stream = 0)
            {
                uint32_t n = host.size();
                allocate(n, stream);
                cudaMemcpyAsync(data, host.data(), n * sizeof(T), cudaMemcpyHostToDevice, stream);
            }

            // Copy device memory to host (without allocating)
            void copyFromHost(const T *host_ptr, uint32_t n, uint32_t offset, cudaStream_t stream = 0)
            {
                cudaMemcpyAsync(data + offset, host_ptr, n * sizeof(T), cudaMemcpyHostToDevice, stream);
            }

            // Copy device memory to host vector
            void copyToHost(T *host_ptr, uint32_t n, cudaStream_t stream = 0) const
            {
                cudaMemcpyAsync(host_ptr, data, n * sizeof(T), cudaMemcpyDeviceToHost, stream);
            }

            void copyToHost(std::vector<T> &host, uint32_t n, cudaStream_t stream = 0) const
            {
                cudaMemcpyAsync(host.data(), data, n * sizeof(T), cudaMemcpyDeviceToHost, stream);
            }

            // Device-side element access

            // Add operator[] for accessing elements
            __device__ T &operator[](uint32_t index)
            {
                return data[index];
            }

            // Add const version of operator[]
            __device__ const T &operator[](uint32_t index) const
            {
                return data[index];
            }
        };

        // Device vector with managed size in pinned host memory
        template <typename T>
        struct DeviceVector : public DeviceArray<T>
        {
            uint32_t *m_size; // Size stored in pinned host memory

            DeviceVector() : DeviceArray<T>(), m_size(nullptr)
            {
                checkCudaError("DeviceVector: mallocHost m_size (start)");
                // cudaMallocHost(&m_size, sizeof(uint32_t));
                HostMemPool::Instance().malloc((void **)&m_size, sizeof(uint32_t));
                checkCudaError("DeviceVector: mallocHost m_size");
                *m_size = 0;
            }

            // Construct with specific size
            DeviceVector(uint32_t n, cudaStream_t stream = 0) : DeviceArray<T>(n, stream), m_size(nullptr)
            {
                // cudaMallocHost(&m_size, sizeof(uint32_t));
                HostMemPool::Instance().malloc((void **)&m_size, sizeof(uint32_t));
                *m_size = n;
            }

            // Allocate device memory and set size
            void allocate(uint32_t n, cudaStream_t stream = 0)
            {
                *m_size = n;
                DeviceArray<T>::allocate(n, stream);
            }

            // Free device memory and host size
            void free(cudaStream_t stream = 0)
            {
                DeviceArray<T>::free(stream);
                if (m_size)
                    // cudaFreeHost(m_size);
                    HostMemPool::Instance().free(m_size, sizeof(uint32_t));
                m_size = nullptr;
            }

            // Resize device memory if needed(<n), update size
            void resize(uint32_t n, cudaStream_t stream = 0)
            {
                if (*m_size < n)
                {
                    DeviceArray<T>::allocate(n, stream);
                }
                *m_size = n;
            }

            // Set size from device pointer
            void setsize(const uint32_t *d_size, cudaStream_t stream = 0)
            {
                cudaMemcpyAsync(m_size, d_size, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
                if (this->data == nullptr)
                {
                    DeviceArray<T>::allocate(*m_size, stream);
                }
            }

            // Size getter
            uint32_t size() const { return *m_size; }

            // Copy content from host vector
            void copyFromHost(const std::vector<T> &host, cudaStream_t stream = 0)
            {
                *m_size = host.size();
                DeviceArray<T>::copyFromHost(host.data(), *m_size, stream);
            }

            void copyFromHost(const T *host_ptr, uint32_t n, cudaStream_t stream = 0)
            {
                // resize(n, stream);
                *m_size = n;
                DeviceArray<T>::copyFromHost(host_ptr, n, stream);
            }

            // Copy content from host with offset (without allocating)
            void copyFromHost(const T *host_ptr, uint32_t n, uint32_t offset, cudaStream_t stream = 0)
            {
                DeviceArray<T>::copyFromHost(host_ptr, n, offset, stream);
            }

            // Copy content to host vector
            void copyToHost(std::vector<T> &host, cudaStream_t stream = 0) const
            {
                host.resize(*m_size);
                DeviceArray<T>::copyToHost(host.data(), *m_size, stream);
                // buffer.copyToHost(host.data(), *m_size, stream);
            }

            void copyToHost(T *host_ptr, uint32_t n, cudaStream_t stream = 0) const
            {
                DeviceArray<T>::copyToHost(host_ptr, n, stream);
                // buffer.copyToHost(host_ptr, n, stream);
            }

            // void copyToHost(T *host_ptr, cudaStream_t stream = 0) const
            // {
            //     DeviceArray<T>::copyToHost(host_ptr, *m_size, stream);
            // }

            // Device-side access
            __device__ T &operator[](uint32_t idx) { return DeviceArray<T>::operator[](idx); }
            __device__ const T &operator[](uint32_t idx) const { return DeviceArray<T>::operator[](idx); }
        };

        // Pinned host buffer
        template <typename T>
        struct PinnedHostBuffer
        {
            T *data;
            size_t m_size;

            PinnedHostBuffer() : data(nullptr), m_size(0) {}
            PinnedHostBuffer(size_t n, T init = 0)
            {
                HostMemPool::Instance().malloc((void **)&data, n * sizeof(T));
                m_size = n;
                std::fill(data, data + n, init);
            }
            void allocate(size_t n)
            {
                if (data)
                    // cudaFreeHost(data);
                    HostMemPool::Instance().free(data, m_size * sizeof(T));
                // cudaMallocHost(&data, n * sizeof(T));
                HostMemPool::Instance().malloc((void **)&data, n * sizeof(T));
                m_size = n;
            }
            void free()
            {
                if (data)
                    // cudaFreeHost(data);
                    HostMemPool::Instance().free(data, m_size * sizeof(T));
                data = nullptr;
                m_size = 0;
            }
            // Support vector-like access
            size_t size() const { return m_size; }
            T *begin() { return data; }
            T *end() { return data + m_size; }
            const T *begin() const { return data; }
            const T *end() const { return data + m_size; }
            T &operator[](size_t i) { return data[i]; }
            const T &operator[](size_t i) const { return data[i]; }
        };
    } // namespace GPU
} // namespace GLAP

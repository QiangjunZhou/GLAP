#pragma once
#include "types.h"
#include "parser.h"
#include "../config.h"
#include "../glap/glap_core.cuh"

/* Graph */
namespace BI
{
    /* Vertex ID CUDA data pack: vid, size */
    typedef struct VIDCUDA
    {
        VID *vid;
        uint32_t size;

        // Default constructor
        VIDCUDA()
        {
            vid = nullptr;
            size = 0;
        }

        // Constructor with malloc and memset
        VIDCUDA(uint32_t size)
        {
            this->size = size;
            cudaMalloc((void **)&vid, size * sizeof(VID));
            cudaMemset(vid, 0, size * sizeof(VID));
        }

        // Resize the array
        void resize(uint32_t size)
        {
            if (vid != nullptr)
            {
                cudaFree(vid);
            }
            cudaMalloc((void **)&vid, size * sizeof(VID));
            cudaMemset(vid, 0, size * sizeof(VID));
            this->size = size;
        }

        // Reset the array
        void reset()
        {
            cudaMemset(vid, 0, size * sizeof(VID));
        }

        // Function to copy data from VIDVec
        void copyFromVec(const VIDVec &vec)
        {
            size = vec.size();
            cudaMalloc((void **)&vid, size * sizeof(VID));
            cudaMemcpy(vid, vec.data(), size * sizeof(VID), cudaMemcpyHostToDevice);
        }

        // Function to malloc and copy data from VIDVec (host)
        void copyFromHost(const VIDVec &vec)
        {
            copyFromVec(vec);
        }

        // Function to malloc and copy data from VIDVec (host) with record time for memcpy
        void copyFromHostWithTime(const VIDVec &vec, double &time)
        {
            size = vec.size();
            cudaMalloc((void **)&vid, size * sizeof(VID));

            double start = timestamp();
            cudaMemcpy(vid, vec.data(), size * sizeof(VID), cudaMemcpyHostToDevice);
            time += timestamp() - start;
        }

        // Function to copy data to VIDVec
        void copyToHost(VIDVec &vec)
        {
            vec.resize(size);
            cudaMemcpy(vec.data(), vid, size * sizeof(VID), cudaMemcpyDeviceToHost);
        }

        // Function to copy data from VIDVec without malloc
        void copyFromVecNoMalloc(const VIDVec &vec)
        {
            size = vec.size();
            cudaMemcpy(vid, vec.data(), size * sizeof(VID), cudaMemcpyHostToDevice);
        }

        // Function to copy data from VIDVec without malloc (host)
        void copyFromHostNoMalloc(const VIDVec &vec)
        {
            copyFromVecNoMalloc(vec);
        }

        // Function to malloc device memory
        void mallocDeviceMemory(uint32_t size)
        {
            cudaMalloc((void **)&vid, size * sizeof(VID));
            this->size = size;
        }

        // Function to free device memory (in case destructor is not called)
        void free()
        {
            if (vid)
                cudaFree(vid);
            vid = nullptr;
            size = 0;
        }
    } VIDCUDA;

    typedef struct IDCUDA
    {
        ID *id;
        uint32_t size;

        // Default constructor
        IDCUDA()
        {
            id = nullptr;
            size = 0;
        }

        // Constructor with malloc and memset
        IDCUDA(uint32_t size)
        {
            this->size = size;
            cudaMalloc((void **)&id, size * sizeof(ID));
            cudaMemset(id, 0, size * sizeof(ID));
        }

        // Resize the array
        void resize(uint32_t size)
        {
            if (id != nullptr)
            {
                cudaFree(id);
            }
            cudaMalloc((void **)&id, size * sizeof(ID));
            cudaMemset(id, 0, size * sizeof(ID));
            this->size = size;
        }

        // Reset the array
        void reset()
        {
            cudaMemset(id, 0, size * sizeof(ID));
        }

        // Function to copy data from IDVec
        void copyFromVec(const IDVec &vec)
        {
            size = vec.size();
            cudaMalloc((void **)&id, size * sizeof(ID));
            cudaMemcpy(id, vec.data(), size * sizeof(ID), cudaMemcpyHostToDevice);
        }

        // Function to malloc and copy data from IDVec (host)
        void copyFromHost(const IDVec &vec)
        {
            copyFromVec(vec);
        }

        // Function to copy data to IDVec
        void copyToHost(IDVec &vec)
        {
            vec.resize(size);
            cudaMemcpy(vec.data(), id, size * sizeof(ID), cudaMemcpyDeviceToHost);
        }

        // Function to copy data from IDVec without malloc
        void copyFromVecNoMalloc(const IDVec &vec)
        {
            size = vec.size();
            cudaMemcpy(id, vec.data(), size * sizeof(ID), cudaMemcpyHostToDevice);
        }

        // Function to copy data from IDVec without malloc (host)
        void copyFromHostNoMalloc(const IDVec &vec)
        {
            copyFromVecNoMalloc(vec);
        }

    } IDCUDA;

    /* Filter SoA data pack: value(uint8_t), size */
    typedef struct FilterSoA
    {
        uint8_t *value;
        uint32_t size;
        // Default constructor
        FilterSoA()
        {
            value = nullptr;
            size = 0;
        }

        // Constructor with malloc and memset
        FilterSoA(uint32_t size)
        {
            this->size = size;
            cudaMalloc((void **)&value, size * sizeof(uint8_t));
            cudaMemset(value, 0, size * sizeof(uint8_t));
        }

        // Resize the array
        void resize(uint32_t size)
        {
            if (value != nullptr)
            {
                cudaFree(value);
            }
            cudaMalloc((void **)&value, size * sizeof(uint8_t));
            cudaMemset(value, 0, size * sizeof(uint8_t));
            this->size = size;
        }

        // Reset the array
        void reset()
        {
            cudaMemset(value, 0, size * sizeof(uint8_t));
        }

        // Function to copy data from host(vector)
        void copyFromHost(const std::vector<uint8_t> &valueHost)
        {
            size = valueHost.size();
            cudaMalloc((void **)&value, size * sizeof(uint8_t));
            cudaMemcpy(value, valueHost.data(), size * sizeof(uint8_t), cudaMemcpyHostToDevice);
        }

        void copyToHost(std::vector<uint8_t> &valueHost)
        {
            valueHost.resize(size);
            cudaMemcpy(valueHost.data(), value, size * sizeof(uint8_t), cudaMemcpyDeviceToHost);
        }

    } FilterSoA;

    /* Array SoA data pack: value, size */
    typedef struct ArraySoA
    {
        uint32_t *value;
        uint32_t size;

        // Default constructor
        ArraySoA()
        {
            value = nullptr;
            size = 0;
        }

        // Constructor with malloc and memset
        ArraySoA(uint32_t size)
        {
            this->size = size;
            cudaMalloc((void **)&value, size * sizeof(uint32_t));
            cudaMemset(value, 0, size * sizeof(uint32_t));
        }

        // Resize the array
        void resize(uint32_t size)
        {
            if (value != nullptr)
            {
                cudaFree(value);
            }
            cudaMalloc((void **)&value, size * sizeof(uint32_t));
            cudaMemset(value, 0, size * sizeof(uint32_t));
            this->size = size;
        }

        // Reset the array
        void reset()
        {
            cudaMemset(value, 0, size * sizeof(uint32_t));
        }

        // Function to copy data from hashmap
        void copyFromHashMap(const std::unordered_map<VID, uint32_t> &hashMap, VID keyNum)
        {
            size = keyNum;
            uint32_t *valueHost = new uint32_t[size];
            for (auto i = 0; i < size; ++i)
            {
                valueHost[i] = hashMap.find(i) != hashMap.end() ? hashMap.at(i) : 0;
            }
            cudaMalloc((void **)&value, size * sizeof(uint32_t));
            cudaMemcpy(value, valueHost, size * sizeof(uint32_t), cudaMemcpyHostToDevice);
            delete[] valueHost;
        }

        // Function to copy data from vector
        void copyFromVec(const std::vector<uint32_t> &vec)
        {
            size = vec.size();
            cudaMalloc((void **)&value, size * sizeof(uint32_t));
            cudaMemcpy(value, vec.data(), size * sizeof(uint32_t), cudaMemcpyHostToDevice);
        }

        // Function to copy data from vector (host)
        void copyFromHost(const std::vector<uint32_t> &vec)
        {
            copyFromVec(vec);
        }

        // Funtion to copy to host(array)
        void copyToHost(uint32_t *valueHost)
        {
            cudaMemcpy(valueHost, value, size * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        }

        // Function to copy to host(vector)
        void copyToHost(std::vector<uint32_t> &valueHost)
        {
            valueHost.resize(size);
            cudaMemcpy(valueHost.data(), value, size * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        }

        // Function to copy to host(async): remeber to call cudaStreamSynchronize after this function
        void copyToHostAsync(std::vector<uint32_t> &valueHost, cudaStream_t stream)
        {
            valueHost.resize(size);
            cudaMemcpyAsync(valueHost.data(), value, size * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        }

        void free(cudaStream_t stream = 0)
        {
            if (value)
                cudaFreeAsync(value, stream);
            value = nullptr;
            size = 0;
        }

    } ArraySoA;

    /* DateTime SoA data pack: datetime, size */
    typedef struct DateTimeSoA
    {
        DateTime *datetime;
        uint32_t size;

        // Default constructor
        DateTimeSoA()
        {
            datetime = nullptr;
            size = 0;
        }

        // Constructor with malloc and memset
        DateTimeSoA(uint32_t size)
        {
            this->size = size;
            cudaMalloc((void **)&datetime, size * sizeof(DateTime));
            cudaMemset(datetime, 0, size * sizeof(DateTime));
        }

        // Resize the array
        void resize(uint32_t size)
        {
            if (datetime != nullptr)
            {
                cudaFree(datetime);
            }
            cudaMalloc((void **)&datetime, size * sizeof(DateTime));
            cudaMemset(datetime, 0, size * sizeof(DateTime));
            this->size = size;
        }

        // Reset the array
        void reset()
        {
            cudaMemset(datetime, 0, size * sizeof(DateTime));
        }

        // Function to copy from host(vector)
        void copyFromHost(const DateTimeVec &datetimeHost)
        {
            size = datetimeHost.size();
            cudaMalloc((void **)&datetime, size * sizeof(DateTime));
            cudaMemcpy(datetime, datetimeHost.data(), size * sizeof(DateTime), cudaMemcpyHostToDevice);
        }

        // Function to copy from host(vector) with record time for memcpy
        void copyFromHostWithTime(const DateTimeVec &datetimeHost, double &time)
        {
            size = datetimeHost.size();
            cudaMalloc((void **)&datetime, size * sizeof(DateTime));

            double start = timestamp();
            cudaMemcpy(datetime, datetimeHost.data(), size * sizeof(DateTime), cudaMemcpyHostToDevice);
            time += timestamp() - start;
        }

        // Function to copy to host(vector)
        void copyToHost(DateTimeVec &datetimeHost)
        {
            datetimeHost.resize(size);
            cudaMemcpy(datetimeHost.data(), datetime, size * sizeof(DateTime), cudaMemcpyDeviceToHost);
        }

    } DateTimeSoA;

    /* Edge data pack SoA
     * { offset: [off[idx], off[idx+1)),
     *   value: vid,
     *   offsetCount: number of offset entries,
     *   valueCount: number of value entries }
     * Usage: start = offset[vid], end = offset[vid+1], vid = value[start, end)
     * Note: the edge pack only can be used for
     * edge which is aligned with the vertex id.
     */
    typedef struct EdgePackSoA
    {
        uint32_t *offset;
        VID *value;
        uint32_t offsetCount; // number of offset entries
        uint32_t valueCount;  // number of value entries

        // Constructor
        EdgePackSoA() : offset(nullptr), value(nullptr), offsetCount(0), valueCount(0) {}

        // Function to copy data from EdgePack
        void copyFromEdgePack(const EdgePack &edgePack, cudaStream_t stream = 0)
        {
            offsetCount = edgePack.offset.size();
            valueCount = edgePack.value.size();
            cudaMallocAsync((void **)&offset, offsetCount * sizeof(uint32_t), stream);
            cudaMemcpyAsync(offset, edgePack.offset.data(), offsetCount * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
            cudaMallocAsync((void **)&value, valueCount * sizeof(VID), stream);
            cudaMemcpyAsync(value, edgePack.value.data(), valueCount * sizeof(VID), cudaMemcpyHostToDevice, stream);
        }

        void copyFromHost(const EdgePack &edgePack, cudaStream_t stream = 0)
        {
            copyFromEdgePack(edgePack, stream);
        }

        // Function to copy data from EdgePack with record time for memcpy
        void copyFromEdgePackWithTime(const EdgePack &edgePack, double &time)
        {
            offsetCount = edgePack.offset.size();
            valueCount = edgePack.value.size();
            cudaMalloc((void **)&offset, offsetCount * sizeof(uint32_t));
            cudaMalloc((void **)&value, valueCount * sizeof(VID));

            double start = timestamp();
            cudaMemcpy(offset, edgePack.offset.data(), offsetCount * sizeof(uint32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(value, edgePack.value.data(), valueCount * sizeof(VID), cudaMemcpyHostToDevice);
            time += timestamp() - start;
        }

        // Function to copy data from EdgePack and add leading 0 to offset
        // Just useful for EdgeMapCUDA
        void copyFromEdgePackWithLeadingZero(const EdgePack &edgePack)
        {
            uint32_t size = edgePack.offset.size();
            offsetCount = size + 1;
            valueCount = edgePack.value.size();
            cudaMalloc((void **)&offset, offsetCount * sizeof(uint32_t));
            cudaMemset(offset, 0, sizeof(uint32_t));
            cudaMemcpy(offset + 1, edgePack.offset.data(), size * sizeof(uint32_t), cudaMemcpyHostToDevice);

            cudaMalloc((void **)&value, valueCount * sizeof(VID));
            cudaMemcpy(value, edgePack.value.data(), valueCount * sizeof(VID), cudaMemcpyHostToDevice);
        }

        // Function to copy data from EdgePack and add leading 0 to offset with record time for memcpy
        void copyFromEdgePackWithLeadingZeroWithTime(const EdgePack &edgePack, double &time)
        {
            uint32_t size = edgePack.offset.size();
            offsetCount = size + 1;
            valueCount = edgePack.value.size();
            cudaMalloc((void **)&offset, offsetCount * sizeof(uint32_t));
            cudaMemset(offset, 0, sizeof(uint32_t));

            double start = timestamp();
            cudaMemcpy(offset + 1, edgePack.offset.data(), size * sizeof(uint32_t), cudaMemcpyHostToDevice);
            time += timestamp() - start;

            cudaMalloc((void **)&value, valueCount * sizeof(VID));

            start = timestamp();
            cudaMemcpy(value, edgePack.value.data(), valueCount * sizeof(VID), cudaMemcpyHostToDevice);
            time += timestamp() - start;
        }

        // Function to free device memory (in case destructor is not called)
        void free(cudaStream_t stream = 0)
        {
            if (offset)
                cudaFreeAsync(offset, stream);
            if (value)
                cudaFreeAsync(value, stream);
            offsetCount = 0;
            valueCount = 0;
            offset = nullptr;
            value = nullptr;
        }

    } EdgePackSoA;

    typedef struct EdgeDatePackSoA : public EdgePackSoA
    {
        DateTime *creationDate;

        // Function to copy data from EdgeDatePack
        inline void copyFromEdgeDatePack(const EdgeDatePack &edgeDatePack)
        {
            EdgePackSoA::copyFromEdgePack(edgeDatePack);
            cudaMalloc((void **)&creationDate, edgeDatePack.creationDate.size() * sizeof(DateTime));
            cudaMemcpy(creationDate, edgeDatePack.creationDate.data(), edgeDatePack.creationDate.size() * sizeof(DateTime), cudaMemcpyHostToDevice);
        }

        // Function to free device memory (in case destructor is not called)
        inline void free()
        {
            EdgePackSoA::free();
            if (creationDate)
                cudaFree(creationDate);
            creationDate = nullptr;
        }

        // Copy from host(EdgeDatePack)
        void copyFromHost(const EdgeDatePack &edgeDatePack)
        {
            copyFromEdgeDatePack(edgeDatePack);
        }

    } EdgeDatePackSoA;

    /* Edge map CUDA data pack
     * { idx_plus_one: vid -> idx of offset + 1,
     *   offset: [off[idx_plus_one], off[idx_plus_one+1]),
     *   value: vid }
     * Usage: idx = idx_plus_one[vid], start = offset[idx], end = offset[idx+1], vid = value[start, end)
     * Note: copyFromEdgeMapWithLeadingZero will add leading 0 to offset,
     *       which is useful for visiting in CUDA kernel.
     */
    typedef struct EdgeMapCUDA : public EdgePackSoA
    {
        // Note: idx_plus_one = true idx + 1
        VID *idx_plus_one;
        uint32_t size;

        // Function to copy data from EdgeMap with leading 0 to offset
        void copyFromEdgeMapWithLeadingZero(EdgeMap &edgeMap, uint32_t vidNum)
        {
            size = vidNum;
            // get idx (map[key] = idx of offset)
            VIDVec idx1Vec(vidNum, 0);
            for (auto kv : edgeMap.map)
            {
                idx1Vec[kv.first] = kv.second + 1;
            }
            // copyFromEdgePack(edgeMap);
            copyFromEdgePackWithLeadingZero(edgeMap);
            cudaMalloc((void **)&idx_plus_one, vidNum * sizeof(VID));
            cudaMemcpy(idx_plus_one, idx1Vec.data(), vidNum * sizeof(VID), cudaMemcpyHostToDevice);
        }

        // Function to copy data from EdgeMap with leading 0 to offset with record time for memcpy
        void copyFromEdgeMapWithLeadingZeroWithTime(EdgeMap &edgeMap, uint32_t vidNum, double &time)
        {
            size = vidNum;
            // get idx (map[key] = idx of offset)
            VIDVec idx1Vec(vidNum, 0);
            for (auto kv : edgeMap.map)
            {
                idx1Vec[kv.first] = kv.second + 1;
            }
            // copyFromEdgePack(edgeMap);
            copyFromEdgePackWithLeadingZeroWithTime(edgeMap, time);
            cudaMalloc((void **)&idx_plus_one, vidNum * sizeof(VID));

            double start = timestamp();
            cudaMemcpy(idx_plus_one, idx1Vec.data(), vidNum * sizeof(VID), cudaMemcpyHostToDevice);
            time += timestamp() - start;
        }

        void free(cudaStream_t stream = 0)
        {
            EdgePackSoA::free(stream);
            if (idx_plus_one)
                cudaFreeAsync(idx_plus_one, stream);
            idx_plus_one = nullptr;
            size = 0;
        }
    } EdgeMapCUDA;

    /* Range index CUDA data pack
     * { offset: [off[idx], off[idx+1]) }
     * Note: copyFromRangeIndexWith0 will add leading 0 to offset,
     *       which only used when exisiting idx_plus_one.
     */
    typedef struct RangeIndexSoA
    {
        VID *offset;
        uint32_t size;

        // Function to copy data from RangeIndex
        void copyFromRangeIndex(const RangeIndex &rangeIndex, cudaStream_t stream = 0)
        {
            size = rangeIndex.offset.size();
            GLAP::GPU::AsyncMemPool::Instance().malloc((void **)&offset, size * sizeof(VID), stream);
            cudaMemcpyAsync(offset, rangeIndex.offset.data(), size * sizeof(VID), cudaMemcpyHostToDevice, stream);
        }

        // Function to copy data from RangeIndex with leading 0 to offset
        void copyFromRangeIndexWith0(const RangeIndex &rangeIndex, cudaStream_t stream = 0)
        {
            size = rangeIndex.offset.size();
            GLAP::GPU::AsyncMemPool::Instance().malloc((void **)&offset, (size + 1) * sizeof(VID), stream);
            cudaMemsetAsync(offset, 0, sizeof(VID), stream);
            cudaMemcpyAsync(offset + 1, rangeIndex.offset.data(), size * sizeof(VID), cudaMemcpyHostToDevice, stream);
        }

        // Function to copy data from RangeIndex with leading 0 to offset with record time for memcpy
        void copyFromRangeIndexWith0WithTime(const RangeIndex &rangeIndex, double &time)
        {
            size = rangeIndex.offset.size();
            cudaMalloc((void **)&offset, (size + 1) * sizeof(VID));
            cudaMemset(offset, 0, sizeof(VID));

            double start = timestamp();
            cudaMemcpy(offset + 1, rangeIndex.offset.data(), size * sizeof(VID), cudaMemcpyHostToDevice);
            time += timestamp() - start;
        }

        // Function to free device memory (in case destructor is not called)
        void free(cudaStream_t stream = 0)
        {
            if (offset)
                cudaFreeAsync(offset, stream);
            offset = nullptr;
            size = 0;
        }
    } RangeIndexSoA;

    /* Range pair CUDA data pack
     * { start, end } -> [start, end)
     */
    typedef struct RangePairSoA
    {
        VID *start;
        VID *end;
        uint32_t size;

        // Default constructor
        RangePairSoA()
        {
            start = nullptr;
            end = nullptr;
            size = 0;
        }

        // Constructor with malloc and memset
        RangePairSoA(uint32_t size, cudaStream_t stream = 0)
        {
            this->size = size;
            cudaMallocAsync((void **)&start, size * sizeof(VID), stream);
            cudaMallocAsync((void **)&end, size * sizeof(VID), stream);
            cudaMemsetAsync(start, 0, size * sizeof(VID), stream);
            cudaMemsetAsync(end, 0, size * sizeof(VID), stream);
        }

        // Function to copy data from RangePairCol(start, end)
        void copyFromRangePairCol(const RangePairCol &rangePairCol, cudaStream_t stream = 0)
        {
            size = rangePairCol.start.size();
            auto sizeBytes = size * sizeof(VID);

            cudaMallocAsync((void **)&start, sizeBytes, stream);
            cudaMemcpyAsync(start, rangePairCol.start.data(), sizeBytes, cudaMemcpyHostToDevice, stream);

            cudaMallocAsync((void **)&end, sizeBytes, stream);
            cudaMemcpyAsync(end, rangePairCol.end.data(), sizeBytes, cudaMemcpyHostToDevice, stream);
        }

        // Function to copy data from RangePairVec
        void copyFromRangePairVec(const RangePairVec &rangePairVec, cudaStream_t stream = 0)
        {
            // change to RangePairCol
            RangePairCol rangePairCol;
            rangePairCol.start.resize(rangePairVec.size());
            rangePairCol.end.resize(rangePairVec.size());
            for (int i = 0; i < rangePairVec.size(); i++)
            {
                rangePairCol.start[i] = rangePairVec[i].start;
                rangePairCol.end[i] = rangePairVec[i].end;
            }
            copyFromRangePairCol(rangePairCol, stream);
        }

        void free(cudaStream_t stream)
        {
            if (start)
                cudaFreeAsync(start, stream);
            if (end)
                cudaFreeAsync(end, stream);
            start = nullptr;
            end = nullptr;
            size = 0;
        }

    } RangePairSoA;

    /* Range map CUDA data pack
     * { idx_plus_one: vid -> idx of offset + 1,
     *   offset: [off[idx_plus_one], off[idx_plus_one+1]) }
     * Usage: idx = idx_plus_one[vid], start = offset[idx], end = offset[idx+1]
     * Note: copyFromRangeMapWith0 will add leading 0 to offset,
     *       which is useful for visiting in CUDA kernel.
     */
    typedef struct RangeMapCUDA : public RangeIndexSoA
    {
        VID *idx_plus_one;
        uint32_t idx_size;
        GLAP::GPU::PinnedHostBuffer<uint32_t> *idx_host_buf = nullptr;

        // Function to copy data from RangeMap with leading 0 to offset
        void copyFromRangeMapWith0(const RangeMap &rangeMap, uint32_t keyNum, cudaStream_t stream = 0)
        {
            idx_size = keyNum;
            // get idx (map[key] = idx of offset)
            idx_host_buf = new GLAP::GPU::PinnedHostBuffer<uint32_t>(keyNum);
            for (auto kv : rangeMap.map)
            {
                idx_host_buf->data[kv.first] = kv.second + 1;
            }

            copyFromRangeIndexWith0(rangeMap, stream);
            GLAP::GPU::AsyncMemPool::Instance().malloc((void **)&idx_plus_one, keyNum * sizeof(VID), stream);
            cudaMemcpyAsync(idx_plus_one, idx_host_buf->data, keyNum * sizeof(VID), cudaMemcpyHostToDevice, stream);
        }

        // Function to copy data from RangeMap (host)
        void copyFromHost(const RangeMap &rangeMap, uint32_t keyNum, cudaStream_t stream = 0)
        {
            copyFromRangeMapWith0(rangeMap, keyNum, stream);
        }

        void free(cudaStream_t stream = 0)
        {
            RangeIndexSoA::free(stream);
            if (idx_plus_one)
                cudaFreeAsync(idx_plus_one, stream);
            idx_plus_one = nullptr;
            idx_size = 0;
            if (idx_host_buf)
            {
                idx_host_buf->free();
                delete idx_host_buf;
                idx_host_buf = nullptr;
            }
        }

    } RangeMapCUDA;

    /* Range num map CUDA data pack (for counting)
     * { idx_plus_one: vid -> idx of offset + 1,
     *   offset: [off[idx_plus_one], off[idx_plus_one]+num[idx_plus_one])),
     *    -> for postCmt: start is o[idx_plus_one]
     *    -> for cmtSubCmt: start is o[idx_plus_one + 1]
     *   num: num[idx_plus_one] -> count of values }
     * Usage: idx = idx_plus_one[vid], start = offset[idx+is_cmt], end = start + num[idx]
     * Note: copyFromRangeNumMapWith0 will add leading 0 to offset and num,
     *       which is useful for visiting in CUDA kernel.
     */
    typedef struct RangeNumMapCUDA : public RangeMapCUDA
    {
        VID *num;
        uint32_t num_size;

        // Function to copy data from RangeNumMap with leading 0 to offset
        void copyFromRangeNumMapWith0(const RangeNumMap &rangeNumMap, uint32_t keyNum, cudaStream_t stream = 0)
        {
            RangeMapCUDA::copyFromRangeMapWith0(rangeNumMap, keyNum, stream);
            num_size = rangeNumMap.num.size();
            cudaMallocAsync((void **)&num, (num_size + 1) * sizeof(VID), stream);
            cudaMemsetAsync(num, 0, sizeof(VID), stream);
            cudaMemcpyAsync(num + 1, rangeNumMap.num.data(), num_size * sizeof(VID), cudaMemcpyHostToDevice, stream);
        }

        // Function to copy data from RangeNumMap (host)
        void copyFromHost(const RangeNumMap &rangeNumMap, uint32_t keyNum, cudaStream_t stream = 0)
        {
            copyFromRangeNumMapWith0(rangeNumMap, keyNum, stream);
        }

        void free(cudaStream_t stream = 0)
        {
            RangeMapCUDA::free(stream);
            if (num)
                cudaFreeAsync(num, stream);
            num = nullptr;
            num_size = 0;
        }
    } RangeNumMapCUDA;

}

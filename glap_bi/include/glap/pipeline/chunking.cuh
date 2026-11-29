#pragma once

namespace GLAP
{
    namespace GPU
    {
        // Simple chunk descriptor for pipeline partition
        struct MsgChunkInfo
        {
            size_t chunkStart, chunkEnd;
            size_t postChunkStart, postChunkLen;
            size_t commentChunkStart, commentChunkLen;
        };

        // Helper struct for simple data partitioning
        struct ChunkInfo
        {
            size_t start;
            size_t end;
            size_t size() const { return end > start ? end - start : 0; }
        };
    } // namespace GPU
} // namespace GLAP

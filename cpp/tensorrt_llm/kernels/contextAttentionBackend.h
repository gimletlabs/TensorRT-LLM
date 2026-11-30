/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

// Versioned, namespace-independent boundary for a context-attention provider.
// All buffers are on the current device. Only single-sequence, unpadded, BF16
// Q/paged-KV/output with an ordinary bottom-right causal mask reaches this API.
// No sinks, ALiBi, softcap, sliding window, sparse mask or output statistics.
struct TllmContextAttentionConfigV1
{
    int32_t sm;
    int32_t numHeadsQ;
    int32_t numHeadsKv;
    int32_t headSize;
};

struct TllmContextAttentionParamsV1
{
    TllmContextAttentionConfigV1 config;
    int32_t numQueryTokens;
    int32_t numKvTokens;
    int32_t tokensPerPage;
    int32_t pageTableStride;
    void const* query;
    void const* kvPool;
    int32_t const* pageTable;    // [2, pageTableStride], independent K/V physical page indices.
    int32_t const* queryOffsets; // [0, numQueryTokens].
    int32_t const* kvOffsets;    // [0, numKvTokens].
    float softmaxScale;          // Already includes 1 / (sqrt(headSize) * qScaling).
    void* output;
    cudaStream_t stream;
};

struct TllmContextAttentionBackendV1
{
    // Upper bound for all supported sequence lengths of this fixed configuration.
    // Zero opts out. Must not access CUDA or allocate device memory.
    size_t (*workspaceSize)(TllmContextAttentionConfigV1 const&) noexcept;
    // Set handled=false only before submitting work or changing output. Once work
    // is submitted, failures must propagate; TRT must not silently retry a failed launch.
    cudaError_t (*run)(
        TllmContextAttentionParamsV1 const&, void* workspace, size_t workspaceBytes, bool* handled) noexcept;
};

// Register before constructing attention dispatchers/engines. The immutable
// provider must remain alive for the process lifetime. Replacing it is rejected.
extern "C" __attribute__((visibility("default"))) bool tllmRegisterContextAttentionBackendV1(
    TllmContextAttentionBackendV1 const* backend) noexcept;

TllmContextAttentionBackendV1 const* getContextAttentionBackendV1() noexcept;

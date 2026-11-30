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

#include "tensorrt_llm/kernels/contextAttentionBackend.h"
#include "tensorrt_llm/kernels/fmhaDispatcher.h"

#include <gtest/gtest.h>

namespace tk = tensorrt_llm::kernels;

namespace
{
TllmContextAttentionParamsV1 observed{};
void* observedWorkspace = nullptr;
size_t observedBytes = 0;

size_t workspaceSize(TllmContextAttentionConfigV1 const&) noexcept
{
    return 1024;
}

cudaError_t handle(TllmContextAttentionParamsV1 const& params, void* workspace, size_t bytes, bool* handled) noexcept
{
    observed = params;
    observedWorkspace = workspace;
    observedBytes = bytes;
    *handled = true;
    return cudaSuccess;
}
} // namespace

TEST(ContextAttentionBackendDispatchTest, PreservesParametersAndSnapshotsProvider)
{
    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    cudaDeviceProp properties{};
    ASSERT_EQ(cudaGetDeviceProperties(&properties, device), cudaSuccess);
    if (properties.major != 10)
    {
        GTEST_SKIP() << "Requires Blackwell";
    }
    tk::MHARunnerFixedParams fixed{};
    fixed.dataType = fixed.dataTypeKv = fixed.dataTypeOut = tk::DATA_TYPE_BF16;
    fixed.attentionInputLayout = tk::AttentionInputLayout::Q_PAGED_KV;
    fixed.attentionMaskType = tk::ContextAttentionMaskType::CAUSAL;
    fixed.numQHeads = 32;
    fixed.numKvHeads = 4;
    fixed.numTokensPerBlock = 32;
    fixed.headSize = fixed.headSizeV = 64;
    fixed.qScaling = 2;
    tk::FmhaDispatcher beforeRegistration(fixed);
    EXPECT_EQ(beforeRegistration.getContextBackendWorkspaceSize(), 0);
    static TllmContextAttentionBackendV1 const backend{workspaceSize, handle};
    ASSERT_TRUE(tllmRegisterContextAttentionBackendV1(&backend));
    EXPECT_EQ(beforeRegistration.getContextBackendWorkspaceSize(), 0);
    tk::FmhaDispatcher dispatcher(fixed);
    EXPECT_EQ(dispatcher.getContextBackendWorkspaceSize(), 1024);
    auto sliding = fixed;
    sliding.attentionMaskType = tk::ContextAttentionMaskType::SLIDING_OR_CHUNKED_CAUSAL;
    EXPECT_EQ(tk::FmhaDispatcher(sliding).getContextBackendWorkspaceSize(), 0);
    auto softcap = fixed;
    softcap.attnLogitSoftcappingScale = 30;
    EXPECT_EQ(tk::FmhaDispatcher(softcap).getContextBackendWorkspaceSize(), 0);

    // The provider handles this call without touching device memory. Distinct
    // pointers make accidental substitution of packed QKV or sequence arrays visible.
    int query, pool, output, pages[2], qo[2], kv[2], workspace;
    tk::MHARunnerParams params{};
    params.b = 1;
    params.qSeqLen = params.totalQSeqLen = 64;
    params.kvSeqLen = params.totalKvSeqLen = 128;
    params.slidingWindowSize = 128;
    params.qPtr = &query;
    params.outputPtr = &output;
    params.cuQSeqLenPtr = qo;
    params.cuKvSeqLenPtr = kv;
    params.pagedKvCache = tk::KVBlockArray(
        1, 4, 32, 4 * 64 * 2, 128, 128, 0, false, &pool, nullptr, reinterpret_cast<tk::KVBlockArray::DataType*>(pages));
    params.contextBackendWorkspace = &workspace;
    params.contextBackendWorkspaceBytes = 1024;
    dispatcher.run(params);
    EXPECT_EQ(observed.query, &query);
    EXPECT_EQ(observed.kvPool, &pool);
    EXPECT_EQ(observed.pageTable, pages);
    EXPECT_EQ(observed.queryOffsets, qo);
    EXPECT_EQ(observed.kvOffsets, kv);
    EXPECT_EQ(observed.output, &output);
    EXPECT_FLOAT_EQ(observed.softmaxScale, 0.0625f);
    EXPECT_EQ(observedWorkspace, &workspace);
    EXPECT_EQ(observedBytes, 1024);
}

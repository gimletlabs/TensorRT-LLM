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

#include <atomic>

namespace
{
std::atomic<TllmContextAttentionBackendV1 const*> backend{nullptr};
} // namespace

extern "C" bool tllmRegisterContextAttentionBackendV1(TllmContextAttentionBackendV1 const* value) noexcept
{
    if (value == nullptr || value->workspaceSize == nullptr || value->run == nullptr)
    {
        return false;
    }
    TllmContextAttentionBackendV1 const* expected = nullptr;
    return backend.compare_exchange_strong(expected, value) || expected == value;
}

TllmContextAttentionBackendV1 const* getContextAttentionBackendV1() noexcept
{
    return backend.load();
}

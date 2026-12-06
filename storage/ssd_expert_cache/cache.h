#pragma once

// Compatibility include; new code should use storage/moe_expert_cache/cache.h.
#include "storage/moe_expert_cache/cache.h"

using MoeSsdTensorSpec = MoeExpertTensorSpec;
using MoeSsdTensorSource = MoeExpertTensorSource;
#if defined(__APPLE__)
using MoeSsdBufferRegistration = MoeExpertBufferRegistration;
using MoeSsdRegisteredBuffer = MoeExpertRegisteredBuffer;
using MoeSsdRegisteredPair = MoeExpertRegisteredPair;
#endif

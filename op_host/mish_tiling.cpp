/*!
 * \file mish_tiling.cpp
 * \brief Mish 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/mish_tiling_data.h"
#include "../op_kernel/mish_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t UB_RESERVED_SIZE = 1024;
constexpr int64_t QUEUE_BUFFER_NUM = 2;
constexpr int64_t FLOAT_TEMP_BUFFER_NUM = 3;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus MishTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    const gert::Shape shape = EnsureNotScalar(inputShape->GetStorageShape());
    const int64_t totalNum = shape.GetShapeSize();
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "input element count must be positive"), return ge::GRAPH_FAILED);

    const ge::DataType dataType = inputDesc->GetDataType();
    uint64_t tilingKey;
    int64_t dtypeSize;
    if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(MISH_TPL_SCH_MODE_0);
        dtypeSize = 2;
    } else if (dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(MISH_TPL_SCH_MODE_2);
        dtypeSize = 2;
    } else if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(MISH_TPL_SCH_MODE_1);
        dtypeSize = 4;
    } else {
        OP_LOGE(context, "unsupported input dtype");
        return ge::GRAPH_FAILED;
    }

    const int64_t alignNum = static_cast<int64_t>(GetUbBlockSize(context)) / dtypeSize;
    const int64_t bytesPerElement =
        QUEUE_BUFFER_NUM * 2 * dtypeSize + FLOAT_TEMP_BUFFER_NUM * static_cast<int64_t>(sizeof(float));
    const int64_t availableUb = static_cast<int64_t>(ubSize) - UB_RESERVED_SIZE;
    int64_t ubFactor = availableUb / bytesPerElement;
    ubFactor = ubFactor / alignNum * alignNum;
    OP_CHECK_IF(ubFactor <= 0, OP_LOGE(context, "UB is too small for Mish"), return ge::GRAPH_FAILED);

    int64_t blockFactor;
    int64_t usedCoreNum;
    if (totalNum < MIN_SPLIT_THRESHOLD) {
        blockFactor = CeilAlign(totalNum, alignNum);
        usedCoreNum = 1;
    } else {
        blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), alignNum);
        usedCoreNum = CeilDiv(totalNum, blockFactor);
    }
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }

    MishTilingData* tiling = context->GetTilingData<MishTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMish([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct MishCompileInfo {};

IMPL_OP_OPTILING(Mish).Tiling(MishTilingFunc).TilingParse<MishCompileInfo>(TilingParseForMish);

} // namespace optiling

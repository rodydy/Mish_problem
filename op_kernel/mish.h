/*!
 * \file mish.h
 * \brief Mish 算子 kernel 类定义
 */

#ifndef MISH_H
#define MISH_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "mish_tiling_data.h"
#include "mish_tiling_key.h"

namespace NsMish {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Mish {
public:
    __aicore__ inline Mish(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const MishTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TBuf<QuePosition::VECCALC> calcBufX;
    TBuf<QuePosition::VECCALC> calcBufTmp;
    TBuf<QuePosition::VECCALC> calcBufMax;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Mish<T>::Init(GM_ADDR x, GM_ADDR y, const MishTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    inputGMX.SetGlobalBuffer((__gm__ T*)x);
    outputGMY.SetGlobalBuffer((__gm__ T*)y);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(calcBufX, ubLength_ * sizeof(float));
    pipe.InitBuffer(calcBufTmp, ubLength_ * sizeof(float));
    pipe.InitBuffer(calcBufMax, ubLength_ * sizeof(float));
}

template <typename T>
__aicore__ inline void Mish<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
    DataCopyPad(xLocal, inputGMX[progress], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Mish<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<float> xFloat = calcBufX.Get<float>();
    LocalTensor<float> tmp = calcBufTmp.Get<float>();
    LocalTensor<float> maxValue = calcBufMax.Get<float>();

    const uint32_t count = static_cast<uint32_t>((currentNum + 7) / 8 * 8);
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(xFloat, xLocal, 0.0f, count);
    } else {
        Cast(xFloat, xLocal, RoundMode::CAST_NONE, count);
    }

    Abs(tmp, xFloat, count);
    Muls(tmp, tmp, -1.0f, count);
    Exp(tmp, tmp, count);
    Adds(tmp, tmp, 1.0f, count);
    Ln(tmp, tmp, count);
    Maxs(maxValue, xFloat, 0.0f, count);
    Add(tmp, tmp, maxValue, count);

    Muls(maxValue, tmp, -2.0f, count);
    Exp(maxValue, maxValue, count);
    Muls(tmp, maxValue, -1.0f, count);
    Adds(tmp, tmp, 1.0f, count);
    Adds(maxValue, maxValue, 1.0f, count);
    Reciprocal(maxValue, maxValue, count);
    Mul(tmp, tmp, maxValue, count);
    Mul(xFloat, xFloat, tmp, count);

    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(yLocal, xFloat, 0.0f, count);
    } else {
        Cast(yLocal, xFloat, RoundMode::CAST_RINT, count);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Mish<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Mish<T>::Process()
{
    const int64_t coreId = static_cast<int64_t>(GetBlockIdx());
    const int64_t start = coreId * blockLength_;
    if (start >= totalNum_) {
        return;
    }

    const int64_t remaining = totalNum_ - start;
    const int64_t currentBlockLength = remaining < blockLength_ ? remaining : blockLength_;
    const int64_t loopCount = (currentBlockLength + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        const int64_t offset = start + i * ubLength_;
        const int64_t blockRemaining = start + currentBlockLength - offset;
        const int64_t currentNum = blockRemaining < ubLength_ ? blockRemaining : ubLength_;
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
    }
}

} // namespace NsMish
#endif // MISH_H

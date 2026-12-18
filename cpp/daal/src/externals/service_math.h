/* file: service_math.h */
/*******************************************************************************
* Copyright 2014 Intel Corporation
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
*******************************************************************************/

/*
//++
//  Template wrappers for math functions.
//--
*/

#ifndef __SERVICE_MATH_H__
#define __SERVICE_MATH_H__

#include "src/services/service_defines.h"

#include "src/externals/config.h"

namespace daal
{
namespace internal
{
/*
// Template functions definition
*/
template <typename fpType, CpuType cpu, template <typename, CpuType> class _impl>
struct Math
{
    typedef typename _impl<fpType, cpu>::SizeType SizeType;

    static fpType sFabs(fpType in) { return _impl<fpType, cpu>::sFabs(in); }

    static fpType sMin(fpType in1, fpType in2) { return _impl<fpType, cpu>::sMin(in1, in2); }

    static fpType sMax(fpType in1, fpType in2) { return _impl<fpType, cpu>::sMax(in1, in2); }

    static fpType sSqrt(fpType in) { return _impl<fpType, cpu>::sSqrt(in); }

    static fpType sCbrt(fpType in) { return _impl<fpType, cpu>::sCbrt(in); }

    static fpType sPowx(fpType in, fpType in1) { return _impl<fpType, cpu>::sPowx(in, in1); }

    static fpType sCeil(fpType in) { return _impl<fpType, cpu>::sCeil(in); }

    static fpType sErfInv(fpType in) { return _impl<fpType, cpu>::sErfInv(in); }

    static fpType sErf(fpType in) { return _impl<fpType, cpu>::sErf(in); }

    static fpType sLog(fpType in) { return _impl<fpType, cpu>::sLog(in); }

    static fpType sCdfNormInv(fpType in) { return _impl<fpType, cpu>::sCdfNormInv(in); }

    static void vAdd(SizeType n, const fpType * a, const fpType * b, fpType * y) { _impl<fpType, cpu>::vAdd(n, a, b, y); }

    static void vSub(SizeType n, const fpType * a, const fpType * b, fpType * y) { _impl<fpType, cpu>::vSub(n, a, b, y); }

    static void vPowx(SizeType n, const fpType * in, fpType in1, fpType * out) { _impl<fpType, cpu>::vPowx(n, in, in1, out); }

    static void vPowxAsLnExp(SizeType n, const fpType * in, fpType in1, fpType * out)
    {
        _impl<fpType, cpu>::vLog(n, in, out);
        for (size_t i = 0; i < n; i++)
        {
            out[i] *= in1;
        }
        _impl<fpType, cpu>::vExp(n, out, out);
    }

    static void vCeil(SizeType n, const fpType * in, fpType * out) { _impl<fpType, cpu>::vCeil(n, in, out); }

    static void vErfInv(SizeType n, const fpType * in, fpType * out) { _impl<fpType, cpu>::vErfInv(n, in, out); }

    static void vErf(SizeType n, const fpType * in, fpType * out) { _impl<fpType, cpu>::vErf(n, in, out); }

    static void vExp(SizeType n, const fpType * in, fpType * out) { _impl<fpType, cpu>::vExp(n, in, out); }

    static fpType vExpThreshold() { return _impl<fpType, cpu>::vExpThreshold(); }

    static void vTanh(SizeType n, const fpType * in, fpType * out) { _impl<fpType, cpu>::vTanh(n, in, out); }

    static void vSqrt(SizeType n, const fpType * in, fpType * out) { _impl<fpType, cpu>::vSqrt(n, in, out); }

    static void vCbrt(SizeType n, const fpType * in, fpType * out) { _impl<fpType, cpu>::vCbrt(n, in, out); }

    static void vInvSqrt(SizeType n, const fpType * a, fpType * b) { _impl<fpType, cpu>::vInvSqrt(n, a, b); }

    static void vInvSqrtI(SizeType n, const fpType * a, const SizeType inca, fpType * b, const SizeType incb)
    {
        _impl<fpType, cpu>::vInvSqrtI(n, a, inca, b, incb);
    }

    static void vLog(SizeType n, const fpType * in, fpType * out) { _impl<fpType, cpu>::vLog(n, in, out); }

    static void vLog1p(SizeType n, const fpType * in, fpType * out) { _impl<fpType, cpu>::vLog1p(n, in, out); }

    static void vCdfNormInv(SizeType n, const fpType * in, fpType * out) { _impl<fpType, cpu>::vCdfNormInv(n, in, out); }

    // With the sign bit cleared, IEEE 754 Inf equals the exponent mask, NaN is above it and finite values are below
    static bool sIsFinite(fpType in) { return absBits(in) < expMask(in); }

    static bool sIsInf(fpType in) { return absBits(in) == expMask(in); }

    static bool sIsNaN(fpType in) { return absBits(in) > expMask(in); }

private:
    static uint32_t toBits(float in)
    {
        union
        {
            float fp;
            uint32_t bits;
        } u;
        u.fp = in;
        return u.bits;
    }

    static uint64_t toBits(double in)
    {
        union
        {
            double fp;
            uint64_t bits;
        } u;
        u.fp = in;
        return u.bits;
    }

    // IEEE 754 exponent bits and all bits except the sign
    static constexpr uint32_t floatExpMask  = 0x7f800000u;
    static constexpr uint32_t floatAbsMask  = 0x7fffffffu;
    static constexpr uint64_t doubleExpMask = 0x7ff0000000000000ull;
    static constexpr uint64_t doubleAbsMask = 0x7fffffffffffffffull;

    static uint32_t absBits(float in) { return toBits(in) & floatAbsMask; }

    static uint64_t absBits(double in) { return toBits(in) & doubleAbsMask; }

    static uint32_t expMask(float) { return floatExpMask; }

    static uint64_t expMask(double) { return doubleExpMask; }
};

} // namespace internal
} // namespace daal

namespace daal
{
namespace internal
{
template <typename fpType, CpuType cpu>
using MathInst = Math<fpType, cpu, MathBackend>;
} // namespace internal
} // namespace daal

#endif

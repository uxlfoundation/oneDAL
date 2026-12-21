/* file: gbt_classification_predict_dense_default_batch_impl.i */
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
//  Common functions for gradient boosted trees classification predictions calculation
//--
*/

#ifndef __GBT_CLASSIFICATION_PREDICT_DENSE_DEFAULT_BATCH_IMPL_I__
#define __GBT_CLASSIFICATION_PREDICT_DENSE_DEFAULT_BATCH_IMPL_I__

#include "algorithms/algorithm.h"
#include "data_management/data/numeric_table.h"
#include "src/algorithms/dtrees/gbt/classification/gbt_classification_predict_kernel.h"
#include "src/threading/threading.h"
#include "services/daal_defines.h"
#include "src/algorithms/dtrees/gbt/classification/gbt_classification_model_impl.h"
#include "src/data_management/service_numeric_table.h"
#include "src/algorithms/service_error_handling.h"
#include "src/externals/service_memory.h"
#include "src/algorithms/dtrees/regression/dtrees_regression_predict_dense_default_impl.i"
#include "src/algorithms/dtrees/gbt/regression/gbt_regression_predict_dense_default_batch_impl.i"
#include "src/algorithms/dtrees/gbt/gbt_predict_dense_default_impl.i"
#include "src/algorithms/objective_function/cross_entropy_loss/cross_entropy_loss_dense_default_batch_kernel.h"
#include <cfloat>
#include <algorithm>

using namespace daal::internal;
using namespace daal::services::internal;

namespace daal
{
namespace algorithms
{
namespace gbt
{
namespace classification
{
namespace prediction
{
namespace internal
{

//////////////////////////////////////////////////////////////////////////////////////////
// PredictBinaryClassificationTask - declaration
//////////////////////////////////////////////////////////////////////////////////////////
template <typename algorithmFPType, CpuType cpu>
class PredictBinaryClassificationTask : public gbt::regression::prediction::internal::PredictRegressionTask<algorithmFPType, cpu>
{
public:
    typedef gbt::regression::prediction::internal::PredictRegressionTask<algorithmFPType, cpu> super;

public:
    /**
     * \brief Construct a new Predict Binary Classification Task object
     *
     * \param x NumericTable observation data
     * \param y NumericTable prediction data
     * \param prob NumericTable probability data
     */
    PredictBinaryClassificationTask(const NumericTable * x, NumericTable * y, NumericTable * prob) : super(x, y), _prob(prob) {}

    /**
     * \brief Run prediction for the given model
     *
     * \param m The model for which to run prediction
     * \param nIterations Number of iterations
     * \param predShapContributions Predict SHAP contributions
     * \param predShapInteractions Predict SHAP interactions
     * \return services::Status
     */
    services::Status run(const gbt::classification::internal::ModelImpl * m, size_t nIterations, bool predShapContributions,
                         bool predShapInteractions);

protected:
    /**
     * \brief Convert the model bias to a margin, considering the softmax activation
     *
     * \param bias Bias in class score units
     * \return algorithmFPType Bias in softmax offset units
     */
    algorithmFPType getMarginFromModelBias(algorithmFPType bias) const;

protected:
    NumericTable * _prob;
};

//////////////////////////////////////////////////////////////////////////////////////////
// PredictMulticlassTask - declaration
//////////////////////////////////////////////////////////////////////////////////////////
template <typename algorithmFPType, CpuType cpu>
class PredictMulticlassTask
{
public:
    typedef gbt::internal::GbtDecisionTree TreeType;
    typedef gbt::prediction::internal::TileDimensions<algorithmFPType> DimType;
    typedef daal::tls<algorithmFPType *> ClassesRawBoostedTlsBase;
    typedef daal::TlsMem<algorithmFPType, cpu> ClassesRawBoostedTls;

    /**
     * \brief Construct a new Predict Multiclass Task object
     *
     * \param x NumericTable observation data
     * \param y NumericTable prediction data
     * \param prob NumericTable probability data
     */
    PredictMulticlassTask(const NumericTable * x, NumericTable * y, NumericTable * prob) : _data(x), _res(y), _prob(prob) {}

    /**
     * \brief Run prediction for the given model
     *
     * \param m The model for which to run prediction
     * \param nClasses Number of data classes
     * \param nIterations Number of iterations
     * \param predShapContributions Predict SHAP contributions
     * \param predShapInteractions Predict SHAP interactions
     * \return services::Status
     */
    services::Status run(const gbt::classification::internal::ModelImpl * m, size_t nClasses, size_t nIterations, bool predShapContributions,
                         bool predShapInteractions);

protected:
    /** Dispatcher type for template dispatching */
    template <bool hasUnorderedFeatures, bool hasAnyMissing>
    using dispatcher_t = gbt::prediction::internal::PredictDispatcher<hasUnorderedFeatures, hasAnyMissing>;

    /**
     * \brief Helper boolean constant to populate template dispatcher
     *
     * \param val A boolean value, known at compile time
     */
    template <bool val>
    struct BooleanConstant
    {
        typedef BooleanConstant<val> type;
    };

    /**
     * \brief Run prediction for all trees
     *
     * \param nTreesTotal Total number of trees in model
     * \param nClasses Number of data classes
     * \param bias Global prediction bias (e.g. base_score in XGBoost)
     * \param dim DimType helper
     * \return services::Status
     */
    services::Status predictByAllTrees(const gbt::internal::ModelImpl & model, size_t nTreesTotal, size_t nClasses, double bias);

    /**
     * \brief Make prediction for a number of trees
     *
     * \param hasUnorderedFeatures Data has unordered features yes/no
     * \param hasAnyMissing Data has missing values yes/no
     * \param val Output prediction
     * \param iFirstTree Index of first ree
     * \param nTrees Number of trees included in prediction
     * \param nClasses Number of data classes
     * \param x Input observation data
     * \param dispatcher Template dispatcher helper
     */
    template <bool hasUnorderedFeatures, bool hasAnyMissing>
    void predictByTrees(algorithmFPType * val, size_t iFirstTree, size_t nTrees, size_t nClasses, const algorithmFPType * x,
                        const dispatcher_t<hasUnorderedFeatures, hasAnyMissing> & dispatcher);

    /**
     * \brief Make prediction for a number of trees leveraging vector instructions
     *
     * \param hasUnorderedFeatures Data has unordered features yes/no
     * \param hasAnyMissing Data has missing values yes/no
     * \param vectorBlockSize Vector instruction block size
     * \param val Output prediction
     * \param iFirstTree Index of first ree
     * \param nTrees Number of trees included in prediction
     * \param nClasses Number of data classes
     * \param x Input observation data
     * \param dispatcher Template dispatcher helper
     */
    template <bool hasUnorderedFeatures, bool hasAnyMissing, size_t vectorBlockSize>
    void predictByTreesVector(algorithmFPType * val, size_t iFirstTree, size_t nTrees, size_t nClasses, const algorithmFPType * x,
                              const dispatcher_t<hasUnorderedFeatures, hasAnyMissing> & dispatcher);

    /**
     * \brief Assign a class index to the result
     *
     * \param res Pointer to result array
     * \param val Value of current prediction
     * \param iRow
     * \param i
     * \param nClasses Number of data classes
     * \param dispatcher Template dispatcher helper
     */
    inline void updateResult(algorithmFPType * res, algorithmFPType * val, size_t iRow, size_t i, size_t nClasses, BooleanConstant<true> dispatcher);

    /**
     * \brief Empty function if results assigning is not required.
     *
     * \param res Pointer to result array
     * \param val Value of current prediction
     * \param iRow
     * \param i
     * \param nClasses Number of data classes
     * \param dispatcher Template dispatcher helper
     */
    inline void updateResult(algorithmFPType * res, algorithmFPType * val, size_t iRow, size_t i, size_t nClasses, BooleanConstant<false> dispatcher);

    /**
     * \brief Prepare buff pointer for the next using. All steps reuse the same memory.
     *
     * \param buff Pointer to a buffer
     * \param buf_shift
     * \param buf_size
     * \param dispatcher
     * \return algorithmFPType* Pointer to the input buffer
     */
    inline algorithmFPType * updateBuffer(algorithmFPType * buff, size_t buf_shift, size_t buf_size, BooleanConstant<true> dispatcher);

    /**
     * \brief Prepare buff pointer for the next using. Steps have own memory.
     *
     * \param buff
     * \param buf_shift
     * \param buf_size
     * \param dispatcher
     * \return algorithmFPType*
     */
    inline algorithmFPType * updateBuffer(algorithmFPType * buff, size_t buf_shift, size_t buf_size, BooleanConstant<false> dispatcher);

    /**
     * \brief Check for missing data
     *
     * \param x Input observation data
     * \param iFirstTree Index of the first contributing tree
     * \param nTrees Number of contributing trees
     * \param nRows Number of rows in input observation data to be considered
     * \param nColumns Number of columns in input observation data to be considered
     * \return true If runtime check for missing is required
     * \return false If runtime check for missing is not required
     */
    inline bool checkForMissing(const algorithmFPType * x, size_t iFirstTree, size_t nTrees, size_t nRows, size_t nColumns);

    /**
     * \brief Traverse a number of trees to get prediction results
     *
     * \param hasUnorderedFeatures Data has unordered features yes/no
     * \param hasAnyMissing Data has missing values yes/no
     * \param isResValidPtr Result pointer is valid yes/no (write result to the pointer if yes, skip if no)
     * \param reuseBuffer Re-use buffer yes/no (will fill buffer with zero if yes, shift buff pointer if no)
     * \param vectorBlockSize Vector instruction block size
     * \param iFirstTree Index of the first tree contributing to prediction
     * \param nTrees Number of trees contributing to prediction
     * \param nClasses Number of data classes
     * \param nRows Number of rows in observation data for which prediction is run
     * \param nColumns Number of columns in observation data
     * \param x Input observation data
     * \param buff A pre-allocated buffer for computations
     * \param[out] res Output prediction result
     */
    template <bool hasUnorderedFeatures, bool hasAnyMissing, bool isResValidPtr, bool reuseBuffer, size_t vectorBlockSize>
    inline void predict(size_t iFirstTree, size_t nTrees, size_t nClasses, size_t nRows, size_t nColumns, const algorithmFPType * x,
                        algorithmFPType * buff, algorithmFPType * res);

    /**
     * \brief Traverse a number of trees to get prediction results
     *
     * \param hasAnyMissing Data has missing values yes/no
     * \param isResValidPtr Result pointer is valid yes/no (write result to the pointer if yes, skip if no)
     * \param reuseBuffer Re-use buffer yes/no (will fill buffer with zero if yes, shift buff pointer if no)
     * \param vectorBlockSize Vector instruction block size
     * \param iFirstTree Index of the first tree contributing to prediction
     * \param nTrees Number of trees contributing to prediction
     * \param nClasses Number of data classes
     * \param nRows Number of rows in observation data for which prediction is run
     * \param nColumns Number of columns in observation data
     * \param x Input observation data
     * \param buff A pre-allocated buffer for computations
     * \param[out] res Output prediction result
     */
    template <bool hasAnyMissing, bool isResValidPtr, bool reuseBuffer, size_t vectorBlockSize>
    inline void predict(size_t iFirstTree, size_t nTrees, size_t nClasses, size_t nRows, size_t nColumns, const algorithmFPType * x,
                        algorithmFPType * buff, algorithmFPType * res);

    /**
     * \brief Traverse a number of trees to get prediction results
     *
     * \param isResValidPtr Result pointer is valid yes/no (write result to the pointer if yes, skip if no)
     * \param reuseBuffer Re-use buffer yes/no (will fill buffer with zero if yes, shift buff pointer if no)
     * \param vectorBlockSize Vector instruction block size
     * \param iFirstTree Index of the first tree contributing to prediction
     * \param nTrees Number of trees contributing to prediction
     * \param nClasses Number of data classes
     * \param nRows Number of rows in observation data for which prediction is run
     * \param nColumns Number of columns in observation data
     * \param x Input observation data
     * \param buff A pre-allocated buffer for computations
     * \param[out] res Output prediction result
     */
    template <bool isResValidPtr, bool reuseBuffer, size_t vectorBlockSize>
    inline void predict(size_t iFirstTree, size_t nTrees, size_t nClasses, size_t nRows, size_t nColumns, const algorithmFPType * x,
                        algorithmFPType * buff, algorithmFPType * res);

    /**
     * \brief Traverse a number of trees to get prediction results
     *
     * \param isResValidPtr Result pointer is valid yes/no (write result to the pointer if yes, skip if no)
     * \param reuseBuffer Re-use buffer yes/no (will fill buffer with zero if yes, shift buff pointer if no)
     * \param vectorBlockSizeFactor Vector instruction block size - recursively decremented until it becomes equal to dim.vectorBlockSizeFactor or equal to DimType::minVectorBlockSizeFactor
     * \param iFirstTree Index of the first tree contributing to prediction
     * \param nTrees Number of trees contributing to prediction
     * \param nClasses Number of data classes
     * \param nRows Number of rows in observation data for which prediction is run
     * \param nColumns Number of columns in observation data
     * \param x Input observation data
     * \param buff A pre-allocated buffer for computations
     * \param[out] res Output prediction result
     */
    template <bool isResValidPtr, bool reuseBuffer, size_t vectorBlockSizeFactor>
    inline void predict(size_t iFirstTree, size_t nTrees, size_t nClasses, size_t nRows, size_t nColumns, const algorithmFPType * x,
                        algorithmFPType * buff, algorithmFPType * res, const DimType & dim, BooleanConstant<true> keepLooking);

    /**
     * \brief Traverse a number of trees to get prediction results
     *
     * \param isResValidPtr Result pointer is valid yes/no (write result to the pointer if yes, skip if no)
     * \param reuseBuffer Re-use buffer yes/no (will fill buffer with zero if yes, shift buff pointer if no)
     * \param vectorBlockSizeFactor Vector instruction block size - recursively decremented until it becomes equal to dim.vectorBlockSizeFactor or equal to DimType::minVectorBlockSizeFactor
     * \param iFirstTree Index of the first tree contributing to prediction
     * \param nTrees Number of trees contributing to prediction
     * \param nClasses Number of data classes
     * \param nRows Number of rows in observation data for which prediction is run
     * \param nColumns Number of columns in observation data
     * \param x Input observation data
     * \param buff A pre-allocated buffer for computations
     * \param[out] res Output prediction result
     * \param dim DimType helper
     * \param keepLooking
     */
    template <bool isResValidPtr, bool reuseBuffer, size_t vectorBlockSizeFactor>
    inline void predict(size_t iFirstTree, size_t nTrees, size_t nClasses, size_t nRows, size_t nColumns, const algorithmFPType * x,
                        algorithmFPType * buff, algorithmFPType * res, const DimType & dim, BooleanConstant<false> keepLooking);

    /**
     * \brief Traverse a number of trees to get prediction results
     *
     * \param isResValidPtr Result pointer is valid yes/no (write result to the pointer if yes, skip if no)
     * \param reuseBuffer Re-use buffer yes/no (will fill buffer with zero if yes, shift buff pointer if no)
     * \param iFirstTree Index of the first tree contributing to prediction
     * \param nTrees Number of trees contributing to prediction
     * \param nClasses Number of data classes
     * \param nRows Number of rows in observation data for which prediction is run
     * \param nColumns Number of columns in observation data
     * \param x Input observation data
     * \param buff A pre-allocated buffer for computations
     * \param[out] res Output prediction result
     * \param dim DimType helper
     */
    template <bool isResValidPtr, bool reuseBuffer>
    inline void predict(size_t iFirstTree, size_t nTrees, size_t nClasses, size_t nRows, size_t nColumns, const algorithmFPType * x,
                        algorithmFPType * buff, algorithmFPType * res, const DimType & dim);

    /**
     * \brief Traverse a number of trees to get prediction results
     *
     * \param reuseBuffer Re-use buffer yes/no (will fill buffer with zero if yes, shift buff pointer if no)
     * \param iFirstTree Index of the first tree contributing to prediction
     * \param nTrees Number of trees contributing to prediction
     * \param nClasses Number of data classes
     * \param nRows Number of rows in observation data for which prediction is run
     * \param nColumns Number of columns in observation data
     * \param x Input observation data
     * \param buff A pre-allocated buffer for computations
     * \param[out] res Output prediction result
     * \param dim DimType helper
     */
    template <bool reuseBuffer>
    inline void predict(size_t iFirstTree, size_t nTrees, size_t nClasses, size_t nRows, size_t nColumns, const algorithmFPType * x,
                        algorithmFPType * buff, algorithmFPType * res, const DimType & dim);

    /**
     * \brief Get index of element with maximum value / activation
     *
     * \param val Pointer to values
     * \param nClasses Number of columns per value
     * \return size_t The column index with the maximum value
     */
    size_t getMaxClass(const algorithmFPType * val, size_t nClasses) const;

protected:
    const NumericTable * _data;
    NumericTable * _res;
    NumericTable * _prob;
    dtrees::internal::FeatureTypes _featHelper;
    TArray<const TreeType *, cpu> _aTree;
    static constexpr size_t minPaddedRows               = 16;
    const gbt::internal::CompactTreePlan * _compactPlan = nullptr;
    bool _treeParallel                                  = false;
    bool _hasMissingValues                              = false;
};

//////////////////////////////////////////////////////////////////////////////////////////
// PredictBinaryClassificationTask - implementation
//////////////////////////////////////////////////////////////////////////////////////////
template <typename algorithmFPType, CpuType cpu>
services::Status PredictBinaryClassificationTask<algorithmFPType, cpu>::run(const gbt::classification::internal::ModelImpl * m, size_t nIterations,
                                                                            bool predShapContributions, bool predShapInteractions)
{
    // assert we're not requesting both contributions and interactions
    DAAL_ASSERT(!(predShapContributions && predShapInteractions));

    DAAL_ASSERT(!nIterations || nIterations <= m->size());
    DAAL_CHECK_MALLOC(this->_featHelper.init(*this->_data));
    const auto nTreesTotal = (nIterations ? nIterations : m->size());

    const auto nRows = this->_data->getNumberOfRows();
    services::Status s;
    DAAL_OVERFLOW_CHECK_BY_MULTIPLICATION(size_t, nRows, sizeof(algorithmFPType));

    // we convert the bias to a margin if it's > 0
    // otherwise the margin is 0
    algorithmFPType margin(0);
    if (m->getPredictionBias() > FLT_EPSILON)
    {
        margin = getMarginFromModelBias(m->getPredictionBias());
    }

    // compute raw boosted values
    if (this->_res && _prob)
    {
        WriteOnlyRows<algorithmFPType, cpu> resBD(this->_res, 0, nRows);
        DAAL_CHECK_BLOCK_STATUS(resBD);
        const algorithmFPType label[2] = { algorithmFPType(1.), algorithmFPType(0.) };
        algorithmFPType * res          = resBD.get();
        WriteOnlyRows<algorithmFPType, cpu> probBD(_prob, 0, nRows);
        DAAL_CHECK_BLOCK_STATUS(probBD);
        algorithmFPType * prob_pred = probBD.get();
        TArray<algorithmFPType, cpu> expValPtr(nRows);
        algorithmFPType * expVal = expValPtr.get();
        DAAL_CHECK_MALLOC(expVal);
        s = super::runInternal(*m, nTreesTotal, this->_res, margin, predShapContributions, predShapInteractions);
        if (!s) return s;

        auto nBlocks           = daal::threader_get_threads_number();
        const size_t blockSize = nRows / nBlocks;
        nBlocks += (nBlocks * blockSize != nRows);

        daal::threader_for(nBlocks, 1, [&](const size_t iBlock) {
            const size_t startRow  = iBlock * blockSize;
            const size_t finishRow = (((iBlock + 1) == nBlocks) ? nRows : (iBlock + 1) * blockSize);
            daal::internal::MathInst<algorithmFPType, cpu>::vExp(finishRow - startRow, res + startRow, expVal + startRow);

            PRAGMA_OMP_SIMD
            PRAGMA_VECTOR_ALWAYS
            for (size_t iRow = startRow; iRow < finishRow; ++iRow)
            {
                res[iRow] = label[services::internal::SignBit<algorithmFPType, cpu>::get(res[iRow])];
                // Note: 0/1 probabilities are stored together
                prob_pred[2 * iRow + 1] = expVal[iRow] / (algorithmFPType(1.) + expVal[iRow]);
                prob_pred[2 * iRow]     = algorithmFPType(1.) - prob_pred[2 * iRow + 1];
            }
        });
    }

    else if ((!this->_res) && _prob)
    {
        WriteOnlyRows<algorithmFPType, cpu> probBD(_prob, 0, nRows);
        DAAL_CHECK_BLOCK_STATUS(probBD);
        algorithmFPType * prob_pred = probBD.get();
        TArray<algorithmFPType, cpu> expValPtr(nRows);
        algorithmFPType * expVal = expValPtr.get();
        NumericTablePtr expNT    = HomogenNumericTableCPU<algorithmFPType, cpu>::create(expVal, 1, nRows, &s);
        DAAL_CHECK_MALLOC(expVal);
        s = super::runInternal(*m, nTreesTotal, expNT.get(), margin, predShapContributions, predShapInteractions);
        if (!s) return s;

        auto nBlocks           = daal::threader_get_threads_number();
        const size_t blockSize = nRows / nBlocks;
        nBlocks += (nBlocks * blockSize != nRows);
        daal::threader_for(nBlocks, 1, [&](const size_t iBlock) {
            const size_t startRow  = iBlock * blockSize;
            const size_t finishRow = (((iBlock + 1) == nBlocks) ? nRows : (iBlock + 1) * blockSize);
            daal::internal::MathInst<algorithmFPType, cpu>::vExp(finishRow - startRow, expVal + startRow, expVal + startRow);
            for (size_t iRow = startRow; iRow < finishRow; ++iRow)
            {
                // Note: 0/1 probabilities are stored together
                prob_pred[2 * iRow + 1] = expVal[iRow] / (algorithmFPType(1.) + expVal[iRow]);
                prob_pred[2 * iRow]     = algorithmFPType(1.) - prob_pred[2 * iRow + 1];
            }
        });
    }
    else if (this->_res && (!_prob))
    {
        WriteOnlyRows<algorithmFPType, cpu> resBD(this->_res, 0, nRows);
        DAAL_CHECK_BLOCK_STATUS(resBD);
        const algorithmFPType label[2] = { algorithmFPType(1.), algorithmFPType(0.) };
        algorithmFPType * res          = resBD.get();
        s                              = super::runInternal(*m, nTreesTotal, this->_res, margin, predShapContributions, predShapInteractions);
        if (!s) return s;

        // for SHAP values, the score from runInternal is what we need
        if (!(predShapContributions || predShapInteractions))
        {
            // convert the score to a class label
            typedef services::internal::SignBit<algorithmFPType, cpu> SignBit;
            PRAGMA_OMP_SIMD
            for (size_t iRow = 0; iRow < nRows; ++iRow)
            {
                // probability is a sigmoid(f) hence sign(f) can be checked
                const algorithmFPType initial = res[iRow];
                const int sign                = SignBit::get(initial);
                res[iRow]                     = label[sign];
            }
        }
    }
    return s;
}

template <typename algorithmFPType, CpuType cpu>
algorithmFPType PredictBinaryClassificationTask<algorithmFPType, cpu>::getMarginFromModelBias(algorithmFPType bias) const
{
    DAAL_ASSERT((0.0 < bias) && (bias < 1.0));
    constexpr algorithmFPType one(1);
    // convert bias to margin
    return -one * daal::internal::MathInst<algorithmFPType, cpu>::sLog(one / bias - one);
}

//////////////////////////////////////////////////////////////////////////////////////////
// PredictMulticlassTask - implementation
//////////////////////////////////////////////////////////////////////////////////////////

template <typename algorithmFPType, CpuType cpu>
void PredictMulticlassTask<algorithmFPType, cpu>::updateResult(algorithmFPType * res, algorithmFPType * val, size_t iRow, size_t i, size_t nClasses,
                                                               BooleanConstant<true> dispatcher)
{
    res[iRow + i] = getMaxClass(val + i * nClasses, nClasses);
}

template <typename algorithmFPType, CpuType cpu>
void PredictMulticlassTask<algorithmFPType, cpu>::updateResult(algorithmFPType * res, algorithmFPType * val, size_t iRow, size_t i, size_t nClasses,
                                                               BooleanConstant<false> dispatcher)
{}

template <typename algorithmFPType, CpuType cpu>
algorithmFPType * PredictMulticlassTask<algorithmFPType, cpu>::updateBuffer(algorithmFPType * buff, size_t buf_shift, size_t buf_size,
                                                                            BooleanConstant<true> dispatcher)
{
    services::internal::service_memset_seq<algorithmFPType, cpu>(buff, algorithmFPType(0), buf_size);
    return buff;
}

template <typename algorithmFPType, CpuType cpu>
algorithmFPType * PredictMulticlassTask<algorithmFPType, cpu>::updateBuffer(algorithmFPType * buff, size_t buf_shift, size_t buf_size,
                                                                            BooleanConstant<false> dispatcher)
{
    return buff + buf_shift;
}

template <typename algorithmFPType, CpuType cpu>
bool PredictMulticlassTask<algorithmFPType, cpu>::checkForMissing(const algorithmFPType * x, size_t iFirstTree, size_t nTrees, size_t nRows,
                                                                  size_t nColumns)
{
    if (_treeParallel) return _hasMissingValues;
    size_t nLvlTotal = 0;
    for (size_t iTree = iFirstTree; iTree < iFirstTree + nTrees; ++iTree)
    {
        nLvlTotal += this->_aTree[iTree]->getMaxLvl();
    }
    if (nLvlTotal <= nColumns)
    {
        // Checking is complicated. Better to do it during inference.
        return true;
    }
    else
    {
        for (size_t idx = 0; idx < nRows * nColumns; ++idx)
        {
            if (MathInst<algorithmFPType, cpu>::sIsNaN(x[idx])) return true;
        }
    }
    return false;
}

template <typename algorithmFPType, CpuType cpu>
template <bool hasUnorderedFeatures, bool hasAnyMissing, bool isResValidPtr, bool reuseBuffer, size_t vectorBlockSize>
void PredictMulticlassTask<algorithmFPType, cpu>::predict(size_t iFirstTree, size_t nTrees, size_t nClasses, size_t nRows, size_t nColumns,
                                                          const algorithmFPType * x, algorithmFPType * buff, algorithmFPType * res)
{
    dispatcher_t<hasUnorderedFeatures, hasAnyMissing> dispatcher;
    size_t iRow = 0;
    for (; iRow + vectorBlockSize <= nRows; iRow += vectorBlockSize)
    {
        algorithmFPType * val = updateBuffer(buff, iRow * nClasses, nClasses * vectorBlockSize, BooleanConstant<reuseBuffer>());
        predictByTreesVector<hasUnorderedFeatures, hasAnyMissing, vectorBlockSize>(val, iFirstTree, nTrees, nClasses, x + iRow * nColumns,
                                                                                   dispatcher);
        for (size_t i = 0; i < vectorBlockSize; ++i)
        {
            updateResult(res, val, iRow, i, nClasses, BooleanConstant<isResValidPtr>());
        }
    }
#if defined(__AVX2__)
    if constexpr (std::is_same<algorithmFPType, float>::value && !hasUnorderedFeatures && vectorBlockSize == 32)
    {
        constexpr size_t maxColumns = 32, maxClasses = 16;
        const size_t tail = nRows - iRow;
        if (_compactPlan && tail >= minPaddedRows && nColumns <= maxColumns && nClasses <= maxClasses)
        {
            // Keep inactive lanes in private storage. Only real rows participate in the reduction.
            float inputs[32 * maxColumns] = {};
            float scores[32 * maxClasses] = {};
            float * val                   = updateBuffer(buff, iRow * nClasses, tail * nClasses, BooleanConstant<reuseBuffer>());
            std::copy_n(x + iRow * nColumns, tail * nColumns, inputs);
            std::copy_n(val, tail * nClasses, scores);
            predictByTreesVector<false, hasAnyMissing, 32>(scores, iFirstTree, nTrees, nClasses, inputs, dispatcher);
            std::copy_n(scores, tail * nClasses, val);
            for (size_t i = 0; i < tail; ++i) updateResult(res, val, iRow, i, nClasses, BooleanConstant<isResValidPtr>());
            return;
        }
    }
#endif
    for (; iRow < nRows; ++iRow)
    {
        algorithmFPType * val = updateBuffer(buff, iRow * nClasses, nClasses, BooleanConstant<reuseBuffer>());
        predictByTrees(val, iFirstTree, nTrees, nClasses, x + iRow * nColumns, dispatcher);
        updateResult(res, val, iRow, 0, nClasses, BooleanConstant<isResValidPtr>());
    }
}

template <typename algorithmFPType, CpuType cpu>
template <bool hasAnyMissing, bool isResValidPtr, bool reuseBuffer, size_t vectorBlockSize>
void PredictMulticlassTask<algorithmFPType, cpu>::predict(size_t iFirstTree, size_t nTrees, size_t nClasses, size_t nRows, size_t nColumns,
                                                          const algorithmFPType * x, algorithmFPType * buff, algorithmFPType * res)
{
    if (this->_featHelper.hasUnorderedFeatures())
    {
        predict<true, hasAnyMissing, isResValidPtr, reuseBuffer, vectorBlockSize>(iFirstTree, nTrees, nClasses, nRows, nColumns, x, buff, res);
    }
    else
    {
        predict<false, hasAnyMissing, isResValidPtr, reuseBuffer, vectorBlockSize>(iFirstTree, nTrees, nClasses, nRows, nColumns, x, buff, res);
    }
}

template <typename algorithmFPType, CpuType cpu>
template <bool isResValidPtr, bool reuseBuffer, size_t vectorBlockSize>
void PredictMulticlassTask<algorithmFPType, cpu>::predict(size_t iFirstTree, size_t nTrees, size_t nClasses, size_t nRows, size_t nColumns,
                                                          const algorithmFPType * x, algorithmFPType * buff, algorithmFPType * res)
{
    const bool hasAnyMissing = checkForMissing(x, iFirstTree, nTrees, nRows, nColumns);
    if (hasAnyMissing)
    {
        predict<true, isResValidPtr, reuseBuffer, vectorBlockSize>(iFirstTree, nTrees, nClasses, nRows, nColumns, x, buff, res);
    }
    else
    {
        predict<false, isResValidPtr, reuseBuffer, vectorBlockSize>(iFirstTree, nTrees, nClasses, nRows, nColumns, x, buff, res);
    }
}

template <typename algorithmFPType, CpuType cpu>
template <bool isResValidPtr, bool reuseBuffer, size_t vectorBlockSizeFactor>
void PredictMulticlassTask<algorithmFPType, cpu>::predict(size_t iFirstTree, size_t nTrees, size_t nClasses, size_t nRows, size_t nColumns,
                                                          const algorithmFPType * x, algorithmFPType * buff, algorithmFPType * res,
                                                          const DimType & dim, BooleanConstant<true> keepLooking)
{
    constexpr size_t vectorBlockSizeStep = DimType::vectorBlockSizeStep;
    if (dim.vectorBlockSizeFactor == vectorBlockSizeFactor)
    {
        predict<isResValidPtr, reuseBuffer, vectorBlockSizeFactor * vectorBlockSizeStep>(iFirstTree, nTrees, nClasses, nRows, nColumns, x, buff, res);
    }
    else
    {
        predict<isResValidPtr, reuseBuffer, vectorBlockSizeFactor - 1>(iFirstTree, nTrees, nClasses, nRows, nColumns, x, buff, res, dim,
                                                                       BooleanConstant<vectorBlockSizeFactor != DimType::minVectorBlockSizeFactor>());
    }
}

template <typename algorithmFPType, CpuType cpu>
template <bool isResValidPtr, bool reuseBuffer, size_t vectorBlockSizeFactor>
void PredictMulticlassTask<algorithmFPType, cpu>::predict(size_t iFirstTree, size_t nTrees, size_t nClasses, size_t nRows, size_t nColumns,
                                                          const algorithmFPType * x, algorithmFPType * buff, algorithmFPType * res,
                                                          const DimType & dim, BooleanConstant<false> keepLooking)
{
    constexpr size_t vectorBlockSizeStep = DimType::vectorBlockSizeStep;
    predict<isResValidPtr, reuseBuffer, vectorBlockSizeFactor * vectorBlockSizeStep>(iFirstTree, nTrees, nClasses, nRows, nColumns, x, buff, res);
}

template <typename algorithmFPType, CpuType cpu>
template <bool isResValidPtr, bool reuseBuffer>
void PredictMulticlassTask<algorithmFPType, cpu>::predict(size_t iFirstTree, size_t nTrees, size_t nClasses, size_t nRows, size_t nColumns,
                                                          const algorithmFPType * x, algorithmFPType * buff, algorithmFPType * res,
                                                          const DimType & dim)
{
    constexpr size_t maxVectorBlockSizeFactor = DimType::maxVectorBlockSizeFactor;
    if (maxVectorBlockSizeFactor > 1)
    {
        predict<isResValidPtr, reuseBuffer, maxVectorBlockSizeFactor>(iFirstTree, nTrees, nClasses, nRows, nColumns, x, buff, res, dim,
                                                                      BooleanConstant<true>());
    }
    else
    {
        predict<isResValidPtr, reuseBuffer, maxVectorBlockSizeFactor>(iFirstTree, nTrees, nClasses, nRows, nColumns, x, buff, res, dim,
                                                                      BooleanConstant<false>());
    }
}

template <typename algorithmFPType, CpuType cpu>
template <bool reuseBuffer>
void PredictMulticlassTask<algorithmFPType, cpu>::predict(size_t iFirstTree, size_t nTrees, size_t nClasses, size_t nRows, size_t nColumns,
                                                          const algorithmFPType * x, algorithmFPType * buff, algorithmFPType * res,
                                                          const DimType & dim)
{
    if (res)
    {
        predict<true, reuseBuffer>(iFirstTree, nTrees, nClasses, nRows, nColumns, x, buff, res, dim);
    }
    else
    {
        predict<false, reuseBuffer>(iFirstTree, nTrees, nClasses, nRows, nColumns, x, buff, res, dim);
    }
}

template <typename algorithmFPType, CpuType cpu>
size_t PredictMulticlassTask<algorithmFPType, cpu>::getMaxClass(const algorithmFPType * val, size_t nClasses) const
{
    return services::internal::getMaxElementIndex<algorithmFPType, cpu>(val, nClasses);
}

//////////////////////////////////////////////////////////////////////////////////////////
// PredictKernel
//////////////////////////////////////////////////////////////////////////////////////////
template <typename algorithmFPType, prediction::Method method, CpuType cpu>
services::Status PredictKernel<algorithmFPType, method, cpu>::compute(const NumericTable * x, const classification::Model * m, NumericTable * r,
                                                                      NumericTable * prob, size_t nClasses, size_t nIterations,
                                                                      bool predShapContributions, bool predShapInteractions)
{
    const daal::algorithms::gbt::classification::internal::ModelImpl * pModel =
        static_cast<const daal::algorithms::gbt::classification::internal::ModelImpl *>(m);
    if (nClasses == 2)
    {
        PredictBinaryClassificationTask<algorithmFPType, cpu> task(x, r, prob);
        return task.run(pModel, nIterations, predShapContributions, predShapInteractions);
    }
    PredictMulticlassTask<algorithmFPType, cpu> task(x, r, prob);
    return task.run(pModel, nClasses, nIterations, predShapContributions, predShapInteractions);
}

template <typename algorithmFPType, CpuType cpu>
services::Status PredictMulticlassTask<algorithmFPType, cpu>::run(const gbt::classification::internal::ModelImpl * m, size_t nClasses,
                                                                  size_t nIterations, bool predShapContributions, bool predShapInteractions)
{
    // assert we're not requesting both contributions and interactions
    DAAL_ASSERT(!(predShapContributions && predShapInteractions));

    DAAL_ASSERT(!nIterations || nClasses * nIterations <= m->size());
    const auto nTreesTotal = (nIterations ? nIterations * nClasses : m->size());
    DAAL_CHECK_MALLOC(this->_featHelper.init(*this->_data));

    return predictByAllTrees(*m, nTreesTotal, nClasses, m->getPredictionBias());
}

template <typename algorithmFPType, CpuType cpu>
template <bool hasUnorderedFeatures, bool hasAnyMissing>
void PredictMulticlassTask<algorithmFPType, cpu>::predictByTrees(algorithmFPType * val, size_t iFirstTree, size_t nTrees, size_t nClasses,
                                                                 const algorithmFPType * x,
                                                                 const dispatcher_t<hasUnorderedFeatures, hasAnyMissing> & dispatcher)
{
    constexpr size_t blockSize    = DimType::treeVectorBlockSize;
    constexpr size_t maxBlockSize = DimType::maxTreeVectorBlockSize;
    algorithmFPType v[maxBlockSize];
    size_t label = iFirstTree % nClasses;
    for (size_t iTree = iFirstTree, iLastTree = iFirstTree + nTrees, nInBlock = 0; iTree < iLastTree; iTree += nInBlock)
    {
        nInBlock = iLastTree - iTree < maxBlockSize ? iLastTree - iTree : blockSize;
#if defined(__AVX2__)
        if constexpr (std::is_same<algorithmFPType, float>::value && !hasUnorderedFeatures)
        {
            if (_compactPlan)
                gbt::prediction::internal::compactWalk<cpu, hasAnyMissing>(*_compactPlan, x, iTree, iTree + nInBlock, v);
            else
                gbt::prediction::internal::predictForTreesVector<algorithmFPType, TreeType, cpu, hasUnorderedFeatures, hasAnyMissing, maxBlockSize>(
                    this->_aTree.get() + iTree, nInBlock, this->_featHelper, x, v, dispatcher);
        }
        else
#endif
        {
            gbt::prediction::internal::predictForTreesVector<algorithmFPType, TreeType, cpu, hasUnorderedFeatures, hasAnyMissing, maxBlockSize>(
                this->_aTree.get() + iTree, nInBlock, this->_featHelper, x, v, dispatcher);
        }
        for (size_t k = 0; k < nInBlock; ++k)
        {
            val[label] += v[k];
            if (++label == nClasses) label = 0;
        }
    }
}

template <typename algorithmFPType, CpuType cpu>
template <bool hasUnorderedFeatures, bool hasAnyMissing, size_t vectorBlockSize>
void PredictMulticlassTask<algorithmFPType, cpu>::predictByTreesVector(algorithmFPType * val, size_t iFirstTree, size_t nTrees, size_t nClasses,
                                                                       const algorithmFPType * x,
                                                                       const dispatcher_t<hasUnorderedFeatures, hasAnyMissing> & dispatcher)
{
#if defined(__AVX2__)
    if constexpr (std::is_same<algorithmFPType, float>::value && !hasUnorderedFeatures && vectorBlockSize % 32 == 0)
    {
        if (_compactPlan)
        {
            const auto done = gbt::prediction::internal::predictCompactRows<cpu, true, hasAnyMissing>(
                *_compactPlan, x, this->_featHelper.getNumberOfFeatures(), vectorBlockSize, iFirstTree, nTrees, val, nClasses);
            iFirstTree += done;
            nTrees -= done;
        }
    }
#endif
    algorithmFPType v[vectorBlockSize];
    for (size_t iTree = iFirstTree, iLastTree = iFirstTree + nTrees; iTree < iLastTree; ++iTree)
    {
        gbt::prediction::internal::predictForTreeVector<algorithmFPType, TreeType, cpu, hasUnorderedFeatures, hasAnyMissing, vectorBlockSize>(
            *this->_aTree[iTree], this->_featHelper, x, v, dispatcher);

        PRAGMA_OMP_SIMD
        PRAGMA_VECTOR_ALWAYS
        for (size_t j = 0; j < vectorBlockSize; ++j) val[(iTree % nClasses) + j * nClasses] += v[j];
    }
}

template <typename algorithmFPType, CpuType cpu>
services::Status PredictMulticlassTask<algorithmFPType, cpu>::predictByAllTrees(const gbt::internal::ModelImpl & model, size_t nTreesTotal,
                                                                                size_t nClasses, double bias)
{
    const size_t nCols(_data->getNumberOfColumns());
    const size_t nRows(_data->getNumberOfRows());
    WriteOnlyRows<algorithmFPType, cpu> resBD(_res, 0, nRows);
    DAAL_CHECK_BLOCK_STATUS(resBD);

    daal::SafeStatus safeStat;
    const size_t nTreeBlocks = DimType::getNumberOfTreeParallelBlocks(nTreesTotal, nRows);
#if defined(__AVX2__)
    if constexpr (std::is_same<algorithmFPType, float>::value)
    {
        if (!this->_featHelper.hasUnorderedFeatures())
            // Below one row tile the compact kernel vectorizes across trees.
            _compactPlan = gbt::prediction::internal::batchPlan(model, nTreesTotal, nRows, nCols, 1);
    }
#endif
    if (nTreeBlocks)
    {
        ReadRows<algorithmFPType, cpu> xBD(const_cast<NumericTable *>(_data), 0, nRows);
        DAAL_CHECK_BLOCK_STATUS(xBD);
        _treeParallel     = true;
        _hasMissingValues = gbt::prediction::internal::hasMissingValues(xBD.get(), nRows * nCols);
#if defined(__AVX2__)
        if (!_compactPlan && std::is_same<algorithmFPType, float>::value && gbt::prediction::internal::useCompactTrees(nRows, nTreesTotal)
            && !this->_featHelper.hasUnorderedFeatures() && !_hasMissingValues)
        {
            const auto plan = model.compactPlan(nCols);
            if (plan && nTreesTotal <= plan->count) _compactPlan = plan;
        }
#endif
        TArray<algorithmFPType, cpu> valPtr(nRows * nClasses);
        algorithmFPType * val = valPtr.get();
        DAAL_CHECK_MALLOC(val);
        services::Status s;
        // Below the padded tile threshold only the compact roots are read.
        if (_compactPlan && nRows < minPaddedRows)
        {
            s = gbt::prediction::internal::reduceTreeBlocks<algorithmFPType, cpu>(
                nTreesTotal, nTreeBlocks, nRows * nClasses, algorithmFPType(bias), val, [&](size_t first, size_t count, algorithmFPType * out) {
                    // Keep hot class accumulators private when adjacent blocks share a cache line.
                    if (nRows == 1 && nClasses <= 16)
                    {
                        algorithmFPType local[16] = {};
                        predict<false, false, 32>(first, count, nClasses, nRows, nCols, xBD.get(), local, nullptr);
                        std::copy_n(local, nClasses, out);
                    }
                    else
                        predict<false, false, 32>(first, count, nClasses, nRows, nCols, xBD.get(), out, nullptr);
                });
        }
        else
        {
            this->_aTree.reset(nTreesTotal);
            DAAL_CHECK_MALLOC(this->_aTree.get());
            s = gbt::prediction::internal::predictByTreeBlocks<algorithmFPType, cpu>(
                model, this->_aTree.get(), nTreesTotal, nTreeBlocks, nRows * nClasses, algorithmFPType(bias), val,
                [&](size_t iFirstTree, size_t nTrees, algorithmFPType * out) {
                    const DimType dim(*_data, nTrees, this->_aTree.get() + iFirstTree);
                    predict<false>(iFirstTree, nTrees, nClasses, nRows, nCols, xBD.get(), out, nullptr, dim);
                });
        }
        DAAL_CHECK_STATUS_VAR(s);
        if (resBD.get())
        {
            for (size_t iRow = 0; iRow < nRows; ++iRow) resBD.get()[iRow] = getMaxClass(val + iRow * nClasses, nClasses);
        }
        if (_prob)
        {
            WriteOnlyRows<algorithmFPType, cpu> probBD(_prob, 0, nRows);
            DAAL_CHECK_BLOCK_STATUS(probBD);
            daal::algorithms::optimization_solver::cross_entropy_loss::internal::CrossEntropyLossKernel<
                algorithmFPType, daal::algorithms::optimization_solver::cross_entropy_loss::defaultDense, cpu>::softmaxThreaded(val, probBD.get(),
                                                                                                                                nRows, nClasses);
        }
        return s;
    }

    this->_aTree.reset(nTreesTotal);
    DAAL_CHECK_MALLOC(this->_aTree.get());
    for (size_t i = 0; i < nTreesTotal; ++i) this->_aTree[i] = model.at(i);
    const DimType dim(*_data, nTreesTotal, this->_aTree.get());
    if (_prob)
    {
        WriteOnlyRows<algorithmFPType, cpu> probBD(_prob, 0, dim.nRowsTotal);
        DAAL_CHECK_BLOCK_STATUS(probBD);
        DAAL_OVERFLOW_CHECK_BY_MULTIPLICATION(size_t, nRows, nClasses);
        DAAL_OVERFLOW_CHECK_BY_MULTIPLICATION(size_t, nRows * nClasses, sizeof(algorithmFPType));
        TArray<algorithmFPType, cpu> valPtr(nRows * nClasses);
        algorithmFPType * valFull = valPtr.get();
        services::internal::service_memset<algorithmFPType, cpu>(valFull, algorithmFPType(bias), nRows * nClasses);

        daal::threader_for(dim.nDataBlocks, 1, [&](size_t iBlock) {
            const size_t iStartRow      = iBlock * dim.nRowsInBlock;
            const size_t nRowsToProcess = (iBlock == (dim.nDataBlocks - 1)) ? dim.nRowsTotal - iStartRow : dim.nRowsInBlock;
            algorithmFPType * valL      = valFull + iStartRow * nClasses;
            algorithmFPType * val       = valL;
            ReadRows<algorithmFPType, cpu> xBD(const_cast<NumericTable *>(_data), iStartRow, nRowsToProcess);
            DAAL_CHECK_BLOCK_STATUS_THR(xBD);
            algorithmFPType * res = resBD.get() ? resBD.get() + iStartRow : nullptr;

            predict<false>(0, nTreesTotal, nClasses, nRowsToProcess, nCols, xBD.get(), valL, res, dim);
        });
        algorithmFPType * prob_pred = probBD.get();
        daal::algorithms::optimization_solver::cross_entropy_loss::internal::CrossEntropyLossKernel<
            algorithmFPType, daal::algorithms::optimization_solver::cross_entropy_loss::defaultDense, cpu>::softmaxThreaded(valFull, prob_pred, nRows,
                                                                                                                            nClasses);
    }
    else if (!_prob && this->_res)
    {
        ClassesRawBoostedTls lsData(nClasses * dim.vectorBlockSizeFactor * dim.vectorBlockSizeStep);
        daal::threader_for(dim.nDataBlocks, 1, [&](size_t iBlock) {
            algorithmFPType * const val = lsData.local();
            const size_t iStartRow      = iBlock * dim.nRowsInBlock;
            const size_t nRowsToProcess = (iBlock == (dim.nDataBlocks - 1)) ? dim.nRowsTotal - iStartRow : dim.nRowsInBlock;
            ReadRows<algorithmFPType, cpu> xBD(const_cast<NumericTable *>(_data), iStartRow, nRowsToProcess);
            DAAL_CHECK_BLOCK_STATUS_THR(xBD);
            algorithmFPType * res = resBD.get() + iStartRow;

            predict<true, true>(0, nTreesTotal, nClasses, nRowsToProcess, nCols, xBD.get(), val, res, dim);
        });
    }

    return safeStat.detach();
}

} /* namespace internal */
} /* namespace prediction */
} /* namespace classification */
} /* namespace gbt */
} /* namespace algorithms */
} /* namespace daal */

#endif

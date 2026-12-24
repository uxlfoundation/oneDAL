.. Copyright contributors to the oneDAL project
..
.. Licensed under the Apache License, Version 2.0 (the "License");
.. you may not use this file except in compliance with the License.
.. You may obtain a copy of the License at
..
..     http://www.apache.org/licenses/LICENSE-2.0
..
.. Unless required by applicable law or agreed to in writing, software
.. distributed under the License is distributed on an "AS IS" BASIS,
.. WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
.. See the License for the specific language governing permissions and
.. limitations under the License.


.. _adaptive-bf16:

Choosing CPU matrix multiplication precision
==============================================

This experimental setting is process-wide. The default mode is ``STRICT``. To let eligible dense FP32 CPU operations
use Intel AMX BF16, set the process environment before loading oneDAL.

.. code-block:: bash

   export ONEDAL_FLOAT32_MATMUL_PRECISION=ADAPTIVE_BF16

Keep the input tables in FP32.
Use separate processes to compare modes. To restore the default, unset the
variable before starting the next process. Existing ``ALLOW_BF16`` and
``REQUIRE_BF16`` settings use a separate dispatch policy.

When to try it
--------------

Try large batches that reuse an operand, especially features stored as
exact BF16 values in FP32 or nonnegative integer pixels divided by 255.
The implementation checks the values and can recover the byte scale.
Avoid rounding your data solely to trigger acceleration.

The current CPU implementation checks AMX BF16 support, the build,
memory budget, feature count (64 through 16384) and the following conditions.
These thresholds are implementation details and may change.

* Brute-force Euclidean kNN requires at least 128 training rows and at most
  one neighbor per 32 training rows. Start with at least 1024 queries for
  a new training operand or 256 for a reusable snapshot. Double these
  minima for a residual product. Normally each worker needs a query
  block. With a one-product limit and 256 training rows per block,
  covering at least half the workers suffices.
* Dense Lloyd training starts at 128 rows and 128 centers. Centers are
  prepared again each iteration. A later iteration may switch to FP32.
  Parallel center reduction uses an extra double per feature per active
  partition (up to the smaller of the worker and center counts). If this
  workspace is unavailable, the reduction runs serially.
* Full Euclidean DBSCAN and brute-force Euclidean HDBSCAN require at
  least 256 rows. Requesting the HDBSCAN single-linkage tree disables
  this optimization.
* Linear kernels require at least 1024 by 256 output entries and RBF
  kernels at least 512 by 512. Rectangular outputs are supported.

The dense CPU backends select internal hyperparameters once per call.
They use the operation, dimensions, L2 cache size and maximum worker count.
By default kNN uses 128 queries per block. It uses 64 queries per block for up to 128 features or
fewer than 128 queries per worker. With at least 512 features and 2 MiB
of L2 it can use 256 training rows per block if their BF16 panel fits
in L2. With a one-product limit and 256 training rows per block,
it uses 32 queries per block when there are fewer than 33 queries per
worker on average. If even 128 BF16 rows exceed L2, kNN requires at least 512
training rows to try adaptive preparation. These are heuristics.
The selector does not time the workload or change the precision setting.

Precision and cost
------------------

BF16 products accumulate in FP32. Where supported, a second product
includes the rounding residual of one operand. If both operands require
correction, only the dense linear kernel can use a third product.
This requires at least 2048 output rows, 1024 output columns, 512 features
and 2 MiB of L2 with a known worker count. To estimate work per worker,
the selector counts complete 256 by 1024 output regions (256 by 512
for 1024 or more features). It permits three products only when there
are at least as many regions as workers. For example, a 2048 by 1024
output with 784 features qualifies with up to eight workers. If both
operands require correction and only two products are allowed, the
kernel uses FP32. Inputs needing just one correction remain eligible
for two products.

For inputs split into high and
low parts, the kernel adds high times high, high times low and low times
high. It omits low times low. This saves one multiplication at the cost
of an extra source of error. Smaller two-residual cases fall back to FP32.
Linear also uses FP32 for very small scales to avoid underflow when
compensating for the byte scale of both operands.
RBF and self-distance
products require both operands to fit a single component. Nonzero
magnitudes outside [2^-50, 2^52), infinities and NaNs prevent preparation.

The kNN filter recomputes candidate distances directly before insertion.
Large common offsets can make the lower bound too loose to discard
candidates. Direct recomputation can then dominate runtime. The final
FP32 keys can tie. The adaptive FP32 fallback recomputes
small squared distances using coordinate differences. For tightly grouped
dense inputs with at least 128 rows per table it may subtract a common
origin first. This requires a checked copy of both tables, charged to the
adaptive preparation budget. The trigger
for recomputation is heuristic. For sensitive workloads compare with an independent
higher-precision reference using direct coordinate differences.

Check neighbor recall, cluster assignments, iteration counts and kernel
values on representative data. DBSCAN recomputes distances near the
radius. Small changes can still affect clustering and the ordering of
near-equal distances. No speedup or bitwise equivalence is guaranteed.

Prepared operands share an internal budget of 256 MiB per operation.
Linear and RBF kernels can reuse a single packed operand within a call
when both inputs have the same shape and refer to the same contiguous
row-major FP32 buffer. This counts once against the budget. Equal values
in separate buffers are packed separately. These kernels prepare the
inputs again on the next call.

Preparation can check and pack values in one pass. The first values
suggest a scale, but the full input determines the representation.
A later value can require another pass or FP32.
If preparation would exceed the budget, the operation can use FP32 instead.
The budget does not cap process memory, output tables or backend workspace.
A model can retain a training snapshot across calls. Benchmark the first
call and repeated calls separately, including the cost of validation,
packing and any extra iterations.

The adaptive mode can be slower than STRICT. A successful BF16 call
is never timed and retried in FP32. Dispatch can skip BF16 before GEMM
when the batch is small, the layout or values are unsupported, or the
memory budget is insufficient. Exact candidate checks in kNN are part
of the algorithm even when BF16 is used throughout the search.

For kNN with 64 through 1024 features and at least 2 MiB of L2, the
selector can round both operands for a single BF16 product. A wider
error bound can increase the number of candidates checked in FP32.
This trades fewer matrix products for more direct distance evaluations.
The policy uses the existing precision setting and requires no extra
algorithm-specific environment variables.

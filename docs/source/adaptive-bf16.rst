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
  minima for a residual product. The number of 128-query blocks must
  cover the worker threads.
* Dense Lloyd training starts at 128 rows and 128 centers. Centers are
  prepared again each iteration. A later iteration may switch to FP32.
* Full Euclidean DBSCAN and brute-force Euclidean HDBSCAN require at
  least 256 rows. Requesting the HDBSCAN single-linkage tree disables
  this optimization.
* Linear kernels require at least 1024 by 256 output entries and RBF
  kernels at least 512 by 512. Rectangular outputs are supported.

Precision and cost
------------------

BF16 products accumulate in FP32. Where supported, a second product
includes the rounding residual of one operand. If both operands require
correction, the standard adaptive policy falls back. RBF and self-distance
products require both operands to fit a single component. Nonzero
magnitudes outside [2^-50, 2^52), infinities and NaNs prevent preparation.

The kNN filter recomputes candidate distances directly before insertion.
Large common offsets can make the lower bound too loose to discard
candidates. Direct recomputation can then dominate runtime. The final
FP32 keys can tie. Even STRICT can lose small distances when subtracting
large norms. For sensitive workloads compare with an independent
higher-precision reference using direct coordinate differences.

Check neighbor recall, cluster assignments, iteration counts and kernel
values on representative data. DBSCAN recomputes distances near the
radius. Small changes can still affect clustering and the ordering of
near-equal distances. No speedup or bitwise equivalence is guaranteed.

``ONEDAL_ADAPTIVE_BF16_MAX_MB`` sets a preparation budget in MiB per
operation (default 256). A value of zero prevents adaptive preparation.
The budget does not cap process memory, output tables or backend workspace.
A model can retain a training snapshot across calls. Benchmark the first
call and repeated calls separately, including the cost of validation,
packing and any extra iterations.

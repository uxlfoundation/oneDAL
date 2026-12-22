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

Try large batches of exact BF16 values stored in FP32 or normalized
byte values, such as integer pixels divided by 255. Avoid rounding
input just to trigger acceleration. The CPU backend checks AMX BF16
support, the build, the workload shape and the operand values.

Prepared operands share an internal budget of 256 MiB per operation.
The budget excludes output tables and backend workspace. Preparation
can check and pack values in one pass. The first values suggest a scale,
but the full input determines the representation. A later value can
require another pass or FP32. Nonzero magnitudes outside [2^-50, 2^52),
infinities and NaNs prevent preparation.

The dense CPU backends select internal parameters once per call using
the operation, dimensions, L2 cache size and maximum worker count.
BF16 products accumulate in FP32. Unsupported layouts or resource limits
can select FP32 before multiplication. Speedups and bitwise equivalence
vary with the data and workload. Compare both modes on representative
data and check the relevant result quality before using the setting.

Full Euclidean DBSCAN
---------------------

Full Euclidean DBSCAN can use one BF16 product with at least 256 rows
and 64 through 16384 features. It recomputes distances near the radius
from coordinate differences. Check cluster assignments with each mode.

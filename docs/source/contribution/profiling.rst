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

Using oneDAL Verbose Mode
=========================

When building applications that call Intel® oneAPI Data Analytics Library functions, it may be useful to determine:

- Which computational kernels are called
- What parameters are passed to them
- How much time is spent to execute the functions
- How much memory they allocate and how much data they copy between host and device
- Which device (CPU/GPU) the kernel is executed on

You can get an application to print this information to a standard output
device by enabling **Intel® oneAPI Data Analytics Library Verbose Mode**.
All logs are printed to the `stderr` stream.

The first call to a verbose-enabled function prints the version information lines. For GPU
applications, one or more GPU information lines follow them.

All libraries of the process (``libonedal_core``, ``libonedal``, ``libonedal_dpc``) record into one
tree, so a DAAL kernel called from a oneAPI algorithm is nested under that algorithm's task.

Verbosity Levels
----------------

The level is set with the environment variable ``ONEDAL_VERBOSE``. Each level is for one job:

.. list-table::
   :header-rows: 1
   :widths: 22 28 50

   * - Setting
     - Use it for
     - What is printed
   * - ``ONEDAL_VERBOSE=0``
     - Disabled (default)
     - Nothing.
   * - ``ONEDAL_VERBOSE=1``
     - Debugging
     - Each call site with its file, line and arguments, and each task with its time, as the
       program runs. See `Level 1: Debugging`_.
   * - ``ONEDAL_VERBOSE=2``
     - Performance
     - The task tree with times, when the process exits or on request. See
       `Levels 2 to 4: The Task Tree`_.
   * - ``ONEDAL_VERBOSE=3``
     - Memory
     - The task tree with allocations and copies instead of times.
   * - ``ONEDAL_VERBOSE=4``
     - Performance and memory
     - The task tree with times, allocations and copies.
   * - ``ONEDAL_VERBOSE=5``
     - Everything
     - Levels 1 and 4 together, service tasks included. See `Level 5: Everything`_.

Take times at level 2. Recording memory costs time for every allocated block, so the times of a
kernel that allocates a lot are longer at levels 3 to 5 than at level 2.

The level is read once, at the first profiled call, and cannot be changed afterwards in the same
process. With the profiler off, each task costs one check of a cached flag.

Level 1: Debugging
------------------

Level 1 shows what runs, from where and with which arguments. Use it to see how far a program got
before it failed.

Example output (for ``cov_dense_batch_profiler``):

::

    csv.read_kernel_cpu<table,float> 1.67ms
    covariance.compute_parameters_cpu<float,dense,compute> 18.98us
    -----------------------------------------------------------------------------
    File: cpp/daal/src/algorithms/covariance/covariance_dense_batch_impl.i, Line: 47
    Profiler task_name: CovarianceDenseBatchKernel::compute
    -----------------------------------------------------------------------------
    File: cpp/daal/src/algorithms/covariance/covariance_impl.i, Line: 55
    Profiler task_name: Covariance::prepareSums
    Covariance::prepareSums 21.37us
    -----------------------------------------------------------------------------
    File: cpp/daal/src/algorithms/covariance/covariance_impl.i, Line: 80
    Profiler task_name: Covariance::prepareCrossProduct Printed args: nFeatures: 10;
    Covariance::prepareCrossProduct 2.08us
    -----------------------------------------------------------------------------
    File: cpp/daal/src/algorithms/covariance/covariance_impl.i, Line: 735
    Profiler task_name: Covariance::updateDenseCrossProductAndSums Printed args: numRowsInBlock: 7; grainSize: 1; maxColsBatched: 4096; smallRowsThreshold: 10000; smallRowsMaxColsBatched: 1024; assumeCentered: 0; isNormalized: 0;
    -----------------------------------------------------------------------------
    File: cpp/daal/src/algorithms/covariance/covariance_impl.i, Line: 497
    Profiler task_name: Covariance::computeDenseCrossProductsAndSumsBatched Printed args: numRowsInBlock: 7; grainSize: 1;
    sums_reducer.update 2.01us
    reducer.join 599ns
    reducer.update.syrkData 8.65ms
    reducer.update 8.00ms
    Covariance::computeDenseCrossProductsAndSumsBatched 9.01ms
    Covariance::updateDenseCrossProductAndSums 9.02ms
    -----------------------------------------------------------------------------
    File: cpp/daal/src/algorithms/covariance/covariance_impl.i, Line: 874
    Profiler task_name: compute.finalizeCovariance
    compute.finalizeCovariance 723ns
    CovarianceDenseBatchKernel::compute 9.11ms
    covariance.CovarianceDenseBatchKernel<float,defaultDense,avx512> 9.13ms
    covariance.compute_kernel_cpu<float,dense,compute> 9.18ms
    covariance.compute_parameters_cpu<float,dense,compute> 3.35us
    covariance.compute_kernel_cpu<float,dense,compute> 93.34us
    covariance.compute_parameters_cpu<float,dense,compute> 1.22us
    covariance.compute_kernel_cpu<float,dense,compute> 50.90us

There are two kinds of lines:

- A call site entry is printed when a ``PROFILER_TASK`` starts for the first time: the file and
  line of the task, its name and, for a task with arguments, their values.
- A task line, ``<name> <time>``, is printed when a task ends. A top-level task, usually an
  algorithm call, is printed on each of its first 16 runs; a nested task the first time its call
  path runs.

The output therefore does not grow with the number of calls or iterations. It stays small enough
for a ``stderr`` pipe nobody reads (a notebook kernel, for example), which would block the
process once full. Level 1 prints no report at exit.

Levels 2 to 4: The Task Tree
----------------------------

Levels 2, 3 and 4 print a hierarchical view of the algorithm execution when the process exits, or
earlier on request (see `Reports on Request`_).

Example output at level 2 (for ``cov_dense_batch_profiler --result cov --repeat 3``):

::

    Algorithm tree analyzer
    |-- csv.read_kernel_cpu<table,float> time: 690.55us 7.74% 1 times in a sequential region
    |-- covariance.compute_parameters_cpu<float,dense,compute> time: 12.20us 0.14% 3 times in a sequential region, per run min 1.16us max 7.83us
    |-- covariance.compute_kernel_cpu<float,dense,compute> time: 8.22ms 92.12% 3 times in a sequential region, per run min 41.27us max 8.11ms
    |  |-- covariance.CovarianceDenseBatchKernel<float,defaultDense,avx512> time: 8.18ms 91.66% 3 times in a sequential region, per run min 33.53us max 8.09ms
    |  |  |-- CovarianceDenseBatchKernel::compute time: 8.18ms 91.65% 3 times in a sequential region, per run min 33.26us max 8.08ms
    |  |  |  |-- Covariance::prepareSums time: 8.96us 0.10% 3 times in a sequential region, per run min 383ns max 7.72us
    |  |  |  |-- Covariance::prepareCrossProduct time: 1.44us 0.02% 3 times in a sequential region, per run min 268ns max 773ns
    |  |  |  |-- Covariance::updateDenseCrossProductAndSums time: 8.16ms 91.45% 3 times in a sequential region, per run min 31.54us max 8.07ms
    |  |  |  |  |-- Covariance::computeDenseCrossProductsAndSumsBatched time: 8.16ms 91.43% 3 times in a sequential region, per run min 31.30us max 8.07ms
    |  |  |  |  |  |-- sums_reducer.update time: 3.69us 0.04% 48 times in a parallel region on 16 threads, 11.81us over all threads
    |  |  |  |  |  |-- reducer.join time: 4.02us 0.05% 90 times in a parallel region on 14 threads, 23.58us over all threads
    |  |  |  |  |  |-- reducer.update time: 7.80ms 87.47% 48 times in a parallel region on 16 threads, 119.16ms over all threads
    |  |  |  |  |  |  |-- reducer.update.syrkData time: 7.80ms 87.45% 87 times in a parallel region on 16 threads, 119.10ms over all threads
    |  |  |  |-- compute.finalizeCovariance time: 1.23us 0.01% 3 times in a sequential region, per run min 318ns max 581ns
    |--(end)
    DAAL KERNEL_PROFILER: kernels total time 8.92ms

Each row is a call path: the same task name under different parents gives different rows, and the
runs of a path are merged into one row with their count.

Each oneAPI algorithm call gets a task named after its kernel type, for example
``covariance.compute_kernel_cpu<float,dense,compute>``; a GPU kernel's task is timed on its
queue. A DAAL kernel called through the oneAPI interop layer gets a nested task that names the
instruction set it runs, for example
``covariance.CovarianceDenseBatchKernel<float,defaultDense,avx512>``. These tasks need no
``PROFILER_TASK``. Algorithms whose oneAPI layer calls the DAAL kernel directly, K-means for
example, have no such nested row.

Row Format
~~~~~~~~~~

The report starts with the line ``Algorithm tree analyzer`` and ends with ``|--(end)`` followed by
the ``DAAL KERNEL_PROFILER:`` total lines. Every line in between is one row::

    <indent>|-- <name> [time: <time> <share>% ]<runs> times <where>[, <detail>][, <memory>][, <copies>]

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Field
     - Meaning
   * - ``<indent>``
     - ``|`` and two spaces, once per nesting level. A row is a child of the nearest row above
       it with one level less.
   * - ``<name>``
     - The task name: everything before ``time:``, or before the run count at level 3. The same
       name under another parent is another row. A name can contain commas.
   * - ``<time>``
     - Wall time of all runs of the row, including the rows under it. The unit is ``ns``,
       ``us``, ``ms`` or ``s``. A parallel row shows the time of its busiest thread.
       Not printed at level 3.
   * - ``<share>``
     - ``<time>`` as a percentage of ``kernels total time``, which is the sum of the top-level
       rows. Not printed at level 3.
   * - ``<runs>``
     - How many times the call path ran, over all threads. The word after it is always
       ``times``.
   * - ``<where>``
     - ``in a sequential region``: one host thread, outside any parallel loop.
       ``in a parallel region on <N> threads``: inside a parallel loop, on ``<N>`` different
       threads. ``on a SYCL queue``: a task that waits for its queue at both ends, so its time
       is the device's.
   * - ``<detail>``
     - For a parallel row, ``<time> over all threads``: the time summed over the threads that
       ran it. For another row with more than one run, ``per run min <time> max <time>``: its
       fastest and its slowest run. Not printed at level 3.
   * - ``<memory>``
     - ``host memory <bytes> in <n> blocks[ peak <bytes>][ held <bytes>]``, then the same for
       ``device memory``, see `Memory`_. One block is written ``1 block``. Printed at levels 3
       to 5 for a row that allocated, itself or in the rows under it.
   * - ``<copies>``
     - ``<direction> <bytes> in <n> copies`` for each direction that had copies, see
       `Transfers`_. One copy is written ``1 copy``. Printed at levels 3 to 5.

Byte counts use ``B``, ``KB``, ``MB`` and ``GB`` in powers of 1024. Times and byte counts are
rounded to two decimals.

Reading the Times
~~~~~~~~~~~~~~~~~

- A task run by a thread of a parallel loop is nested under the task that started the loop,
  whichever thread ran it.
- A parallel row has two times. ``<time>`` is its busiest thread, which is close to what the
  loop adds to the wall time of the row above it. ``over all threads`` is the work the loop did;
  divided by ``<runs>`` it is the time of one run.
- A row is never longer than the row it is in. Rows under the same parent can still add up to
  more than the parent when they are parallel: each takes its own busiest thread.
- For a sequential row whose children are sequential too, the row's time minus the children's
  times is the time spent in code that has no task of its own. With parallel children the
  difference also holds the time threads waited or were not scheduled.
- ``per run min`` is the figure least affected by other load on the machine. A ``max`` far above
  it means the runs were uneven: a first run that warms up, or interference.
- ``kernels total time`` covers the oneDAL kernels only. An application or a Python package
  spends time outside them, for example converting its data.

Memory
~~~~~~

At levels 3 to 5, allocations made through oneDAL's allocators are recorded: the DAAL heap
(``daal_malloc``, which also backs oneAPI host arrays), the scalable allocator behind per-thread
buffers, and USM through the oneAPI backend. A row that allocated shows, for host and device
memory separately:

- the bytes and blocks allocated by the task and the tasks under it;
- ``peak``, the most memory live at once while the task ran, above the level at its start. Only
  sequential rows have it. It is approximate while other threads run tasks: it counts what they
  allocate, and their tasks starting or ending restart the window, which can hide part of the peak.
  Threads inside a parallel region add their blocks to the live count in batches, so a peak
  reached there can be short by up to 256 KB per thread;
- ``held``, the bytes the task allocated that were not freed when the report was built. It is
  printed only when it is not zero.

Example output at level 3 (the same program):

::

    Algorithm tree analyzer
    |-- csv.read_kernel_cpu<table,float> 1 times in a sequential region, host memory 1.06MB in 237 blocks peak 1.05MB
    |-- covariance.compute_parameters_cpu<float,dense,compute> 3 times in a sequential region
    |-- covariance.compute_kernel_cpu<float,dense,compute> 3 times in a sequential region, host memory 51.87KB in 360 blocks peak 15.65KB
    |  |-- covariance.CovarianceDenseBatchKernel<float,defaultDense,avx512> 3 times in a sequential region, host memory 43.36KB in 282 blocks peak 12.89KB
    |  |  |-- CovarianceDenseBatchKernel::compute 3 times in a sequential region, host memory 43.36KB in 282 blocks peak 12.89KB
    |  |  |  |-- Covariance::prepareSums 3 times in a sequential region
    |  |  |  |-- Covariance::prepareCrossProduct 3 times in a sequential region
    |  |  |  |-- Covariance::updateDenseCrossProductAndSums 3 times in a sequential region, host memory 43.36KB in 282 blocks peak 12.89KB
    |  |  |  |  |-- Covariance::computeDenseCrossProductsAndSumsBatched 3 times in a sequential region, host memory 43.36KB in 282 blocks peak 12.89KB
    |  |  |  |  |  |-- sums_reducer.update 48 times in a parallel region on 16 threads
    |  |  |  |  |  |-- reducer.join 90 times in a parallel region on 15 threads
    |  |  |  |  |  |-- reducer.update 48 times in a parallel region on 16 threads
    |  |  |  |  |  |  |-- reducer.update.syrkData 87 times in a parallel region on 16 threads
    |  |  |  |-- compute.finalizeCovariance 3 times in a sequential region
    |--(end)
    DAAL KERNEL_PROFILER: memory peak host 1.08MB, device 0B

The ``memory peak`` line is the process-wide peak of recorded memory, including tables oneDAL
allocated for the application, such as the result of a CSV read. A buffer the application owns
and wraps in a table is not recorded. Clearing a report restarts the peak at the memory live at
that moment.

Memory that oneMKL, TBB, the SYCL runtime or the driver allocate internally is not recorded; on
CPU, oneMKL's BLAS buffers are often most of the process's memory. For process totals use a heap
profiler such as ``valgrind --tool=massif`` or heaptrack, or a Level Zero tracer on GPU.

A block is recorded where it is allocated. The row of the task that frees it shows nothing.

Transfers
~~~~~~~~~

At levels 3 to 5, copies through oneAPI's USM copy helpers and the ``ndarray`` copy primitive are
recorded by direction: host to device, device to host and device to device. The direction comes
from the USM types of the two pointers. USM shared memory counts as device, except that a copy
from device memory into shared memory is a copy to the host, as that is how results are brought
back. A copy between two host pointers is not recorded. Each copy is charged to the task open on
the calling thread, as an allocation is.

Each row gets the count and bytes per direction, and a report with copies ends with the
process totals::

    |-- covariance_algo_compute time: 26.63ms 39.60% 1 times on a SYCL queue, ..., device to device 8.20KB in 2 copies
    ...
    DAAL KERNEL_PROFILER: copies host to device 7.81KB in 1 copy, device to host 400B in 1 copy, device to device 8.20KB in 2 copies

Copies that oneMKL, oneDPL or an MPI or oneCCL library make on their own, other kernels that copy
data element by element, and page migration of USM shared memory are not recorded.

GPU Tasks
~~~~~~~~~

A task given a SYCL queue waits for the queue when it starts and when it ends, so its time covers
the device work submitted inside it and nothing submitted before it. Profiling therefore changes
how device work overlaps; time a GPU workload without ``ONEDAL_VERBOSE`` for throughput figures.

Level 5: Everything
-------------------

Level 5 prints what levels 1 and 4 print, and additionally:

- records the service tasks, such as the conversion of a table to an array, which the other
  levels skip;
- adds the ``__PRETTY_FUNCTION__`` of the call site to each call site entry;
- prints the first 16 runs of every call site and call path instead of the first one;
- prints a line for the first 16 copies of each direction on a call path as they are
  submitted::

    copy host to device 8000 bytes outside any task
    copy device to device 8000 bytes in covariance_algo_compute

Examples
--------

:ref:`cpp_cov_dense_batch_profiler.cpp` and :ref:`cpp_pca_dense_batch_profiler.cpp` run covariance
and PCA under the profiler. Their command-line options select the input file, what to compute (the
covariance result options, the PCA method and component count) and how many times to call the
algorithm, so the merged rows and their counts can be seen on a workload of your choosing::

    ONEDAL_VERBOSE=2 ./cov_dense_batch_profiler --result all --repeat 10
    ONEDAL_VERBOSE=4 ./pca_dense_batch_profiler --method svd --components 3 --repeat 10

The report follows the program's own output when the process exits.

Reports on Request
------------------

The report is printed when the process exits. A process that does not exit, such as a notebook
kernel, can ask for it at any point through a C entry point of ``libonedal_core``:

.. code-block:: python

    import ctypes
    import sklearnex  # any package that loads oneDAL

    core = ctypes.CDLL("libonedal_core.so.4")
    core._onedal_profiler_report(b"report.txt", 1)  # append the report to the file, then clear

Load the library after the package that uses it, so that the process already has it and the C++
runtime it needs. The file name ends with the binary version of the library, as in the installed
package.

The first argument is the file to append to, or ``None`` for ``stderr``; a non-zero second argument
drops everything recorded so far, so the next report covers only the calls made after it. To drop
what was recorded without keeping a report, for a warm-up call for example, write it to
``/dev/null``. Clear only while no oneDAL call runs on another thread. The function returns 0, or
-1 when the file cannot be written; then the error goes to ``stderr`` and nothing is dropped.

The report at exit is still printed after a clear, with the tasks recorded since then.

Tuning a Kernel with the Task Tree
----------------------------------

The task tree is meant to answer where the time and the memory of one algorithm call go, before
and after a change:

#. Run the workload with ``ONEDAL_VERBOSE=2`` for times, and once with ``ONEDAL_VERBOSE=3`` for
   memory. From Python, write a report with ``clear`` set after each call of interest, so that
   every report covers one call.
#. Start from the top-level row with the largest share and go down while one child holds most of
   its parent's time. That row, or the time of its parent that no child accounts for, is where a
   change pays off.
#. When most of a row is in code with no task, add tasks around its stages (see
   `Adding Tasks to a Kernel`_), rebuild and repeat.
#. Change the code and compare the reports row by row. Call paths are stable between builds, so
   the same row can be compared directly.
#. Confirm the gain with ``ONEDAL_VERBOSE`` unset, with the runs of the two builds interleaved.

What to look for in a row:

- **Time per run.** A row with many runs and little time each is dominated by its fixed cost;
  doing the work in fewer, larger runs helps more than making one run faster.
- **Blocks per run.** ``<blocks>`` divided by ``<runs>`` is the number of allocations one run
  makes. Buffers allocated on every iteration of a loop show up here, and so does a large
  difference between the bytes allocated and the ``peak``: the same memory is allocated again and
  again.
- **Threads.** ``on <N> threads`` much below the number of threads available means the loop has
  too few chunks for the pool. ``over all threads`` divided by the busiest thread's time is how
  many threads the loop kept busy.
- **Copies.** ``host to device`` and ``device to host`` copies inside an algorithm's row are data
  that crosses the bus during the call.

Limits to keep in mind:

- One report of one short call is not a measurement. Other load on the machine changes a row by
  tens of percent from one process to the next. Call the algorithm several times in one process
  and read ``per run min``, or compare the medians of several processes, before ranking stages.
- Time inside oneMKL, TBB, the SYCL runtime or a driver has no rows of its own; it is part of the
  task that called them. The same holds for their memory, see `Memory`_.
- A task without a SYCL queue that submits device work is timed by its submission; the device
  time lands in the next task that waits.
- A task costs two clock reads and a hash lookup. Across a stage that takes tens of microseconds
  or more this is below one percent; in a row with hundreds of thousands of short runs it is a
  visible part of the row.

Adding Tasks to a Kernel
------------------------

A task is a scope: it starts where the macro is and ends at the closing brace. The name is the
macro argument as written, without quotes; dots and ``::`` are allowed in it. A second task in the
same scope is nested under the first. To time one stage of a function, put the stage and its task
in a block of their own.

In ``cpp/daal`` (``#include "src/services/service_profiler.h"``):

.. code-block:: cpp

    DAAL_PROFILER_TASK(Covariance::prepareSums);                 // a stage
    DAAL_PROFILER_TASK_WITH_ARGS(Covariance::update, nFeatures); // level 1 also prints nFeatures
    DAAL_PROFILER_THREADING_TASK(reducer.update);                // always reported as parallel

In ``cpp/oneapi/dal`` (``#include "oneapi/dal/detail/profiler.hpp"``):

.. code-block:: cpp

    ONEDAL_PROFILER_TASK(compute_means);                         // a host stage
    ONEDAL_PROFILER_TASK(compute_means, queue);                  // a device stage, timed on the queue
    ONEDAL_PROFILER_TASK_WITH_ARGS_QUEUE(blas.gemm, queue, row_count, column_count);
    ONEDAL_PROFILER_SERVICE_TASK(service::convert);              // recorded only at level 5

- A task opened inside the body of a ``threader_for`` or another parallel loop of the threading
  layer is nested under the task that started the loop and reported as a parallel row, with
  either macro. ``DAAL_PROFILER_THREADING_TASK`` is for a body that runs in parallel without going
  through the threading layer.
- Pass the queue for a stage that submits device work. The task then waits for the queue at both
  ends, which is what makes its time the device's, and also what serializes the stages while the
  profiler is on.
- Put tasks around stages, not around single elements. A task around each block of a blocked
  loop is fine for finding a hot spot when a block takes tens of microseconds; take it out, or
  keep only the stage-level task, once the hot spot is found.
- With the profiler off a task costs one check of a cached flag, so tasks can stay in the code.

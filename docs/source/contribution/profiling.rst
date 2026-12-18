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

The level is set with the environment variable ``ONEDAL_VERBOSE``. Level 1 is for crashes; from
level 2 on, each level prints what the level below it prints and adds to it:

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
     - Debugging a crash
     - Each call site with its file, line and arguments the first time it is reached, and the
       tasks open on every thread when the process gets a fatal signal. See
       `Level 1: Debugging a Crash`_.
   * - ``ONEDAL_VERBOSE=2``
     - Performance
     - The task tree with times, when the process exits or on request. See
       `Levels 2 to 4: The Task Tree`_.
   * - ``ONEDAL_VERBOSE=3``
     - Memory
     - Level 2, and in each row the memory allocated and freed and the copies between host and
       device, with their sizes. See `Memory`_ and `Transfers`_.
   * - ``ONEDAL_VERBOSE=4``
     - Service functions
     - Level 3, and the service tasks that the lower levels skip. See `Service Tasks`_.
   * - ``ONEDAL_VERBOSE=5``
     - Everything
     - Levels 1 and 4, and each task and copy as it runs. See `Level 5: Everything`_.

Take times at level 2. Recording memory costs time for every allocated and freed block, so the
times of a kernel that allocates a lot are longer at levels 3 to 5 than at level 2.

The level is read once, at the first profiled call, and cannot be changed afterwards in the same
process. With the profiler off, each task costs one check of a cached flag.

Changes in the Levels
~~~~~~~~~~~~~~~~~~~~~

Earlier releases gave the levels other meanings. A script that sets ``ONEDAL_VERBOSE`` gets this
now:

.. list-table::
   :header-rows: 1
   :widths: 10 40 50

   * - Level
     - Earlier releases
     - Now
   * - ``1``
     - Logger: each call site, on every call
     - Each call site once, and the open tasks on a crash.
   * - ``2``
     - Tracer: each task's time as it ends
     - The task tree with times. The times as tasks end are at level 5.
   * - ``3``
     - Analyzer: the task tree with times
     - The same tree, with memory and copies added to its rows.
   * - ``4``
     - Logger, tracer and analyzer
     - The tree of level 3 with service tasks. The logger and tracer lines are at level 5.
   * - ``5``
     - Level 4 and service tasks
     - Level 4, the logger and tracer lines, and the crash report.

Level 1: Debugging a Crash
--------------------------

Level 1 shows how far a program got before it failed, at little cost: it builds no report.

Each call site is printed the first time a ``PROFILER_TASK`` there starts: the file and line of
the task, its name and, for a task with arguments, their values. Each entry is written to
``stderr`` in one write and flushed, so it is out before the next line of the program runs::

    -----------------------------------------------------------------------------
    File: cpp/daal/src/algorithms/covariance/covariance_impl.i, Line: 80
    Profiler task_name: Covariance::prepareCrossProduct Printed args: nFeatures: 10;

A call site that runs again is not printed again, so the output does not grow with the number of
calls or iterations. It stays small enough for a ``stderr`` pipe nobody reads (a notebook kernel,
for example), which would block the process once full.

The last entry is therefore the last new call site, not always the last task that ran. For that,
when the process gets ``SIGSEGV``, ``SIGBUS``, ``SIGFPE``, ``SIGILL`` or ``SIGABRT``, the
profiler writes the tasks open on every thread at that moment, the signalled thread first, from
the outermost task in. Example output (for ``cov_dense_batch_profiler --repeat 1000000``,
stopped with ``kill -ABRT``)::

    DAAL KERNEL_PROFILER: SIGABRT, oneDAL tasks open:
    DAAL KERNEL_PROFILER: thread 1 (signalled): covariance.compute_kernel_cpu<float,dense,compute> > covariance.CovarianceDenseBatchKernel<float,defaultDense,avx512> > CovarianceDenseBatchKernel::compute > Covariance::updateDenseCrossProductAndSums > Covariance::computeDenseCrossProductsAndSumsBatched

A thread that runs a chunk of a parallel loop starts its line with ``[parallel loop of <task>]``,
the task that started the loop on another thread. A thread with no task open gets no line; when
no thread has one, the report says ``none``. Each thread shows its 32 outermost tasks.

After the report, the signal goes on to the handler that was installed before oneDAL's, or to the
default action, so the process still ends as it would have and a core dump is still written. A
process that hangs can be made to print the report with ``kill -ABRT <pid>``. The crash report is
written on Linux and other POSIX systems only, and at levels 1 and 5.

A GPU task given a queue waits for it at both ends while the profiler is on (see `GPU Tasks`_), so
an error of a kernel is raised inside the task that submitted it.

Levels 2 to 4: The Task Tree
----------------------------

Levels 2 to 5 print a hierarchical view of the algorithm execution when the process exits, or
earlier on request (see `Reports on Request`_). Level 2 prints nothing while the program runs.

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

    <indent>|-- <name> time: <time> <share>% <runs> times <where>[, <detail>][, <memory>][, <copies>]

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Field
     - Meaning
   * - ``<indent>``
     - ``|`` and two spaces, once per nesting level. A row is a child of the nearest row above
       it with one level less.
   * - ``<name>``
     - The task name: everything before ``time:``. The same name under another parent is another
       row. A name can contain commas.
   * - ``<time>``
     - Wall time of all runs of the row, including the rows under it. The unit is ``ns``,
       ``us``, ``ms`` or ``s``. A parallel row shows the time of its busiest thread.
   * - ``<share>``
     - ``<time>`` as a percentage of ``kernels total time``, which is the sum of the top-level
       rows.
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
       ran it; at level 5 followed by ``per thread min <time>``, the time of the thread that
       spent the least in it. For another row with more than one run,
       ``per run min <time> max <time>``: its fastest and its slowest run.
   * - ``<memory>``
     - ``host memory <bytes> in <n> blocks[ peak <bytes>][ held <bytes>]``, then
       ``host freed <bytes> in <n> blocks``, then the same for ``device``, see `Memory`_. One
       block is written ``1 block``. Printed at levels 3 to 5, each part for a row that
       allocated or freed, itself or in the rows under it.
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

At levels 3 to 5, allocations and frees made through oneDAL's allocators are recorded: the DAAL
heap (``daal_malloc``, which also backs oneAPI host arrays), the scalable allocator behind
per-thread buffers, and USM through the oneAPI backend. A row shows, for host and device memory
separately:

- the bytes and blocks allocated by the task and the tasks under it;
- ``peak``, the most memory live at once while the task ran, above the level at its start. Only
  sequential rows have it. It is approximate while other threads run tasks: it counts what they
  allocate, and their tasks starting or ending restart the window, which can hide part of the peak.
  Threads inside a parallel region add their blocks to the live count in batches, so a peak
  reached there can be short by up to 256 KB per thread;
- ``held``, the bytes the task allocated that were not freed when the report was built. It is
  printed only when it is not zero;
- ``freed``, the bytes and blocks of recorded memory the task and the tasks under it freed,
  wherever they were allocated. A table or array released by the application outside any task
  is not charged to a row.

Example output at level 3 (the same program):

::

    Algorithm tree analyzer
    |-- csv.read_kernel_cpu<table,float> time: 952.80us 7.51% 1 times in a sequential region, host memory 1.06MB in 237 blocks peak 1.05MB, host freed 1.05MB in 200 blocks
    |-- covariance.compute_parameters_cpu<float,dense,compute> time: 25.81us 0.20% 3 times in a sequential region, per run min 2.21us max 13.70us
    |-- covariance.compute_kernel_cpu<float,dense,compute> time: 11.71ms 92.29% 3 times in a sequential region, per run min 101.79us max 11.46ms, host memory 51.87KB in 360 blocks peak 15.65KB, host freed 17.25KB in 153 blocks
    |  |-- covariance.CovarianceDenseBatchKernel<float,defaultDense,avx512> time: 11.59ms 91.35% 3 times in a sequential region, per run min 86.76us max 11.39ms, host memory 43.36KB in 282 blocks peak 12.89KB, host freed 10.15KB in 84 blocks
    |  |  |-- CovarianceDenseBatchKernel::compute time: 11.59ms 91.32% 3 times in a sequential region, per run min 86.50us max 11.39ms, host memory 43.36KB in 282 blocks peak 12.89KB, host freed 10.15KB in 84 blocks
    |  |  |  |-- Covariance::prepareSums time: 27.07us 0.21% 3 times in a sequential region, per run min 540ns max 22.12us
    |  |  |  |-- Covariance::prepareCrossProduct time: 1.89us 0.01% 3 times in a sequential region, per run min 423ns max 819ns
    |  |  |  |-- Covariance::updateDenseCrossProductAndSums time: 11.54ms 90.93% 3 times in a sequential region, per run min 83.87us max 11.35ms, host memory 43.36KB in 282 blocks peak 12.89KB, host freed 10.15KB in 84 blocks
    |  |  |  |  |-- Covariance::computeDenseCrossProductsAndSumsBatched time: 11.53ms 90.90% 3 times in a sequential region, per run min 83.24us max 11.35ms, host memory 43.36KB in 282 blocks peak 12.89KB, host freed 10.15KB in 84 blocks
    |  |  |  |  |  |-- sums_reducer.update time: 8.56us 0.07% 48 times in a parallel region on 9 threads, 15.67us over all threads
    |  |  |  |  |  |-- reducer.join time: 4.16us 0.03% 90 times in a parallel region on 16 threads, 20.29us over all threads
    |  |  |  |  |  |-- reducer.update time: 10.88ms 85.75% 48 times in a parallel region on 16 threads, 164.80ms over all threads, host freed 1.62KB in 8 blocks
    |  |  |  |  |  |  |-- reducer.update.syrkData time: 10.87ms 85.70% 87 times in a parallel region on 16 threads, 164.73ms over all threads, host freed 1.62KB in 8 blocks
    |  |  |  |-- compute.finalizeCovariance time: 2.34us 0.02% 3 times in a sequential region, per run min 476ns max 1.38us
    |--(end)
    DAAL KERNEL_PROFILER: kernels total time 12.69ms
    DAAL KERNEL_PROFILER: memory peak host 1.08MB, device 0B

The ``memory peak`` line is the process-wide peak of recorded memory, including tables oneDAL
allocated for the application, such as the result of a CSV read. A buffer the application owns
and wraps in a table is not recorded. Clearing a report restarts the peak at the memory live at
that moment.

Memory that oneMKL, TBB, the SYCL runtime or the driver allocate internally is not recorded; on
CPU, oneMKL's BLAS buffers are often most of the process's memory. For process totals use a heap
profiler such as ``valgrind --tool=massif`` or heaptrack, or a Level Zero tracer on GPU.

A block is charged to the task that allocates it and, when freed, to the task that frees it, so
a row with ``freed`` and no ``memory`` releases what another task allocated, a result for
example.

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

Service Tasks
~~~~~~~~~~~~~

Level 4 also records the service tasks: the conversions of a table to an array
(``service::table2ndarray`` and its variants) and the DAAL ``daal_memcpy_s`` and
``service_memset`` helpers. They run inside hot loops, so the lower levels skip them, and their
time and memory are part of the row that called them. At level 4 they get rows of their own,
which shows how much of a row is spent converting or copying data.

Level 5: Everything
-------------------

Level 5 prints what levels 1 and 4 print, and additionally:

- prints a task line, ``<name> <time>``, when a task ends;
- prints a line for each copy as it is submitted::

    copy host to device 8000 bytes outside any task
    copy device to device 8000 bytes in covariance_algo_compute

- adds the ``__PRETTY_FUNCTION__`` of the call site to each call site entry;
- prints the first 16 runs of every call site, call path and copy direction on a call path,
  instead of only the first call site;
- adds ``per thread min`` to the parallel rows of the report, which with the busiest thread's
  time shows how evenly a loop was spread over its threads.

The live lines show the order in which the tasks ran and the time of single runs, which the tree
merges. Level 5 is the slowest level; use it on a short run.

Examples
--------

:ref:`cpp_cov_dense_batch_profiler.cpp` and :ref:`cpp_pca_dense_batch_profiler.cpp` run covariance
and PCA under the profiler. Their command-line options select the input file, what to compute (the
covariance result options, the PCA method and component count) and how many times to call the
algorithm, so the merged rows and their counts can be seen on a workload of your choosing::

    ONEDAL_VERBOSE=2 ./cov_dense_batch_profiler --result all --repeat 10
    ONEDAL_VERBOSE=3 ./pca_dense_batch_profiler --method svd --components 3 --repeat 10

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
    DAAL_PROFILER_TASK_WITH_ARGS(Covariance::update, nFeatures); // levels 1 and 5 print nFeatures
    DAAL_PROFILER_THREADING_TASK(reducer.update);                // always reported as parallel

In ``cpp/oneapi/dal`` (``#include "oneapi/dal/detail/profiler.hpp"``):

.. code-block:: cpp

    ONEDAL_PROFILER_TASK(compute_means);                         // a host stage
    ONEDAL_PROFILER_TASK(compute_means, queue);                  // a device stage, timed on the queue
    ONEDAL_PROFILER_TASK_WITH_ARGS_QUEUE(blas.gemm, queue, row_count, column_count);
    ONEDAL_PROFILER_SERVICE_TASK(service::convert);              // recorded from level 4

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

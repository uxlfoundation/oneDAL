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

:orphan:
:nosearch:

oneDAL
======

    oneDAL is a C++ library for accelerated machine learning and data analytics on
    CPUs and GPUs, including distributed execution on supported algorithms.

The library has two C++ interfaces. The oneAPI interface supports CPU execution
and SYCL devices, depending on the algorithm. The traditional DAAL interface is
CPU-only. The Extension for Scikit-learn uses oneDAL as a backend for Python.

Get started
-----------

- :doc:`Documentation home <index>`: Overview and links to the full documentation
- :doc:`System requirements <system-requirements>`: Supported platforms and dependencies
- :doc:`Installation <installation>`: Install oneDAL and set up the environment
- :doc:`Quick start <quick-start>`: Build and run a first example
- :doc:`Examples <examples>`: C++ and SYCL code organized by algorithm

Developer guide and reference
-----------------------------

- :doc:`oneAPI interfaces <oneapi-interfaces>`: Programming guide for the oneAPI C++ interface
- :doc:`DAAL interfaces <daal-interfaces>`: Programming guide for the traditional C++ interface
- :doc:`API reference <api/index>`: oneAPI C++ types, algorithms, and functions
- :doc:`Data management <onedal/data-management/index>`: Tables, arrays, builders, and accessors
- :doc:`Distributed computing <onedal/spmd/index>`: SPMD execution and communication
- :doc:`Deprecations <deprecation>`: Deprecated APIs and features

Optional
--------

- :doc:`Contributing guide <contribution/coding_guide>`: Coding conventions for contributors
- :doc:`Bibliography <bibliography>`: References for algorithms and methods

.. only:: llms_full

   - `Full documentation in one file <llms-full.txt>`_: Combined Markdown for bulk reading

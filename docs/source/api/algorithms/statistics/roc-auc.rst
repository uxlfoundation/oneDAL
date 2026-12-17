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

.. default-domain:: cpp

.. _api_roc_auc:

=======
ROC AUC
=======

.. include::  ../../../includes/statistics/roc-auc-introduction.rst

------------------------
Mathematical formulation
------------------------

Refer to :ref:`Developer Guide: ROC AUC <alg_roc_auc>`.

---------------------
Programming Interface
---------------------
All types and functions in this section are declared in the
``oneapi::dal::roc_auc`` namespace and are available via inclusion of the
``oneapi/dal/algo/roc_auc.hpp`` header file.

Descriptor
----------
.. onedal_class:: oneapi::dal::roc_auc::descriptor

Method tags
~~~~~~~~~~~
.. onedal_tags_namespace:: oneapi::dal::roc_auc::method

Task tags
~~~~~~~~~
.. onedal_tags_namespace:: oneapi::dal::roc_auc::task

.. _roc_auc_c_api:

Computing :expr:`compute(...)`
------------------------------
.. _roc_auc_c_api_input:

Input
~~~~~
.. onedal_class:: oneapi::dal::roc_auc::compute_input

.. _roc_auc_c_api_result:

Result
~~~~~~
.. onedal_class:: oneapi::dal::roc_auc::compute_result

Operation
~~~~~~~~~
.. function:: template <typename Descriptor> \
              roc_auc::compute_result compute(const Descriptor& desc, \
                                      const roc_auc::compute_input& input)

   :param desc: ROC AUC algorithm descriptor :expr:`roc_auc::descriptor`
   :param input: Input data for the computing operation

   Preconditions
      | :expr:`input.y0.is_empty == false`
      | :expr:`input.y1.is_empty == false`
      | :expr:`input.y0.row_count == input.y1.row_count`
      | :expr:`input.y0` contains both classes

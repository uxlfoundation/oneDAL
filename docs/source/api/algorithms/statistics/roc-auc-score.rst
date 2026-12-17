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

.. _api_roc_auc_score:

=============
ROC AUC Score
=============

.. include::  ../../../includes/statistics/roc-auc-score-introduction.rst

------------------------
Mathematical formulation
------------------------

Refer to :ref:`Developer Guide: ROC AUC score <alg_roc_auc_score>`.

---------------------
Programming Interface
---------------------
All types and functions in this section are declared in the
``oneapi::dal::roc_auc_score`` namespace and are available via inclusion of the
``oneapi/dal/algo/roc_auc_score.hpp`` header file.

Descriptor
----------
.. onedal_class:: oneapi::dal::roc_auc_score::descriptor

Method tags
~~~~~~~~~~~
.. onedal_tags_namespace:: oneapi::dal::roc_auc_score::method

Task tags
~~~~~~~~~
.. onedal_tags_namespace:: oneapi::dal::roc_auc_score::task

.. _roc_auc_score_c_api:

Computing :expr:`compute(...)`
------------------------------
.. _roc_auc_score_c_api_input:

Input
~~~~~
.. onedal_class:: oneapi::dal::roc_auc_score::compute_input

.. _roc_auc_score_c_api_result:

Result
~~~~~~
.. onedal_class:: oneapi::dal::roc_auc_score::compute_result

Operation
~~~~~~~~~
.. function:: template <typename Descriptor> \
              roc_auc_score::compute_result compute(const Descriptor& desc, \
                                      const roc_auc_score::compute_input& input)

   :param desc: ROC AUC score algorithm descriptor :expr:`roc_auc_score::descriptor`
   :param input: Input data for the computing operation

   Preconditions
      | :expr:`input.y0.is_empty == false`
      | :expr:`input.y1.is_empty == false`
      | :expr:`input.y0.row_count == input.y1.row_count`
      | :expr:`input.y0` contains both classes

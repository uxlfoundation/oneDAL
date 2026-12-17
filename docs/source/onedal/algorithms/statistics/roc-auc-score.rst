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

.. _alg_roc_auc_score:

=============
ROC AUC Score
=============

.. include::  ../../../includes/statistics/roc-auc-score-introduction.rst

------------------------
Mathematical formulation
------------------------

.. _roc_auc_score_c_math:

Computing
---------

Given :math:`n` observations with true labels :math:`y_i \in \{0, 1\}` and predicted scores
:math:`s_i`, let :math:`P = \{ i : y_i = 1 \}` and :math:`N = \{ i : y_i = 0 \}` be the
positive and the negative observations. The score is the probability that a random positive
observation is scored higher than a random negative one, with ties counted as one half:

.. math::
   \text{AUC} = \frac{1}{|P| \, |N|} \sum_{i \in P} \sum_{j \in N}
   \left( [s_i > s_j] + \frac{1}{2} [s_i = s_j] \right)

Both classes must be present. :math:`+0.0` and :math:`-0.0` are the same score.

.. _roc_auc_score_c_math_dense:

Computation method: *dense*
---------------------------
The method sorts the observations by score and accumulates the counts of positive and negative
observations in each group of tied scores.

---------------------
Programming Interface
---------------------

Refer to :ref:`API Reference: ROC AUC score <api_roc_auc_score>`.

--------
Examples
--------

.. include:: ../../../includes/statistics/roc-auc-score-examples.rst

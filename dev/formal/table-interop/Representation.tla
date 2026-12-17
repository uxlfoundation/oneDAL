--------------------------- MODULE Representation ---------------------------
(*
 * Copyright contributors to the oneDAL project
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
 *
 * SPDX-License-Identifier: Apache-2.0
 *)

EXTENDS Naturals, Sequences

CONSTANTS SkipShift, IgnoreLayout, IgnoreCopy, IgnoreDependency
VARIABLES layout, kind, base, forceCopy, adapterSupported, queueBacked, ready, row, result, branch
vars == <<layout, kind, base, forceCopy, adapterSupported, queueBacked, ready, row, result, branch>>

\* Asymmetric matrix, including an empty CSR row and uneven row boundaries.
Cells == <<1, 0, 2, 0, 0, 0, 0, 3, 4>>
Columns == <<0, 2, 1, 2>>
Offsets == <<0, 2, 2, 4>>
ColMajor == <<1, 0, 0, 0, 0, 3, 2, 0, 4>>
Index(r, c) == 3 * (r - 1) + c
DenseAt(r, c) ==
    IF layout = "row" THEN Cells[Index(r, c)]
    ELSE ColMajor[IF IgnoreLayout THEN Index(r, c) ELSE 3 * (c - 1) + r]
Shift == IF SkipShift THEN base ELSE 1
DAALOffsets == [i \in 1..4 |-> Offsets[i] + Shift]
DAALColumns == [i \in 1..4 |-> Columns[i] + Shift]
NonZeros(r, c) ==
    {i \in (DAALOffsets[r]..(DAALOffsets[r + 1] - 1)) :
         i \in 1..4 /\ DAALColumns[i] = c}
SparseAt(r, c) ==
    IF NonZeros(r, c) = {} THEN 0
    ELSE <<1, 2, 3, 4>>[CHOOSE i \in NonZeros(r, c) : TRUE]

Init == /\ layout \in {"row", "column"}
        /\ kind \in {"homogen", "csr"} /\ base \in 0..1
        /\ forceCopy \in BOOLEAN /\ adapterSupported \in BOOLEAN
        /\ queueBacked \in BOOLEAN /\ ready = ~queueBacked
        /\ row = 0 /\ result = <<>>
        /\ branch = "pending"

NeedsCopy == forceCopy \/ queueBacked \/ ~adapterSupported

CompleteInput == /\ ~ready /\ branch = "pending"
                 /\ ready' = TRUE
                 /\ UNCHANGED <<layout, kind, base, forceCopy, adapterSupported, queueBacked,
                                row, result, branch>>

Convert == /\ branch = "pending"
           /\ (ready \/ IgnoreDependency)
           /\ branch' = IF NeedsCopy /\ ~IgnoreCopy THEN "copy"
                        ELSE IF kind = "csr" THEN "csr"
                        ELSE IF layout = "row" THEN "row" ELSE "soa"
           /\ UNCHANGED <<layout, kind, base, forceCopy, adapterSupported, queueBacked, ready,
                          row, result>>

ReadRow == /\ branch # "pending" /\ row < 3
           /\ row' = row + 1
           /\ result' = result \o [c \in 1..3 |->
                    IF kind = "csr" THEN SparseAt(row', c) ELSE DenseAt(row', c)]
           /\ UNCHANGED <<layout, kind, base, forceCopy, adapterSupported, queueBacked, ready,
                          branch>>

Spec == Init /\ [][CompleteInput \/ Convert \/ ReadRow]_vars
Policy == branch # "pending" => (branch = "copy") = NeedsCopy
ReadyAtConversion == branch # "pending" => ready
PrefixValues == result = SubSeq(Cells, 1, 3 * row)
=============================================================================

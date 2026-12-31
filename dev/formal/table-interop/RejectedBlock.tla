--------------------------- MODULE RejectedBlock ----------------------------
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

EXTENDS Naturals, FiniteSets
CONSTANTS Clients, AdmitWrite
VARIABLES data, held, stage, releases
vars == <<data, held, stage, releases>>

\* Each client tries the unsupported CSR write request, then retries readOnly.
Init == /\ data = 7 /\ held = {}
        /\ stage = [c \in Clients |-> "first"] /\ releases = 0

WriteRequest(c) ==
    /\ stage[c] = "first"
    /\ stage' = [stage EXCEPT ![c] = "retry"]
    /\ data' = IF AdmitWrite THEN 8 ELSE data
    /\ UNCHANGED <<held, releases>>

ReadRequest(c) ==
    /\ stage[c] = "retry"
    /\ stage' = [stage EXCEPT ![c] = "reading"]
    /\ held' = held \cup {c}
    /\ UNCHANGED <<data, releases>>

Return(c) ==
    /\ c \in held
    /\ stage' = [stage EXCEPT ![c] = "done"]
    /\ held' = held \ {c} /\ releases' = releases + 1
    /\ UNCHANGED data

Next == \E c \in Clients : WriteRequest(c) \/ ReadRequest(c) \/ Return(c)
Spec == Init /\ [][Next]_vars /\
        (\A c \in Clients : WF_vars(WriteRequest(c)) /\
            WF_vars(ReadRequest(c)) /\ WF_vars(Return(c)))
ReadOnly == data = 7
Accounting == held = {c \in Clients : stage[c] = "reading"} /\
              releases = Cardinality({c \in Clients : stage[c] = "done"})
EventuallyReturned == <> (\A c \in Clients : stage[c] = "done")
=============================================================================

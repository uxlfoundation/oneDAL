(*
Copyright contributors to the oneDAL project

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*)
-------------------------- MODULE MergeBlocksTrace --------------------------
EXTENDS MergeBlocks, Sequences, TraceInput

VARIABLE pos

TraceInit == Init /\ pos = 1

Consume(label, action) ==
    /\ pos <= Len(HostTrace)
    /\ HostTrace[pos] = label
    /\ action
    /\ pos' = pos + 1

K2Label ==
    IF "nodep" \in Mut
    THEN "SubmitK2WithoutK1Dependency"
    ELSE "SubmitK2WithK1Dependency"

TraceNext ==
    /\ Next
    /\ \/ Consume("SubmitK1", SubmitK1)
       \/ Consume(K2Label, SubmitK2)
       \/ Consume("Wait", Wait)
       \/ Consume("Free", Free)
       \/ UNCHANGED <<host, pos>>

\* TLC reports a witness when a path consumes the whole trace and completes.
TraceUnmatched == ~(pos = Len(HostTrace) + 1 /\ host = "done")
=============================================================================

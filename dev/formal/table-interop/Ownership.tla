------------------------------ MODULE Ownership ------------------------------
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

CONSTANTS Readers, OmitRetain, EarlyRelease
VARIABLES source, bridge, leases, phase, freed, blockReleases
vars == <<source, bridge, leases, phase, freed, blockReleases>>

\* One source buffer, one forward alias, and one reverse block shared by views.
\* The initial DAAL adapter acquires its own backing-table reference.
Init == /\ source = TRUE /\ bridge = TRUE /\ leases = {}
        /\ phase = "idle" /\ freed = 0 /\ blockReleases = 0

BackingHeld(s, b, l) == s \/ (b /\ ~OmitRetain) \/ l /= {}

DropSource ==
    /\ source
    /\ source' = FALSE
    /\ freed' = IF BackingHeld(FALSE, bridge, leases) THEN freed ELSE freed + 1
    /\ UNCHANGED <<bridge, leases, phase, blockReleases>>

DropBridge ==
    /\ bridge
    /\ bridge' = FALSE
    /\ freed' = IF BackingHeld(source, FALSE, leases) \/ freed # 0
                THEN freed ELSE freed + 1
    /\ UNCHANGED <<source, leases, phase, blockReleases>>

TakeBlock(r) ==
    /\ bridge /\ phase = "idle" /\ freed = 0
    /\ leases' = {r} /\ phase' = "borrowed"
    /\ UNCHANGED <<source, bridge, freed, blockReleases>>

ShareBlock(r) ==
    /\ phase = "borrowed" /\ r \notin leases
    /\ leases' = leases \cup {r}
    /\ UNCHANGED <<source, bridge, phase, freed, blockReleases>>

DropView(r) ==
    LET remaining == leases \ {r}
        release == remaining = {} \/ EarlyRelease
    IN /\ r \in leases
       /\ leases' = remaining
       /\ phase' = IF remaining = {} THEN "returned" ELSE phase
       /\ blockReleases' = blockReleases + (IF release THEN 1 ELSE 0)
       /\ freed' = IF BackingHeld(source, bridge, remaining) \/ freed # 0
                   THEN freed ELSE freed + 1
       /\ UNCHANGED <<source, bridge>>

Next == DropSource \/ DropBridge
        \/ \E r \in Readers : TakeBlock(r) \/ ShareBlock(r) \/ DropView(r)

Spec == Init /\ [][Next]_vars
LiveBacking == (source \/ bridge \/ leases /= {}) => freed = 0
FinalFree == freed = IF source \/ bridge \/ leases /= {} THEN 0 ELSE 1
BlockReturn == blockReleases = IF phase = "returned" THEN 1 ELSE 0
=============================================================================

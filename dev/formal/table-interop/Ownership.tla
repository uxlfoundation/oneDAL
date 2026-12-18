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

CONSTANTS OmitRetain, EarlyRelease, ReleaseOnPublish
Views == {"values", "columns", "offsets"}
VARIABLES source, bridge, leases, phase, freed, blockReleases
vars == <<source, bridge, leases, phase, freed, blockReleases>>

\* One source buffer, one forward alias, and one reverse block shared by views.
\* The initial DAAL adapter acquires its own backing-table reference.
Init == /\ source = TRUE /\ bridge = TRUE /\ leases = {}
        /\ phase = "idle" /\ freed = 0 /\ blockReleases = 0

BlockHeld(p) == p \in {"acquired", "published"}
BackingHeld(s, b, p) == s \/ (b /\ ~OmitRetain) \/ BlockHeld(p)

DropSource ==
    /\ source
    /\ source' = FALSE
    /\ freed' = IF BackingHeld(FALSE, bridge, phase) THEN freed ELSE freed + 1
    /\ UNCHANGED <<bridge, leases, phase, blockReleases>>

DropBridge ==
    /\ bridge
    /\ bridge' = FALSE
    /\ freed' = IF BackingHeld(source, FALSE, phase) \/ freed # 0
                THEN freed ELSE freed + 1
    /\ UNCHANGED <<source, leases, phase, blockReleases>>

AcquireBlock ==
    /\ bridge /\ phase = "idle" /\ freed = 0
    /\ phase' = "acquired"
    /\ UNCHANGED <<source, bridge, leases, freed, blockReleases>>

RejectBlock ==
    /\ bridge /\ phase = "idle" /\ freed = 0
    /\ phase' = "rejected"
    /\ UNCHANGED <<source, bridge, leases, freed, blockReleases>>

PublishViews ==
    /\ phase = "acquired"
    /\ phase' = "published"
    /\ leases' = Views
    /\ blockReleases' = blockReleases + (IF ReleaseOnPublish THEN 1 ELSE 0)
    /\ UNCHANGED <<source, bridge, freed>>

DropView(r) ==
    LET remaining == leases \ {r}
        nextPhase == IF remaining = {} THEN "returned" ELSE phase
        release == remaining = {} \/ EarlyRelease
    IN /\ r \in leases
       /\ leases' = remaining
       /\ phase' = nextPhase
       /\ blockReleases' = blockReleases + (IF release THEN 1 ELSE 0)
       /\ freed' = IF BackingHeld(source, bridge, nextPhase) \/ freed # 0
                   THEN freed ELSE freed + 1
       /\ UNCHANGED <<source, bridge>>

Next == DropSource \/ DropBridge \/ AcquireBlock \/ RejectBlock \/ PublishViews
        \/ \E r \in Views : DropView(r)

Spec == Init /\ [][Next]_vars
LiveBacking == (source \/ bridge \/ BlockHeld(phase)) => freed = 0
FinalFree == freed = IF source \/ bridge \/ BlockHeld(phase) THEN 0 ELSE 1
BlockReturn == blockReleases = IF phase = "returned" THEN 1 ELSE 0
=============================================================================

----------------------------- MODULE DenseStorage -----------------------------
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

CONSTANT Fault
VARIABLES input, result, bridge, sourceLive, sourceReleased
vars == <<input, result, bridge, sourceLive, sourceReleased>>

Init == /\ input \in [dtype: {"f32", "f64", "i32", "i64"},
                       target: {"f32", "f64"},
                       layout: {"row", "column"},
                       forced: BOOLEAN,
                       queueBacked: BOOLEAN]
        /\ result = [dtype |-> "none", layout |-> "none", buffer |-> "none"]
        /\ bridge = "pending"
        /\ sourceLive = TRUE /\ sourceReleased = FALSE

NeedsCopy == input.forced \/ input.queueBacked \/ input.dtype = "i64"

Convert == /\ bridge = "pending"
           /\ result' = [dtype |-> IF NeedsCopy \/ Fault = "retypeAlias"
                                   THEN input.target ELSE input.dtype,
                          layout |-> IF NeedsCopy THEN "row" ELSE input.layout,
                          buffer |-> IF NeedsCopy /\ Fault # "reuseSource"
                                     THEN "copy" ELSE "source"]
           /\ bridge' = "open"
           /\ UNCHANGED <<input, sourceLive, sourceReleased>>

DropSource == /\ bridge # "pending" /\ sourceLive
              /\ sourceLive' = FALSE
              /\ sourceReleased' = (bridge = "closed" \/ result.buffer = "copy"
                                    \/ Fault = "releaseAlias")
              /\ UNCHANGED <<input, result, bridge>>

DropBridge == /\ bridge = "open"
              /\ bridge' = "closed"
              /\ sourceReleased' = ~sourceLive
              /\ UNCHANGED <<input, result, sourceLive>>

Spec == Init /\ [][Convert \/ DropSource \/ DropBridge]_vars

ResultType == bridge # "pending" =>
              result.dtype = (IF NeedsCopy THEN input.target ELSE input.dtype)

ResultStorage == bridge # "pending" =>
                 /\ result.buffer = (IF NeedsCopy THEN "copy" ELSE "source")
                 /\ result.layout = (IF NeedsCopy THEN "row" ELSE input.layout)

BackingLifetime == sourceReleased =
                   (~sourceLive /\ (bridge = "closed" \/ result.buffer = "copy"))
=============================================================================

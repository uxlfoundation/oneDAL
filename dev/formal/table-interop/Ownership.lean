/-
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

SPDX-License-Identifier: Apache-2.0
-/
import Lean

namespace TableInterop

-- A direct handle and any finite number of views of the same acquired block.
structure Owners where
  handles : Nat
  views : Nat
  returned : Nat

inductive Step : Owners -> Owners -> Prop where
  | shareHandle (h v r : Nat) :
      Step (Owners.mk (h + 1) v r) (Owners.mk (h + 2) v r)
  | dropHandle (h v r : Nat) :
      Step (Owners.mk (h + 1) v r) (Owners.mk h v r)
  | shareView (h v : Nat) :
      Step (Owners.mk h (v + 1) 0) (Owners.mk h (v + 2) 0)
  | dropView (h v : Nat) :
      Step (Owners.mk h (v + 2) 0) (Owners.mk h (v + 1) 0)
  | returnBlock (h : Nat) :
      Step (Owners.mk h 1 0) (Owners.mk h 0 1)

inductive Reachable : Owners -> Prop where
  | acquired : Reachable (Owners.mk 1 1 0)
  | next : Reachable before -> Step before after -> Reachable after

def LeaseInvariant (s : Owners) : Prop :=
  s.returned = if s.views = 0 then 1 else 0

theorem returnAfterLastView {s : Owners} (path : Reachable s) : LeaseInvariant s := by
  induction path with
  | acquired => rfl
  | next _ step ih =>
    cases step <;> simp_all [LeaseInvariant]

theorem liveViewKeepsBlock {s : Owners} (path : Reachable s) (live : 0 < s.views) :
    s.returned = 0 := by
  simpa [LeaseInvariant, Nat.ne_of_gt live] using returnAfterLastView path

def backingReferences (s : Owners) : Nat := s.handles + (if s.views = 0 then 0 else 1)

theorem liveViewKeepsBacking {s : Owners} (live : 0 < s.views) :
    0 < backingReferences s := by
  simp [backingReferences, Nat.ne_of_gt live]

theorem noOwnersExactlyWhenBackingCanBeFreed (s : Owners) :
    Iff (backingReferences s = 0) (And (s.handles = 0) (s.views = 0)) := by
  by_cases empty : s.views = 0 <;> simp [backingReferences, empty]

end TableInterop

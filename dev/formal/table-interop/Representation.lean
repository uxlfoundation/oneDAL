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

def rowMajor (columns row column : Nat) : Nat := row * columns + column
def columnMajor (rows row column : Nat) : Nat := column * rows + row

theorem rowMajorBound {rows columns row column : Nat}
    (rowValid : row < rows) (columnValid : column < columns) :
    rowMajor columns row column < rows * columns := by
  have bound := Nat.mul_le_mul_right columns (show row + 1 <= rows by omega)
  rw [Nat.add_mul, Nat.one_mul] at bound
  unfold rowMajor
  omega

theorem columnMajorBound {rows columns row column : Nat}
    (rowValid : row < rows) (columnValid : column < columns) :
    columnMajor rows row column < rows * columns := by
  rw [Nat.mul_comm rows columns]
  exact rowMajorBound columnValid rowValid

private theorem rowMajorOrdered {columns row1 row2 col1 col2 : Nat}
    (rowOrder : row1 < row2) (columnValid : col1 < columns) :
    rowMajor columns row1 col1 < rowMajor columns row2 col2 := by
  have bound := Nat.mul_le_mul_right columns (show row1 + 1 <= row2 by omega)
  rw [Nat.add_mul, Nat.one_mul] at bound
  unfold rowMajor
  omega

theorem rowMajorInjective {width r s c d : Nat} (hc : c < width) (hd : d < width)
    (same : rowMajor width r c = rowMajor width s d) : And (r = s) (c = d) := by
  have hrs : Not (r < s) := fun h => (Nat.ne_of_lt (rowMajorOrdered (col2 := d) h hc)) same
  have hsr : Not (s < r) := fun h => (Nat.ne_of_lt (rowMajorOrdered (col2 := c) h hd)) same.symm
  have hr : r = s := by omega
  subst s
  unfold rowMajor at same
  exact And.intro rfl (by omega)

theorem columnMajorInjective {height r s c d : Nat} (hr : r < height) (hs : s < height)
    (same : columnMajor height r c = columnMajor height s d) : And (r = s) (c = d) := by
  have proof := rowMajorInjective hr hs same
  exact And.intro proof.2 proof.1

def toOneBased (i : Nat) := i + 1
def toZeroBased (i : Nat) := i - 1

theorem csrIndexRoundTrip (i : Nat) : toZeroBased (toOneBased i) = i := by
  rfl

theorem csrRowLength (first last : Nat) :
    toOneBased last - toOneBased first = last - first := by
  simp [toOneBased]

theorem csrRowMembership {first last i : Nat} :
    Iff (And (first <= i) (i < last))
      (And (toOneBased first <= toOneBased i) (toOneBased i < toOneBased last)) := by
  unfold toOneBased
  omega

theorem csrColumnInRange {columns column : Nat} (valid : column < columns) :
    And (1 <= toOneBased column) (toOneBased column <= columns) := by
  unfold toOneBased
  omega

-- A length checked against the remaining capacity stays in the original row range.
theorem blockFits {rows first count : Nat} (start : first <= rows)
    (length : count <= rows - first) : first + count <= rows := by
  omega

end TableInterop

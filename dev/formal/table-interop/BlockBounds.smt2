; Copyright contributors to the oneDAL project
;
; Licensed under the Apache License, Version 2.0 (the "License");
; you may not use this file except in compliance with the License.
; You may obtain a copy of the License at
;
;     http://www.apache.org/licenses/LICENSE-2.0
;
; Unless required by applicable law or agreed to in writing, software
; distributed under the License is distributed on an "AS IS" BASIS,
; WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
; See the License for the specific language governing permissions and
; limitations under the License.
;
; SPDX-License-Identifier: Apache-2.0

; Model the signed endpoint in block_info and unsigned DAAL block clipping.
(set-logic QF_BV)
(declare-const first (_ BitVec 64))
(declare-const count (_ BitVec 64))
(declare-const rows (_ BitVec 64))
(declare-const row (_ BitVec 64))
(define-fun end () (_ BitVec 64) (bvadd first count))
(define-fun max64 () (_ BitVec 64) #x7fffffffffffffff)
; Checking operands for signed representability alone admits overflow.
(push)
(assert (bvule first rows))
(assert (bvule rows max64))
(assert (bvule count max64))
(assert (bvsgt first end))
(check-sat)
(pop)

; The baseline DAAL row and feature reads compare the wrapped sum.
(define-fun remaining () (_ BitVec 64) (bvsub rows first))
(define-fun legacy-count () (_ BitVec 64) (ite (bvult end rows) count remaining))
(push)
; DAAL returns an empty block before this expression when first >= rows.
(assert (bvult first rows))
(assert (bvult (bvadd first legacy-count) first))
(check-sat)
(pop)

; The subtraction-first clipping used by the fix also handles unsigned counts.
(define-fun clipped () (_ BitVec 64)
  (ite (bvuge first rows) #x0000000000000000 (ite (bvult count remaining) count remaining)))
(define-fun clipped-end () (_ BitVec 64) (bvadd first clipped))
(push)
(assert (bvule first rows))
(assert (or (bvult clipped-end first) (bvugt clipped-end rows)))
(check-sat)
(pop)

; Exactly the requested rows that exist in the table belong to the block.
(define-fun in-request () Bool
  (and (bvuge row first) (bvult row rows) (bvult (bvsub row first) count)))
(define-fun in-block () Bool
  (and (bvuge row first) (bvult (bvsub row first) clipped)))
(assert (xor in-request in-block))
(check-sat)

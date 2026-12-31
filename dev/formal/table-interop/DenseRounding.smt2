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

(set-logic QF_FPBV)
(declare-const magnitude (_ BitVec 32))
(declare-const negative Bool)
(assert (bvuge magnitude (_ bv16777215 32)))
(assert (bvule magnitude (_ bv16777219 32)))

(define-fun i32 () (_ BitVec 32) (ite negative (bvneg magnitude) magnitude))
(define-fun i64 () (_ BitVec 64) ((_ sign_extend 32) i32))

; Binary32 encodings for 2^24 - 1, 2^24, 2^24 + 2 and 2^24 + 4.
(define-fun expected-positive () Float32
  ((_ to_fp 8 24)
    (ite (= magnitude (_ bv16777215 32)) #x4b7fffff
    (ite (bvule magnitude (_ bv16777217 32)) #x4b800000
    (ite (= magnitude (_ bv16777218 32)) #x4b800001 #x4b800002)))))
(define-fun expected () Float32
  (ite negative (fp.neg expected-positive) expected-positive))

; Truncating instead of rounding gives a different result at a midpoint.
(push)
(assert (distinct ((_ to_fp 8 24) RTZ i64) expected))
(check-sat)
(pop)

(define-fun rounded () Float32 ((_ to_fp 8 24) RNE i64))
(push)
(assert (or (distinct ((_ to_fp 8 24) RNE i32) expected)
            (distinct rounded expected)))
(check-sat)
(pop)

; Reading a binary32 copy as binary64 cannot recover rounded-off integer bits.
(define-fun lost-precision () Bool
  (distinct ((_ to_fp 11 53) RNE rounded) ((_ to_fp 11 53) RNE i64)))
(assert (distinct lost-precision
                  (or (= magnitude (_ bv16777217 32)) (= magnitude (_ bv16777219 32)))))
(check-sat)

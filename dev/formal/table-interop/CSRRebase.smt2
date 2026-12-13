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

; base-one offsets and signed representation on the oneAPI side.
(set-logic QF_BV)
(declare-const first (_ BitVec 64))
(declare-const last (_ BitVec 64))
(define-fun one () (_ BitVec 64) #x0000000000000001)
(define-fun max64 () (_ BitVec 64) #x7fffffffffffffff)
(define-fun shifted-first () (_ BitVec 64) (bvadd first one))
(define-fun shifted-last () (_ BitVec 64) (bvadd last one))
(assert (bvule first last))
(assert (bvule last max64))

; An offset that fits as zero-based may exceed INT64_MAX after rebasing.
(push)
(assert (bvslt shifted-last #x0000000000000000))
(check-sat)
(pop)

; Reserving room for the terminal sentinel preserves ordering and row length.
(push)
(assert (bvult last max64))
(assert (or (bvsgt shifted-first shifted-last)
            (bvslt shifted-first one)
            (distinct (bvsub shifted-last shifted-first) (bvsub last first))))
(check-sat)
(pop)

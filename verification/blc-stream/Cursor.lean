import Filters

namespace Residual
open StreamLink Verificatum.Lazy DelayedStream

-- Supply the missing tail to a live closure. Terms and supplied byte cells
-- are immutable. Only the observer's open-input marker changes.
mutual
def fill (input : C) : C → C
  | .tag .need => input
  | .tag k => .tag k
  | .code t env => .code t (fillEnv input env)
def fillEnv (input : C) : List C → List C
  | [] => []
  | c::cs => fill input c :: fillEnv input cs
end

private theorem fillMap (input : C) (e : List C) : fillEnv input e = e.map (fill input) := by
  induction e with
  | nil => rfl
  | cons a as ih => simp [fillEnv,ih]

private theorem fillAppend (input : C) (xs ys : List C) :
    fillEnv input (xs ++ ys) = fillEnv input xs ++ fillEnv input ys := by simp [fillMap]

private def filledValue (input : C) : HeadValue → HeadValue
  | .fn b env => .fn b (fillEnv input env)
  | .neutral k args => .neutral k (fillEnv input args)

private def settled : HeadValue → Prop
  | .fn .. => True
  | .neutral k _ => k ≠ .need

private theorem filledWh (h : Wh c v) (ok : settled v) (input : C) :
    Wh (fill input c) (filledValue input v) := by
  induction h with
  | @tag k => cases k <;> first | exact Wh.tag | exact False.elim (ok rfl)
  | lam => exact .lam
  | var found _ ih =>
    exact .var (by rw [fillMap,List.getElem?_map,found]; rfl) (ih ok)
  | appFn _ _ ihF ihB => exact .appFn (ihF trivial) (ihB ok)
  | @appNeutral f e k xs a _ ih =>
    change Wh (.code (.app f a) (fillEnv input e)) (.neutral k (fillEnv input (xs ++ [_])))
    rw [fillAppend]
    exact .appNeutral (ih ok)

private theorem settledBefore (s : Spine v args w) (ok : settled w) : settled v := by
  induction s with
  | nil => exact ok
  | fn => trivial
  | neutral _ ih => exact ih ok

private theorem filledSpine (s : Spine v args w) (ok : settled w) (input : C) :
    Spine (filledValue input v) (fillEnv input args) (filledValue input w) := by
  induction s with
  | nil => exact .nil
  | fn h rest ih =>
    exact .fn (filledWh h (settledBefore rest ok) input) (ih ok)
  | neutral rest ih =>
    apply Spine.neutral
    simpa [filledValue,fillAppend,fillEnv] using (ih ok)

private theorem filledLook (h : Look c args k fs) (ok : k ≠ .need) (input : C) :
    Look (fill input c) (fillEnv input args) k (fillEnv input fs) := by
  obtain ⟨v,hv,s⟩ := h.proof
  exact ⟨⟨_,filledWh hv (settledBefore s ok) _,filledSpine s ok _⟩⟩

private theorem filledCell (h : Look c listArgs .cell [x,y]) (input : C) :
    Look (fill input c) listArgs .cell [fill input x, fill input y] :=
  filledLook h (by decide) input

private theorem filledOctet (h : Octet n a c (.write b)) (input : C) :
    Octet n a (fill input c) (.write b) := by
  generalize hr : Reply.write b = reply at h
  induction h with
  | waitList | waitBit => cases hr
  | nil h => cases hr; exact .nil (filledLook h (by decide) _)
  | zero hc hb _ ih =>
    exact .zero (filledCell hc _) (filledLook hb (by decide) _) (ih hr)
  | one hc hb _ ih =>
    exact .one (filledCell hc _) (filledLook hb (by decide) _) (ih hr)

theorem consumedFill (past : Consumed bs start cursor) (input : C) :
    Consumed bs (fill input start) (fill input cursor) := by
  induction past with
  | nil => exact .nil
  | cons h b _ ih => exact .cons (filledCell h _) (filledOctet b _) ih

theorem consumedSound (past : Consumed bs start cursor) (ok : stream false t start) :
    ∃ rest, t = bs.foldr Cut.cell rest ∧ stream false rest cursor := by
  induction past generalizing t with
  | nil => exact ⟨_,rfl,ok⟩
  | cons seen byte tail ih =>
    cases t with
    | eof => cases (seen.unique (listEnd ok)).1
    | pending => obtain ⟨_,h⟩ := listWait ok; cases (seen.unique h).1
    | cell b t =>
      obtain ⟨_,_,h,head,rest⟩ := listCell ok
      cases (seen.unique h).2
      cases byte.unique (readByte head)
      obtain ⟨_,eqn,hr⟩ := ih rest
      exact ⟨_,by simp [eqn],hr⟩

private theorem consumedSnoc (past : Consumed bs start cursor)
    (seen : Look cursor listArgs .cell [h,t]) (byte : Octet 8 0 h (.write b)) :
    Consumed (bs ++ [b]) start t := by
  induction past with
  | nil => exact .cons seen byte .nil
  | cons hc hb _ ih => exact .cons hc hb (ih seen)

private theorem fillByte (input : C) (b : UInt8) : fill input (wireByte b) = wireByte b := by
  unfold wireByte
  induction Verificatum.Link.byteBits b with
  | nil => rfl
  | cons x xs ih =>
    cases h : (x == '0') <;> simp_all [pair,yes,no,fill,fillEnv]

def supplied : Option UInt8 → C
  | none => no
  | some b => inputList [b] false

private theorem fillInput (bs : List UInt8) (next : Option UInt8) :
    fill (supplied next) (inputList bs false) =
      inputList (bs ++ next.toList) next.isNone := by
  induction bs with
  | nil => cases next <;> rfl
  | cons b bs ih =>
    change fill _ (pair (wireByte b) (inputList bs false)) =
      pair (wireByte b) (inputList (bs ++ next.toList) next.isNone)
    simp only [pair,fill,fillEnv,fillByte,ih]

-- A related cursor retains the actual target closure after the outputs
-- counted by the existing client Port. The source residual is recoverable
-- from consumedSound at every state, including after a writer resumes.
/-- The independently compiled artifacts and their existing source denotations. -/
inductive Filter where | p | q | pq

def Filter.term : Filter → Term
  | .p => StreamCore.compileEntry StreamCore.sourceP
  | .q => StreamCore.compileEntry StreamCore.sourceQ
  | .pq => linked

def Filter.stage : Filter → Stage
  | .p => .map cr
  | .q => .through lf
  | .pq => firstLine

private theorem realizes (a : Filter) (t : Cut) (env : List C) :
    (stream false t ⟹ stream false (denote a.stage t)) (.code a.term env) := by
  cases a with
  | p => exact pResidual t
  | q => exact qResidual t
  | pq => exact linkedResidual t

def inputCut (p : Port) := p.input.foldr Cut.cell (if p.eof then .eof else .pending)

def replyAt (a : Filter) (p : Port) := observeCut p.index (denote a.stage (inputCut p))

def Related (a : Filter) (p : Port) (c : C) := ∃ bytes, bytes.length = p.index ∧
  Consumed bytes (subject a.term p.input p.eof) c

theorem initialCursor (a : Filter) : Related a {} (subject a.term [] false) := ⟨[],rfl,.nil⟩

theorem supplyCursor (p : Port) (old : Related a p c) (openWriter : p.eof = false)
    (next : Option UInt8) : Related a (accept p next) (fill (supplied next) c) := by
  obtain ⟨bytes,len,past⟩ := old
  have moved := consumedFill past (supplied next)
  simp only [subject,openWriter,fill,fillEnv,fillInput] at moved
  cases next <;> exact ⟨bytes,len,by simpa [accept,subject,openWriter] using moved⟩

private theorem cursorCut (old : Related a p c) : ∃ t,
    stream false t c ∧ observeCut 0 t = replyAt a p := by
  obtain ⟨bytes,len,past⟩ := old
  obtain ⟨t,ht,ok⟩ := consumedSound past (targetCut (f := denote a.stage) (program := a.term) (realizes a) p.input p.eof)
  refine ⟨t,ok,?_⟩
  change _ = observeCut p.index (denote a.stage (inputCut p))
  rw [← len,show denote a.stage (inputCut p) = _ from ht]
  clear past ok ht len
  induction bytes with
  | nil => rfl
  | cons b bs ih => exact ih

theorem writeCursor (old : Related a p c) (reply : replyAt a p = .write b) :
    ∃ head tail, Look c listArgs .cell [head,tail] ∧ Octet 8 0 head (.write b) ∧
      Related a {p with index := p.index+1} tail := by
  obtain ⟨t,ok,h⟩ := cursorCut old
  rw [reply] at h
  cases t with
  | pending | eof => cases h
  | cell byte rest =>
    cases h
    obtain ⟨head,tail,seen,hb,_⟩ := listCell ok
    obtain ⟨bytes,len,past⟩ := old
    exact ⟨head,tail,seen,readByte hb,bytes++[b],by simp [len],consumedSnoc past seen (readByte hb)⟩

theorem waitCursor (old : Related a p c) (reply : replyAt a p = .read) :
    ∃ args, Look c listArgs .need args := by
  obtain ⟨t,ok,h⟩ := cursorCut old
  rw [reply] at h
  cases t with
  | pending => exact listWait ok
  | eof | cell => cases h

theorem doneCursor (old : Related a p c) (reply : replyAt a p = .done) :
    Look c listArgs .nil [] := by
  obtain ⟨t,ok,h⟩ := cursorCut old
  rw [reply] at h
  cases t with
  | eof => exact listEnd ok
  | pending | cell => cases h

theorem productiveCursor (old : Related a p c) (r : Reply) :
    Next 0 c r ↔ r = replyAt a p := by
  obtain ⟨t,ok,h⟩ := cursorCut old
  have next := nextCut ok 0
  rw [h] at next
  exact ⟨fun actual => actual.unique next,fun eqn => eqn ▸ next⟩

private def Complete : Cut → Prop
  | .pending => False
  | .eof => True
  | .cell _ tail => Complete tail

private theorem inputComplete (bs : List UInt8) : Complete (bs.foldr Cut.cell .eof) := by
  induction bs with
  | nil => trivial
  | cons _ _ ih => exact ih

private theorem stageComplete (stage : Stage) (cut : Cut) (h : Complete cut) :
    Complete (denote stage cut) := by
  induction stage generalizing cut with
  | map f =>
    induction cut with
    | pending => exact h
    | eof => trivial
    | cell _ _ ih => exact ih h
  | through pred =>
    induction cut with
    | pending => exact h
    | eof => trivial
    | cell b _ ih =>
      change Complete (if pred b then .eof else _)
      cases pred b <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> first | trivial | exact ih h
  | seq _ _ hp hq => exact hq _ (hp _ h)

private theorem noRead (t : Cut) (i : Nat) (h : Complete t) : observeCut i t ≠ .read := by
  induction t generalizing i with
  | pending => exact False.elim h
  | eof => cases i <;> intro eq <;> cases eq
  | cell _ _ ih => cases i with
    | zero => intro eq; cases eq
    | succ i => exact ih i h

theorem requestCursor (old : Related a p c) (request : Next 0 c .read) :
    p.eof = false ∧ (∃ args, Look c listArgs .need args) ∧
      ∀ next, Related a (accept p next) (fill (supplied next) c) := by
  have reply := ((productiveCursor old _).mp request).symm
  have opened : p.eof = false := by
    cases eqn : p.eof with
    | false => rfl
    | true => exact False.elim (noRead _ _ (stageComplete a.stage _ (by simpa [inputCut, eqn] using inputComplete p.input)) reply)
  exact ⟨opened,waitCursor old reply,supplyCursor p old opened⟩

/-- At any intermediate internal state of a finite observer query, the same
result is still reachable. The accessibility proof excludes silent divergence. -/
theorem internalResidual (look : Look c args k fields)
    (past : Steps (.eval c, args) state) :
    Steps state (.returned (.neutral k fields), []) ∧
      Acc (fun next now => Tick now next) state := by
  have remaining := look.ticks
  have term := lookTerminates look
  generalize eq : (Control.eval c, args) = start at past remaining term
  clear eq
  induction past with
  | refl => exact ⟨remaining, term⟩
  | cons edge _ ih =>
    cases remaining with
    | refl => cases edge
    | cons first rest =>
      cases tickUnique edge first
      exact ih rest (term.inv edge)

end Residual

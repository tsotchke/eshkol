import Cursor

namespace Residual.Normalizer
open StreamLink StreamCore Verificatum.Lazy
open DelayedStream (Cut)

abbrev Machine := State Closure
abbrev Returns (s : Machine) (t : Term) := ∃ n, run closureView n s = some t
def Same (s t : Machine) := ∀ nf, Returns s nf ↔ Returns t nf

private theorem hop (h : tick closureView s = .inr t) : Same s t := by
  intro nf
  constructor
  · rintro ⟨n,ok⟩
    cases n with
    | zero => cases ok
    | succ n => exact ⟨n,by simpa [run,h] using ok⟩
  · rintro ⟨n,ok⟩; exact ⟨n+1,by simpa [run,h] using ok⟩

private theorem lookupSame (d i : Nat) (env : Nat → Closure) (args ks) :
    Same (.seek d (.delay (.var i) env) args ks) (.seek d (env i) args ks) := by
  intro nf
  have eqn (k : Nat) : run closureView k (.seek d (.delay (.var i) env) args ks) =
      run closureView k (.seek d (env i) args ks) := by cases k <;> rfl
  exact exists_congr fun k => by rw [eqn]

private theorem compose (s : Same a b) (t : Same b c) : Same a c :=
  fun nf => (s nf).trans (t nf)

private def tagFits (k : Tag) (h : Head) : Prop :=
  match k with
  | .need => h = .free 0
  | .nil => h = .free 1
  | _ => True

-- The cell-selector tag can denote a fresh bound variable when the
-- normalizer reads under a lambda. The open-input and failure tags have
-- distinct fixed free variables in Core.query.
inductive Represents : C → Closure → Prop where
  | tag : tagFits k h → Represents (.tag k) (.atom h)
  | code : (∀ i c, env[i]? = some c → Represents c (rho i)) →
      Represents (.code t env) (.delay t rho)

private abbrev Env (env : List C) (rho : Nat → Closure) :=
  ∀ i c, env[i]? = some c → Represents c (rho i)

private theorem extend (hc : Represents c x) (he : Env env rho) :
    Env (c::env) (push x rho) := by
  intro i v found
  cases i with
  | zero => cases found; exact hc
  | succ i => exact he i v found

private inductive HeadRep : HeadValue → Closure → List Closure → Prop where
  | fn : Env env rho → HeadRep (.fn b env) (.delay (.lam b) rho) []
  | neutral : tagFits k h →
      HeadRep (.neutral k xs) (.atom h) ys

-- All internal forward moves are finite. Equivalence is under arbitrary
-- remaining arguments and readback frames, so the lemma composes.
private theorem whMachine (proof : Wh c v) (repr : Represents c actual) :
    ∃ head prefixArgs, HeadRep v head prefixArgs ∧ ∀ d args ks,
      Same (.seek d actual args ks) (.seek d head (prefixArgs ++ args) ks) := by
  induction proof generalizing actual with
  | tag => cases repr with | tag fits => exact ⟨_,[],.neutral fits, fun _ _ _ _ => Iff.rfl⟩
  | lam => cases repr with | code env => exact ⟨_,[],.fn env, fun _ _ _ _ => Iff.rfl⟩
  | @var e i c v found _ ih =>
    cases repr with
    | @code _ rho _ env =>
      obtain ⟨head,pre,h,equiv⟩ := ih (env _ _ found)
      exact ⟨head,pre,h,fun d args ks => compose (lookupSame d i rho args ks) (equiv d args ks)⟩
  | @appFn f e b closureEnv x v hf hb ihf ihb =>
    cases repr with
    | @code _ rho _ env =>
      obtain ⟨_,_,frame,funEq⟩ := ihf (Represents.code env)
      cases frame with
      | @fn _ bodyEnv _ bodyOK =>
        obtain ⟨head,pre,h,bodyEq⟩ := ihb (Represents.code (extend (Represents.code env) bodyOK))
        refine ⟨head,pre,h,fun d args ks => ?_⟩
        exact compose (hop (t := .seek d (.delay f rho) (.delay x rho :: args) ks) rfl)
          (compose (funEq d _ ks) (compose (hop (t := .seek d (.delay b (push (.delay x rho) bodyEnv)) args ks) rfl)
            (bodyEq d args ks)))
  | @appNeutral f e k xs x hf ih =>
    cases repr with
    | @code _ rho _ env =>
      obtain ⟨_,ys,frame,funEq⟩ := ih (Represents.code env)
      cases frame with
      | neutral fits =>
        refine ⟨_,ys ++ [.delay x rho],.neutral fits,?_⟩
        intro d args ks
        simpa [List.append_assoc] using compose
          (hop (s := .seek d (.delay (.app f x) rho) args ks)
            (t := .seek d (.delay f rho) (.delay x rho :: args) ks) rfl) (funEq d _ ks)


private def plainPair (x y : Term) := Term.lam (.app (.app (.var 0) x) y)
private def flagNF (zero : Bool) := if zero then Code.yes else Code.no
private def bitsNF : List Bool → Term
  | [] => Code.no
  | b::bs => plainPair (flagNF b) (bitsNF bs)

private theorem renFlag (r : Ren) (b : Bool) : ren r (flagNF b) = flagNF b := by
  cases b <;> rfl

private theorem renBits (r : Ren) (bs : List Bool) : ren r (bitsNF bs) = bitsNF bs := by
  induction bs generalizing r with
  | nil => rfl
  | cons b bs ih =>
    change plainPair (ren (upRen r) (flagNF b)) (ren (upRen r) (bitsNF bs)) = _
    rw [renFlag, ih]; rfl

private theorem byteNormal (b : UInt8) : byteValue b = bitsNF (digits b) := by
  let bit := fun (i : Nat) => !(b.toNat.testBit i)
  have addBit (i : Nat) (xs : List Bool) :
      cellValue (lower 0 (if b.toNat.testBit i then StreamCore.CodeExpr.no else StreamCore.CodeExpr.yes))
        (bitsNF xs) = bitsNF (bit i :: xs) := by
    change plainPair (ren Nat.succ _) (ren Nat.succ _) = _
    rw [renBits]
    cases h : b.toNat.testBit i <;> simp [bit,h] <;> rfl
  have fold (is' : List Nat) (xs : List Bool) :
      is'.foldl (fun tail i => cellValue
        (lower 0 (if b.toNat.testBit i then StreamCore.CodeExpr.no else StreamCore.CodeExpr.yes)) tail)
        (bitsNF xs) = bitsNF (is'.reverse.map bit ++ xs) := by
    induction is' generalizing xs with
    | nil => rfl
    | cons i rest ih => simp only [List.foldl_cons,addBit,ih]; simp
  have eqn := fold (List.range 8) []
  simp only [List.append_nil] at eqn
  refine eqn.trans (congrArg bitsNF ?_)
  unfold digits Verificatum.Link.byteBits
  rw [List.map_map]
  have eqBit (i : Nat) : ((if b.toNat.testBit (7-i) then '1' else '0') == '0') = bit (7-i) := by
    cases h : b.toNat.testBit (7-i) <;> simp [bit,h]
  simp only [Function.comp_def,eqBit]
  rfl

-- A free index denotes the open end; entering a cell shifts that index once.
private def atDepth (n : Nat) : Cut → Term
  | .pending => .var n
  | .eof => Code.no
  | .cell b t => plainPair (bitsNF (digits b)) (atDepth (n+1) t)

private theorem renDepth (r : Ren) (n : Nat) (t : Cut) :
    ren r (atDepth n t) = atDepth (r n) t := by
  induction t generalizing r n with
  | eof | pending => rfl
  | cell b t ih =>
    change plainPair (ren _ (bitsNF _)) (ren _ (atDepth _ _)) = _
    rw [renBits,ih]; rfl

private theorem inputDepth (t : Cut) : inputTerm t = atDepth 0 t := by
  induction t with
  | eof | pending => rfl
  | cell b t ih =>
    simp only [inputTerm,cellValue,byteNormal,ih,renBits,renDepth]
    rfl

private theorem literalBits (bs : List Bool) (e : List C) : bits bs (.code (bitsNF bs) e) := by
  induction bs generalizing e with
  | nil => exact noI
  | cons b bs ih =>
    refine ⟨_,_,_,Wh.lam,fun k => ⟨?_,ih _⟩⟩
    cases b <;> exact ⟨_,Wh.lam⟩

private theorem literalInput (t : Cut) (found : e[n]? = some (.tag .need)) :
    stream false t (.code (atDepth n t) e) := by
  induction t generalizing e n with
  | eof => exact noI
  | pending => exact varI found ⟨_,Wh.tag⟩
  | cell b t ih =>
    exact ⟨_,_,_,Wh.lam,fun k => ⟨literalBits _ _,ih (e := k::e) (n := n+1) found⟩⟩

private abbrev Reads (d : Nat) (c : Closure) (nf : Term) :=
  ∀ ks, Same (.seek d c [] ks) (.emit nf ks)

private theorem forward (edge : tick closureView s = .inr t) (rest : Same t u) : Same s u :=
  compose (hop edge) rest

local macro "tick1" : tactic => `(tactic| refine forward (by rfl) ?_)

private theorem flagReads (ok : flag b c) (repr : Represents c actual) (d : Nat) :
    Reads d actual (flagNF b) := by
  obtain ⟨_,wh⟩ := ok
  obtain ⟨_,_,rep,eqn⟩ := whMachine wh repr
  cases rep with
  | fn env =>
    intro ks; apply compose (eqn d [] ks)
    cases b <;> (tick1; tick1; tick1; tick1; tick1)
    all_goals simp [index,show d+1-d = 1 by omega,flagNF,Same]; exact fun _ => Iff.rfl

private theorem bitsRead (bs : List Bool) (ok : bits bs c) (repr : Represents c actual) (d : Nat) :
    Reads d actual (bitsNF bs) := by
  induction bs generalizing d c actual with
  | nil => exact flagReads (b := false) ok repr d
  | cons b bs ih =>
    obtain ⟨x,y,env,wh,fields⟩ := ok
    obtain ⟨_,_,rep,eqn⟩ := whMachine wh repr
    cases rep with
    | @fn _ rho _ envOK =>
      let projected := fields (.tag .cell)
      have under := extend (Represents.tag (k := .cell) (h := .bound d) trivial) envOK
      have readHead := flagReads projected.1 (Represents.code under) (d+1)
      have readTail := ih projected.2 (Represents.code under) (d+1)
      intro ks; apply compose (eqn d [] ks)
      tick1; tick1; tick1; tick1
      apply compose (readHead _)
      tick1; apply compose (readTail _)
      tick1; tick1
      simp [index,Same,bitsNF,plainPair]


-- Once a free neutral reaches readback with an empty continuation, its spine
-- can finish with a variable/application or fail to finish. Neither outcome
-- supplies the closed lambda expected for a byte or completion.
private inductive ArgBottom : List (Frame Closure) → Prop where
  | last : ArgBottom [.args d h args]
  | push : ArgBottom ks → ArgBottom (f::ks)

private def notLambda : Term → Prop
  | .lam _ => False
  | _ => True

private inductive Guarded : Machine → Prop where
  | seek : ArgBottom ks → Guarded (.seek d c args ks)
  | emit : ArgBottom ks → Guarded (.emit t ks)
  | final : notLambda t → Guarded (.emit t [])

private theorem spineBottom (bot : ArgBottom ks) : Guarded (spine d h args ks) := by
  cases args with
  | nil => exact .emit bot
  | cons => exact .seek (.push bot)

private theorem spineFinal (ok : notLambda h) : Guarded (spine d h args []) := by
  cases args with
  | nil => exact .final ok
  | cons => exact .seek .last

private theorem guardedTick (g : Guarded s) :
    match tick closureView s with
    | .inl nf => notLambda nf
    | .inr next => Guarded next := by
  cases g with
  | @seek ks d c args bot =>
    simp only [tick]
    cases closureView d c with
    | var => exact spineBottom bot
    | app => exact .seek bot
    | lam =>
      cases args with
      | nil => exact .seek (.push bot)
      | cons => exact .seek bot
  | emit bot =>
    cases bot with
    | last => exact spineFinal (h := .app _ _) trivial
    | @push ks f bot =>
      cases f with
      | lam => exact .emit bot
      | args => exact spineBottom bot
  | final ok => exact ok

private theorem guardedResult (g : Guarded s) (ok : Returns s t) : notLambda t := by
  obtain ⟨k,eval⟩ := ok
  induction k generalizing s with
  | zero => cases eval
  | succ k ih =>
    have one := guardedTick g
    cases h : tick closureView s with
    | inl val => simp [run,h] at eval; cases eval; simpa [h] using one
    | inr next => exact ih (by simpa [h] using one) (by simpa [run,h] using eval)

private theorem neutralResult (wh : Wh c (.neutral tag args)) (repr : Represents c actual)
    (ok : Returns (.seek 0 actual [] []) t) : notLambda t := by
  obtain ⟨_,pre,rep,eqn⟩ := whMachine wh repr
  cases rep with
  | neutral fits =>
    have actualHead := (eqn 0 [] [] t).mp ok
    have spineResult := (hop (t := spine 0 (.var _) (pre ++ []) []) rfl t).mp actualHead
    exact guardedResult (spineFinal (h := .var _) trivial) spineResult

private def rejected : Spec where
  holds c := ∃ k args, Wh c (.neutral k args)
  expand h := fun ⟨k,args,w⟩ => ⟨k,args,h w⟩

private def querySpec : Cut → Nat → Answer → Spec
  | .cell b _, 0, .byte _ => byteR b
  | .eof, 0, .complete => flag true
  | .cell _ t, n+1, a => querySpec t n a
  | _, _, _ => rejected

-- Every negative exit has a neutral head; in particular a blocked input
-- cannot accidentally normalize to either expected lambda.
private theorem classify (ok : stream false t (.code s e)) (failure : e[1]? = some (.tag .nil))
    (i : Nat) (answer : Answer) : querySpec t i answer (.code (query s i answer) e) := by
  have fail : rejected (.code (.var 1) e) := varI failure ⟨_,_,Wh.tag⟩
  induction t generalizing s i with
  | eof =>
    have test := appE isNilEnd ok
    cases i with
    | zero => cases answer with
      | byte => exact branchTrue test fail
      | complete => exact branchTrue test yesI
    | succ => exact branchTrue test fail
  | pending =>
    have need := appE isNilWait ok
    cases i with
    | zero =>
      cases answer <;> (obtain ⟨_,w⟩ := need; exact ⟨_,_,Wh.appNeutral (Wh.appNeutral w)⟩)
    | succ => obtain ⟨_,w⟩ := need; exact ⟨_,_,Wh.appNeutral (Wh.appNeutral w)⟩
  | cell b t ih =>
    have test := appE (isNilCell _ _) ok
    cases i with
    | zero => cases answer with
      | byte => exact branchFalse test (appE (carI _ _) ok)
      | complete => exact branchFalse test fail
    | succ i => exact branchFalse test (ih (appE (cdrI _ _) ok) i)

private theorem bitsInject {xs ys : List Bool} (eqn : bitsNF xs = bitsNF ys) : xs = ys := by
  induction xs generalizing ys with
  | nil => cases ys with
    | nil => rfl
    | cons => cases eqn
  | cons x xs ih =>
    cases ys with
    | nil => cases eqn
    | cons y ys =>
      have fields : flagNF x = flagNF y ∧ bitsNF xs = bitsNF ys := by
        simpa [bitsNF,plainPair] using eqn
      have head : x = y := by cases x <;> cases y <;> first | rfl | cases fields.1
      simp [head,ih fields.2]

private theorem bytesInject (h : bitsNF (digits b) = bitsNF (digits k)) : b = k := by
  simpa only [digitValue] using congrArg (List.foldl accumulate 0) (bitsInject h)

private theorem finished (a b : Term) : Returns (.emit a []) b ↔ a = b := by
  constructor
  · rintro ⟨k,h⟩; cases k with
    | zero => cases h
    | succ => simpa [run,tick] using h
  · rintro rfl; exact ⟨1,rfl⟩

private theorem expectedLambda (a : Answer) : ¬notLambda (expected a) := by
  cases a with
  | complete => exact id
  | byte b =>
    change ¬notLambda (byteValue b)
    rw [byteNormal]
    cases digits b <;> exact id

private theorem refused (bad : rejected c) (repr : Represents c actual) (a : Answer) :
    ¬Returns (.seek 0 actual [] []) (expected a) := by
  obtain ⟨_,_,w⟩ := bad
  exact fun h => expectedLambda a (neutralResult w repr h)

private theorem queryAdequate (t : Cut) (i : Nat) (a : Answer) (q : querySpec t i a c)
    (repr : Represents c actual) :
    answerAt t i = some a ↔ Returns (.seek 0 actual [] []) (expected a) := by
  induction t generalizing i with
  | pending =>
    cases i <;> cases a <;> exact ⟨(by intro h; cases h),fun h => False.elim (refused q repr _ h)⟩
  | eof =>
    cases i with
    | zero =>
      cases a with
      | byte => exact ⟨(by intro h; cases h),fun h => False.elim (refused q repr _ h)⟩
      | complete =>
        exact ⟨fun _ => ((flagReads (b := true) q repr 0 [] _).mpr ⟨1,rfl⟩),fun _ => rfl⟩
    | succ => exact ⟨(by intro h; cases h),fun h => False.elim (refused q repr _ h)⟩
  | cell b tail ih =>
    cases i with
    | succ i => exact ih i q
    | zero =>
      cases a with
      | complete => exact ⟨(by intro h; cases h),fun h => False.elim (refused q repr _ h)⟩
      | byte k =>
        change _ ↔ Returns _ (byteValue k)
        rw [byteNormal, bitsRead (digits b) q repr 0 [] _, finished]
        exact ⟨fun h => by cases h; rfl, fun h => by cases bytesInject h; rfl⟩

private theorem initialEnv : Env [.tag .need,.tag .nil] (fun i => .atom (.free i)) := by
  intro i c found
  cases i with
  | zero => cases found; exact .tag rfl
  | succ i =>
    cases i with
    | zero => cases found; exact .tag rfl
    | succ => cases found

theorem normalizerCorrect {f : Cut → Cut}
    (compiled : ∀ t e, (stream false t ⟹ stream false (f t)) (.code program e)) :
    StreamCorrect f program := by
  intro input index answer
  let env : List C := [.tag .need,.tag .nil]
  have arg : stream false input (.code (inputTerm input) env) := by
    rw [inputDepth]; exact literalInput input (by rfl)
  have state := appE (compiled input env) arg
  have q := classify state (by rfl) index answer
  have eqn := queryAdequate (f input) index answer q (Represents.code initialEnv)
  simpa [observesWithin,Returns,initial] using eqn

theorem pCorrect : StreamCorrect (DelayedStream.mapCut cr) (compileEntry sourceP) :=
  normalizerCorrect (fun t _ => pResidual t)

theorem qCorrect : StreamCorrect (DelayedStream.throughCut lf) (compileEntry sourceQ) :=
  normalizerCorrect (fun t _ => qResidual t)

theorem record0Correct : StreamCorrect (DelayedStream.throughCut (· == 0)) (compileEntry sourceRecord0) :=
  normalizerCorrect (fun t _ => compiledI t _ (fun _ => sourceRecord0I t))

theorem linkedCorrect : StreamCorrect (DelayedStream.denote DelayedStream.firstLine) linked :=
  normalizerCorrect (fun t _ => linkedResidual t)

end Residual.Normalizer

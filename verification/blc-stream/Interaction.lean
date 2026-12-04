import Link
import Stream

namespace StreamLink
open Verificatum.Lazy

-- Terminal tags belong to the observer. A program sees only ordinary lambda
-- encodings. The free end of an open input prefix is a demand for more input.
inductive Tag where | need | cell | nil | zero | one
deriving DecidableEq, Repr
inductive C where
  | code (t : Term) (env : List C)
  | tag (k : Tag)
inductive HeadValue where
  | fn (body : Term) (env : List C)
  | neutral (tag : Tag) (args : List C)

-- Finite weak-head derivations over lexical closures. Arguments enter the
-- environment unevaluated. Proofs of identical subjudgments can be shared.
inductive Wh : C → HeadValue → Prop where
  | tag : Wh (.tag k) (.neutral k [])
  | lam : Wh (.code (.lam b) e) (.fn b e)
  | var : e[i]? = some c → Wh c v → Wh (.code (.var i) e) v
  | appFn : Wh (.code f e) (.fn b d) → Wh (.code b (.code a e :: d)) v →
      Wh (.code (.app f a) e) v
  | appNeutral : Wh (.code f e) (.neutral k xs) →
      Wh (.code (.app f a) e) (.neutral k (xs ++ [.code a e]))

theorem Wh.unique (h : Wh c v) (other : Wh c w) : v = w := by
  induction h generalizing w with
  | tag | lam => cases other; rfl
  | var found _ ih =>
    cases other with | var found' h' => rw [found] at found'; cases found'; exact ih h'
  | appFn _ _ ihf ihb =>
    cases other with
    | appFn hf hb => cases ihf hf; exact ihb hb
    | appNeutral hf => cases ihf hf
  | appNeutral _ ih =>
    cases other with
    | appFn hf _ => cases ih hf
    | appNeutral hf => cases ih hf; rfl

inductive Spine : HeadValue → List C → HeadValue → Prop where
  | nil : Spine v [] v
  | fn : Wh (.code b (a::e)) v → Spine v xs w → Spine (.fn b e) (a::xs) w
  | neutral : Spine (.neutral k (ys ++ [a])) xs w → Spine (.neutral k ys) (a::xs) w

theorem Spine.unique (h : Spine v args w) (other : Spine v args w') : w = w' := by
  induction h generalizing w' with
  | nil => cases other; rfl
  | fn h _ ih => cases other with | fn h' s => cases h.unique h'; exact ih s
  | neutral _ ih => cases other with | neutral s => exact ih s

structure Look (c : C) (args : List C) (k : Tag) (fields : List C) : Prop where
  proof : ∃ v, Wh c v ∧ Spine v args (.neutral k fields)

theorem Look.unique (h : Look c args k fs) (other : Look c args k' fs') : k = k' ∧ fs = fs' := by
  obtain ⟨v,hv,hs⟩ := h.proof
  obtain ⟨w,hw,ht⟩ := other.proof
  cases hv.unique hw; cases hs.unique ht; exact ⟨rfl,rfl⟩

-- A finer observer can retain each machine transition. The client below
-- discards this tape; it does not identify reductions with I/O events.
inductive Control where | eval (c : C) | returned (v : HeadValue)
inductive Tick : Control × List C → Control × List C → Prop where
  | tag : Tick (.eval (.tag k),xs) (.returned (.neutral k []),xs)
  | lam : Tick (.eval (.code (.lam b) e),xs) (.returned (.fn b e),xs)
  | lookup : e[i]? = some c → Tick (.eval (.code (.var i) e),xs) (.eval c,xs)
  | push : Tick (.eval (.code (.app f a) e),xs) (.eval (.code f e),.code a e :: xs)
  | beta : Tick (.returned (.fn b e),a::xs) (.eval (.code b (a::e)),xs)
  | argument : Tick (.returned (.neutral k ys),a::xs) (.returned (.neutral k (ys++[a])),xs)

inductive Steps : Control × List C → Control × List C → Prop where
  | refl : Steps s s
  | cons : Tick s t → Steps t u → Steps s u

theorem Steps.trans (h : Steps s t) (k : Steps t u) : Steps s u := by
  induction h with
  | refl => exact k
  | cons edge _ ih => exact .cons edge (ih k)

theorem Wh.ticks (h : Wh c v) (args : List C) : Steps (.eval c,args) (.returned v,args) := by
  induction h generalizing args with
  | tag => exact .cons .tag .refl
  | lam => exact .cons .lam .refl
  | var eqn _ ih => exact .cons (.lookup eqn) (ih args)
  | appFn _ _ ihF ihB => exact .cons .push ((ihF _).trans (.cons .beta (ihB args)))
  | appNeutral _ ih => exact .cons .push ((ih _).trans (.cons .argument .refl))

theorem Spine.ticks (h : Spine v args w) : Steps (.returned v,args) (.returned w,[]) := by
  induction h with
  | nil => exact .refl
  | fn hv _ ih => exact .cons .beta ((hv.ticks _).trans ih)
  | neutral _ ih => exact .cons .argument ih

theorem Look.ticks (h : Look c args k fs) : Steps (.eval c,args) (.returned (.neutral k fs),[]) := by
  obtain ⟨_,value,spine⟩ := h.proof
  exact (value.ticks _).trans spine.ticks

def yes := C.code (.lam (.lam (.var 1))) []
def no := C.code (.lam (.lam (.var 0))) []
def pair (h t : C) := C.code (.lam (.app (.app (.var 0) (.var 1)) (.var 2))) [h,t]
def wireByte (b : UInt8) : C :=
  (Verificatum.Link.byteBits b).foldr (fun bit tail => pair (if bit == '0' then yes else no) tail) no
def inputList (bs : List UInt8) (eof : Bool) : C :=
  bs.foldr (fun b tail => pair (wireByte b) tail) (if eof then no else .tag .need)

-- Apply list to (λh t unused. cell h t) and nil.
def cellHandler := C.code (.lam (.lam (.lam (.app (.app (.var 3) (.var 2)) (.var 1))))) [.tag .cell]
abbrev listArgs := [cellHandler,C.tag .nil]
abbrev bitArgs := [C.tag .zero,C.tag .one]
inductive Reply where | read | write (b : UInt8) | done | invalid
deriving DecidableEq, Repr

-- A well-formed emitted octet has eight Church booleans and a nil terminator.
inductive Octet : Nat → UInt8 → C → Reply → Prop where
  | waitList : Look c listArgs .need xs → Octet n a c .read
  | waitBit : Look c listArgs .cell [h,t] → Look h bitArgs .need xs → Octet (n+1) a c .read
  | nil : Look c listArgs .nil [] → Octet 0 a c (.write a)
  | zero : Look c listArgs .cell [h,t] → Look h bitArgs .zero [] →
      Octet n (a*2) t b → Octet (n+1) a c b
  | one : Look c listArgs .cell [h,t] → Look h bitArgs .one [] →
      Octet n (a*2+1) t b → Octet (n+1) a c b

theorem Octet.unique (h : Octet n a c b) (other : Octet n a c b') : b = b' := by
  induction h generalizing b' with
  | nil hc => cases other with
    | nil _ => rfl
    | waitList hc' => cases (hc.unique hc').1
  | waitList hc =>
    cases other with
    | waitList hc' | nil hc' | waitBit hc' _ | zero hc' _ _ | one hc' _ _ =>
      cases (hc.unique hc').1 <;> rfl
  | waitBit hc hh =>
    cases other with
    | waitList hc' => cases (hc.unique hc').1
    | waitBit _ _ => rfl
    | zero hc' hh' _ | one hc' hh' _ =>
      cases (hc.unique hc').2; cases (hh.unique hh').1
  | zero hc hh _ ih | one hc hh _ ih =>
    cases other with
    | waitList hc' => cases (hc.unique hc').1
    | waitBit hc' hh' => cases (hc.unique hc').2; cases (hh.unique hh').1
    | zero hc' hh' ht | one hc' hh' ht =>
      cases (hc.unique hc').2; cases (hh.unique hh').1 <;> exact ih ht

inductive Next : Nat → C → Reply → Prop where
  | demand : Look c listArgs .need xs → Next i c .read
  | stop : Look c listArgs .nil [] → Next i c .done
  | emit : Look c listArgs .cell [h,t] → Octet 8 0 h r → Next 0 c r
  | skip : Look c listArgs .cell [h,t] → Next i t r → Next (i+1) c r

theorem Next.unique (h : Next i c r) (other : Next i c r') : r = r' := by
  induction h generalizing r' with
  | demand hc | stop hc =>
    cases other with
    | demand hc' | stop hc' | emit hc' _ | skip hc' _ => cases (hc.unique hc').1 <;> rfl
  | emit hc byte =>
    cases other with
    | demand hc' | stop hc' => cases (hc.unique hc').1
    | emit hc' byte' => cases (hc.unique hc').2; exact byte.unique byte'
  | skip hc _ ih =>
    cases other with
    | demand hc' | stop hc' => cases (hc.unique hc').1
    | skip hc' tail => cases (hc.unique hc').2; exact ih tail

abbrev Probe := List UInt8 → Bool → Nat → Reply
def subject (t : Term) (bs : List UInt8) (eof : Bool) :=
  C.code (.app t (.var 0)) [inputList bs eof]

-- Partial certificates expose only proved responses. Any other query makes
-- the client run inconclusive (invalid), never a successful observation.
def Sound (t : Term) (probe : Probe) := ∀ bs eof i,
  probe bs eof i ≠ .invalid → Next i (subject t bs eof) (probe bs eof i)

structure Row (t : Term) where
  bytes : List UInt8
  eof : Bool
  index : Nat
  reply : Reply
  verified : Next index (subject t bytes eof) reply

def lookup : List (Row t) → Probe
  | [], _, _, _ => .invalid
  | r::rs, bs, eof, i =>
    if (bs,eof,i) = (r.bytes,r.eof,r.index) then r.reply else lookup rs bs eof i

theorem lookup_sound (rows : List (Row t)) : Sound t (lookup rows) := by
  intro bs eof i
  induction rows with
  | nil => simp [lookup]
  | cons r rs ih =>
    simp only [lookup]
    split
    next eqn =>
      obtain ⟨rfl,h⟩ := Prod.mk.inj eqn
      obtain ⟨rfl,rfl⟩ := Prod.mk.inj h
      exact fun _ => r.verified
    next => exact ih

noncomputable def observation (t : Term) : Probe := fun bs eof i => by
  classical
  exact if h : ∃ r, Next i (subject t bs eof) r then h.choose else .invalid

def Extends (p q : Probe) := ∀ bs eof i, p bs eof i ≠ .invalid → q bs eof i = p bs eof i

theorem agrees_with_observation (h : Sound t p) : Extends p (observation t) := by
  intro bs eof i valid
  have deriv := h bs eof i valid
  have ex : ∃ r, Next i (subject t bs eof) r := ⟨_,deriv⟩
  classical
  simp only [observation,dite_eq_left ex]
  exact ex.choose_spec.unique deriv

def observeCut : Nat → DelayedStream.Cut → Reply
  | _, .pending => .read
  | _, .eof => .done
  | 0, .cell b _ => .write b
  | i+1, .cell _ tail => observeCut i tail

def source (f : UInt8 → UInt8) (stop : UInt8 → Bool) : Probe := fun bs eof i =>
  observeCut i (DelayedStream.denote (.seq (.map f) (.through stop))
    (bs.foldr DelayedStream.Cut.cell (if eof then .eof else .pending)))

def strict (s : Probe) : Probe := fun bs eof i => if eof then s bs true i else .read

theorem equal_on_all_closed_inputs (s : Probe) (bs : List UInt8) (i : Nat) :
    strict s bs true i = s bs true i := rfl

def cr (b : UInt8) := if b == 13 then 10 else b
def lf (b : UInt8) := b == 10

inductive Internal where | transfer (b : UInt8) | upstreamDone | cancel
deriving DecidableEq, Repr
inductive Action (σ : Type) where
  | read (resume : Option UInt8 → σ)
  | write (b : UInt8) (next : σ)
  | tau (why : Internal) (next : σ)
  | done (afterExit : List Internal)
-- 'none' from a step function is model failure (including insufficient WHNF fuel).
structure Port where
  input : List UInt8 := []
  eof : Bool := false
  index : Nat := 0
deriving Inhabited

def accept (p : Port) : Option UInt8 → Port
  | none => {p with eof := true}
  | some b => {p with input := p.input ++ [b]}

def single (s : Probe) (p : Port) : Option (Action Port) :=
  match s p.input p.eof p.index with
  | .read => if p.eof then none else some (.read (accept p))
  | .write b => some (.write b {p with index := p.index+1})
  | .done => some (.done [])
  | .invalid => none

structure Pipe where
  upstream : Port := {}
  downstream : Port := {}
deriving Inhabited

-- Demand-driven schedule with a private channel. At downstream completion the
-- producer's EOF status is still available. Cleanup is a subsequent operation.
def separated (p q : Probe) (s : Pipe) : Option (Action Pipe) :=
  match q s.downstream.input s.downstream.eof s.downstream.index with
  | .write b => some (.write b {s with downstream.index := s.downstream.index+1})
  | .done => some (.done (if s.downstream.eof then [] else [.cancel]))
  | .invalid => none
  | .read =>
    if s.downstream.eof then none else
    match p s.upstream.input s.upstream.eof s.upstream.index with
    | .read => if s.upstream.eof then none else
        some (.read fun b => {s with upstream := accept s.upstream b})
    | .write b => some (.tau (.transfer b)
        {s with upstream.index := s.upstream.index+1, downstream := accept s.downstream (some b)})
    | .done => some (.tau .upstreamDone {s with downstream := accept s.downstream none})
    | .invalid => none

inductive Event where | input (b : Option UInt8) | output (b : UInt8) | finish
deriving DecidableEq, Repr
inductive Raw where | external (e : Event) | internal (e : Internal)
deriving DecidableEq, Repr

-- The client prescribes its next enabled action only. A read while it is
-- waiting for output is blocked. EOF must itself be supplied by the client.
inductive Outcome where | success | blocked | mismatch | exhausted
deriving DecidableEq, Repr
def interact (stepper : σ → Option (Action σ)) :
    Nat → σ → List Event → List Raw × Outcome
  | 0, _, _ => ([], .exhausted)
  | n+1, s, script =>
    let more := fun (e : Raw) (s' : σ) (rest : List Event) =>
      let (tail,o) := interact stepper n s' rest
      (e::tail,o)
    match stepper s, script with
    | some (.tau why next), rest => more (.internal why) next rest
    | some (.read k), .input b :: rest => more (.external (.input b)) (k b) rest
    | some (.read _), _ => ([],.blocked)
    | some (.write b next), .output wanted :: rest =>
      if b == wanted then more (.external (.output b)) next rest else ([],.mismatch)
    | some (.done later), [.finish] => (.external .finish :: later.map Raw.internal,.success)
    | none, _ => ([],.exhausted)
    | _, _ => ([],.mismatch)

def Preserves (a b : σ → Option (Action σ)) := ∀ s action,
  a s = some action → b s = some action

theorem single_extends (h : Extends p p') : Preserves (single p) (single p') := by
  intro s act ok
  cases e : p s.input s.eof s.index with
  | invalid => simp [single,e] at ok
  | read | write | done =>
    have eqn := h s.input s.eof s.index (by rw [e]; simp)
    simpa only [single,eqn] using ok

theorem separated_extends (hp : Extends p p') (hq : Extends q q') :
    Preserves (separated p q) (separated p' q') := by
  intro s act ok
  cases e : q s.downstream.input s.downstream.eof s.downstream.index with
  | invalid => simp [separated,e] at ok
  | write | done =>
    have eqn := hq _ _ _ (by rw [e]; simp)
    simpa only [separated,eqn,e] using ok
  | read =>
    have eqn := hq _ _ _ (by rw [e]; simp)
    cases u : p s.upstream.input s.upstream.eof s.upstream.index with
    | invalid => simp [separated,e,u] at ok
    | write | done | read =>
      have up := hp _ _ _ (by rw [u]; simp)
      simpa only [separated,eqn,e,up,u] using ok

theorem replay_extends (h : Preserves a b) (ok : (interact a n s script).2 ≠ .exhausted) :
    interact b n s script = interact a n s script := by
  induction n generalizing s script with
  | zero => rfl
  | succ n ih =>
    cases e : a s with
    | none => simp [interact,e] at ok
    | some act =>
      have actual := h s act e
      cases act <;> cases script <;> simp only [interact,e,actual] at ok ⊢
      all_goals first | rfl | (split at * <;> first | rfl | simp [ih _ _ ok]) |
        (rename_i head tail; cases head <;> simp_all)
      case write.cons.output => split <;> simp_all
      case done.cons.finish => cases tail <;> rfl

def project (r : List Raw × Outcome) : List Event × Outcome :=
  (r.1.filterMap (fun | .external e => some e | .internal _ => none),r.2)

def client : List Event :=
  [.input (some 97),.output 97,.input (some 0),.output 0,.input (some 255),
   .output 255,.input (some 13),.output 10,.finish]

theorem source_client : project (interact (single (source cr lf)) 16 {} client) =
    (client,.success) := by decide

theorem strict_blocks : project (interact (single (strict (source cr lf))) 16 {} client) =
    ([.input (some 97)],.blocked) := by decide

theorem completed_outputs_insufficient :
    (∀ bs i, strict (source cr lf) bs true i = source cr lf bs true i) ∧
    project (interact (single (strict (source cr lf))) 16 {} client) ≠
      project (interact (single (source cr lf)) 16 {} client) := by
  exact ⟨equal_on_all_closed_inputs _, by rw [strict_blocks,source_client]; decide⟩

end StreamLink

import Interaction

namespace StreamStrict
open Verificatum.Lazy StreamLink

-- Use a fresh observer tag as a return port while measuring an initializer.
-- Neither source programs nor the input adapter can construct observer tags.
abbrev State := Control × List C
def port := C.tag .cell
def start (i k : C) : State := (.eval i,[k])

-- Stop before any observable port. Consequently a silent termination
-- certificate rules out hidden reads as well as divergence.
def Quiet : State → Prop
  | (.eval (.tag _),_) => False
  | _ => True
inductive Silent : Nat → State → State → Prop where
  | nil : Silent 0 s s
  | cons : Quiet s → Tick s t → Silent n t u → Silent (n+1) s u

def plug (k : C) : C → C
  | .tag .cell => k
  | .tag t => .tag t
  | .code t env => .code t (env.map (plug k))

def plugHead (k : C) : HeadValue → HeadValue
  | .fn b env => .fn b (env.map (plug k))
  | .neutral t xs => .neutral t (xs.map (plug k))
def plugState (k : C) : State → State
  | (.eval c,xs) => (.eval (plug k c),xs.map (plug k))
  | (.returned v,xs) => (.returned (plugHead k v),xs.map (plug k))

theorem plug_tick (h : Tick s t) (quiet : Quiet s) :
    Tick (plugState k s) (plugState k t) := by
  cases h with
  | tag => contradiction
  | lam => simp only [plugState,plug,plugHead]; exact .lam
  | lookup eqn => simp only [plugState,plug]; exact .lookup (by simp [List.getElem?_map,eqn])
  | push => simp only [plugState,plug,List.map_cons]; exact .push
  | beta => simp only [plugState,plug,plugHead,List.map_cons]; exact .beta
  | argument => simpa [plugState,plugHead] using Tick.argument (k := _) (ys := _) (a := _) (xs := _)

theorem plug_quiet (h : Quiet s) : Quiet (plugState k s) := by
  obtain ⟨ctrl,args⟩ := s
  cases ctrl with
  | returned v => trivial
  | eval c => cases c with
    | code => simp [Quiet,plugState,plug]
    | tag => contradiction

theorem plug_silent (h : Silent n s t) (k : C) :
    Silent n (plugState k s) (plugState k t) := by
  induction h with
  | nil => exact .nil
  | cons quiet step _ ih => exact .cons (plug_quiet quiet) (plug_tick step quiet) ih

-- Target contracts for an initializer measured under an inert return port.
-- Substitution installs the actual continuation without losing earlier work.
def Returns (i value : C) (n : Nat) := Silent n (start i port) (.eval port,[value])
def Demands (i : C) (args : List C) (n : Nat) :=
  Silent n (start i port) (.eval (.tag .need),args)
def Diverges (s : State) := ∀ n, ∃ t, Silent n s t

theorem eager_return (h : Returns i v n) (k : C) :
    Silent n (start (plug k i) k) (.eval k,[plug k v]) := by
  simpa [start,plugState,port,plug] using plug_silent h k

theorem eager_demand (h : Demands i args n) (k : C) :
    Silent n (start (plug k i) k) (.eval (.tag .need),args.map (plug k)) := by
  simpa [start,plugState,port,plug] using plug_silent h k

theorem eager_divergence (h : Diverges (start i port)) (k : C) :
    Diverges (start (plug k i) k) := by
  intro n
  obtain ⟨t,ht⟩ := h n
  exact ⟨_,by simpa [start,plugState,port,plug] using plug_silent ht k⟩

theorem Silent.trans (first : Silent n s t) (rest : Silent m t u) :
    Silent (n+m) s u := by
  induction first with
  | nil => simpa using rest
  | cons q edge _ ih => simpa [Nat.succ_add] using Silent.cons q edge (ih rest)

theorem tick_unique (a : Tick s t) (b : Tick s u) : t = u := by
  cases a <;> cases b <;> simp_all

-- Observe the first port or terminal state, hiding a finite number of silent
-- transitions. Keeping this state retains its subsequent continuation as well.
def Exposes (s u : State) := (∃ n, Silent n s u) ∧ (∀ v, Quiet u → ¬ Tick u v)

theorem silent_prefix_iff (path : Silent n s t) : Exposes s u ↔ Exposes t u := by
  induction path with
  | nil => rfl
  | cons q edge _ ih =>
    constructor
    · rintro ⟨⟨m,h⟩,stop⟩
      cases h with
      | nil => exact False.elim (stop _ q edge)
      | cons _ edge' rest =>
        cases tick_unique edge edge'
        exact ih.mp ⟨⟨_,rest⟩,stop⟩
    · intro h
      obtain ⟨⟨_,rest⟩,stop⟩ := ih.mpr h
      exact ⟨⟨_,.cons q edge rest⟩,stop⟩

-- For an unused binding, this continuation retrieves only the saved body.
def discard (body : C) := C.code (.lam (.var 1)) [body]
theorem erase_total_silent (total : Returns i v n) (body : C) :
    Silent (n+3) (start (plug (discard body) i) (discard body)) (.eval body,[]) :=
  (eager_return total (discard body)).trans
    (.cons trivial .lam (.cons trivial .beta (.cons trivial (.lookup rfl) .nil)))

theorem erase_observation_iff (total : Returns i v n) (body : C) (u : State) :
    Exposes (start (plug (discard body) i) (discard body)) u ↔ Exposes (.eval body,[]) u :=
  silent_prefix_iff (erase_total_silent total body)

-- Creating an explicit delay returns the promise to its continuation. The
-- body can be arbitrary, including a diverging or input-demanding term.
theorem delay_creation (body : Term) (env : List C) (k : C) :
    Silent 2 (.eval (.code (.app (.var 0) (.lam body)) (k::env)),[])
             (.eval k,[.code (.lam body) (k::env)]) :=
  .cons trivial .push (.cons trivial (.lookup rfl) .nil)

-- Left-spine beta contraction. No reduction under a lambda. A witnessed
-- nonempty syntactic cycle proves nontermination independently of any cap.
def headStep : Term → Option Term
  | .app (.lam b) x => some (beta b x)
  | .app f x => (headStep f).map (fun g => .app g x)
  | _ => none

def advance : Nat → Term → Option Term
  | 0,t => some t
  | n+1,t => (headStep t).bind (advance n)

theorem advance_add (m n : Nat) (t : Term) :
    advance (m+n) t = (advance m t).bind (advance n) := by
  induction m generalizing t with
  | zero => simp [advance]
  | succ m ih =>
    simp only [Nat.succ_add,advance]
    cases h : headStep t <;> simp [ih]

theorem cycle_diverges (pre : advance m t = some u)
    (cycle : advance (k+1) u = some u) :
    ∀ fuel, ∃ v, advance fuel t = some v := by
  have repeatCycle (j : Nat) : advance (j*(k+1)) u = some u := by
    induction j with
    | zero => simp [advance]
    | succ j ih => simp [Nat.succ_mul,advance_add,ih,cycle]
  intro fuel
  have big : advance (m + fuel*(k+1)) t = some u := by
    rw [advance_add,pre]; exact repeatCycle fuel
  have le : fuel ≤ m + fuel*(k+1) := by rw [Nat.mul_succ]; omega
  have split : m + fuel*(k+1) = fuel + (m + fuel*(k+1) - fuel) := by omega
  rw [split,advance_add] at big
  cases h : advance fuel t with
  | none => simp [h] at big
  | some v => exact ⟨v,rfl⟩

def Forwards (a b : C) := ∀ v, Wh a v → Wh b v

theorem forward_look (f : Forwards a b) (h : Look a args k fields) : Look b args k fields := by
  obtain ⟨v,head,spine⟩ := h.proof
  exact ⟨v,f v head,spine⟩

theorem forward_octet (f : Forwards a b) (h : Octet n acc a reply) : Octet n acc b reply := by
  cases h with
  | waitList l => exact .waitList (forward_look f l)
  | waitBit l bit => exact .waitBit (forward_look f l) bit
  | nil l => exact .nil (forward_look f l)
  | zero l bit tail => exact .zero (forward_look f l) bit tail
  | one l bit tail => exact .one (forward_look f l) bit tail

def foldByte (bits : List Char) (acc : UInt8) :=
  bits.foldl (fun a bit => if bit == '0' then a*2 else a*2+1) acc

-- Decide only the eight-bit arithmetic identity. Lambda observations of a
-- list of bits are established separately by structural induction.
theorem fold_byte_all : ∀ b : Fin 256, foldByte (Verificatum.Link.byteBits b.val.toUInt8) 0 = b.val.toUInt8 := by
  set_option maxRecDepth 6000 in decide

theorem fold_byte (b : UInt8) : foldByte (Verificatum.Link.byteBits b) 0 = b := by
  simpa using fold_byte_all ⟨b.toNat, b.toNat_lt⟩

-- Source evaluation after name resolution. In a recursive function body index
-- zero is the argument and index one is the function. Values and continuations
-- here are source objects, independent of the BLC observer and closure machine.
namespace Source
open DelayedStream
inductive Prim where | cons | car | cdr | isNil | byteEq | force
inductive Expr where
  | var (i : Nat)
  | lam (body : Expr)
  | recFn (body : Expr)
  | app (f x : Expr)
  | bind (x body : Expr)
  | branch (c t f : Expr)
  | delay (body : Expr)
  | byte (b : UInt8)
  | nil
  | prim (p : Prim)
inductive Val where
  | byte (b : UInt8)
  | bool (b : Bool)
  | nil
  | pair (a b : Val)
  | fn (recurs : Bool) (body : Expr) (env : List Val)
  | promise (body : Expr) (env : List Val)
  | tail (cut : Cut)
  | prim (p : Prim)
  | consHead (head : Val)
  | compare (a : UInt8)
inductive Frame where
  | argument (x : Expr) (env : List Val)
  | call (f : Val)
  | bind (body : Expr) (env : List Val)
  | branch (t f : Expr) (env : List Val)
inductive Focus where
  | eval (e : Expr) (env : List Val)
  | ret (v : Val)
  | pull (cut : Cut)
abbrev Config := Focus × List Frame
inductive Action where
  | internal (next : Config)
  | received (byte : Option UInt8) (next : Config)
  | request
  | finish (v : Val)
  | fault

def invoke (f x : Val) (ks : List Frame) : Action := match f, x with
  | .fn false body env, a => .internal (.eval body (a::env),ks)
  | .fn true body env, a => .internal (.eval body (a::f::env),ks)
  | .prim .cons, a => .internal (.ret (.consHead a),ks)
  | .consHead a, b => .internal (.ret (.pair a b),ks)
  | .prim .car, .pair a _ => .internal (.ret a,ks)
  | .prim .cdr, .pair _ b => .internal (.ret b,ks)
  | .prim .isNil, .nil => .internal (.ret (.bool true),ks)
  | .prim .isNil, .pair _ _ => .internal (.ret (.bool false),ks)
  | .prim .byteEq, .byte a => .internal (.ret (.compare a),ks)
  | .compare a, .byte b => .internal (.ret (.bool (a == b)),ks)
  | .prim .force, .promise body env => .internal (.eval body env,ks)
  | .prim .force, .tail cut => .internal (.pull cut,ks)
  | _, _ => .fault

def step : Config → Action
  | (.eval e env,ks) => match e with
    | .var i => match env[i]? with
      | some v => .internal (.ret v,ks)
      | none => .fault
    | .lam b => .internal (.ret (.fn false b env),ks)
    | .recFn b => .internal (.ret (.fn true b env),ks)
    | .app f x => .internal (.eval f env,.argument x env::ks)
    | .bind x b => .internal (.eval x env,.bind b env::ks)
    | .branch c t f => .internal (.eval c env,.branch t f env::ks)
    | .delay b => .internal (.ret (.promise b env),ks)
    | .byte b => .internal (.ret (.byte b),ks)
    | .nil => .internal (.ret .nil,ks)
    | .prim p => .internal (.ret (.prim p),ks)
  | (.pull .pending,_) => .request
  | (.pull .eof,ks) => .received none (.ret .nil,ks)
  | (.pull (.cell b t),ks) => .received (some b) (.ret (.pair (.byte b) (.tail t)),ks)
  | (.ret v,[]) => .finish v
  | (.ret v,.argument x env::ks) => .internal (.eval x env,.call v::ks)
  | (.ret v,.call f::ks) => invoke f v ks
  | (.ret v,.bind body env::ks) => .internal (.eval body (v::env),ks)
  | (.ret (.bool b),.branch t f env::ks) => .internal (.eval (if b then t else f) env,ks)
  | (.ret _,.branch .. :: _) => .fault

-- Output cells are observed one at a time. After writing the head, the
-- observer forces the saved tail only if the client asks for more output.
inductive WireStep where
  | internal (d : Config)
  | received (b : Option UInt8) (d : Config)
  | request
  | write (b : UInt8) (d : Config)
  | done
  | fault

def wireStep (c : Config) : WireStep := match step c with
  | .internal d => .internal d
  | .received b d => .received b d
  | .request => .request
  | .finish .nil => .done
  | .finish (.pair (.byte b) t) => .write b (.ret t,[.call (.prim .force)])
  | _ => .fault

def observeAt : Nat → Nat → Config → Option Reply
  | 0,_,_ => none
  | n+1,i,c => match wireStep c with
    | .internal d | .received _ d => observeAt n i d
    | .request => some .read
    | .write b d => match i with
      | 0 => some (.write b)
      | j+1 => observeAt n j d
    | .done => some .done
    | .fault => some .invalid

abbrev observe (n : Nat) := observeAt n 0

theorem bind_enters_initializer (x body : Expr) (env : List Val) (ks : List Frame) :
    step (.eval (.bind x body) env,ks) = .internal (.eval x env,.bind body env::ks) := rfl
theorem delay_does_not_enter (body : Expr) (env : List Val) (ks : List Frame) :
    step (.eval (.delay body) env,ks) = .internal (.ret (.promise body env),ks) := rfl

-- Inline the three small core.streams operations in the strict-let fixture.
-- A source input cell has already been received when its entry is called.
def probeBody : Expr :=
  .branch (.app (.prim .isNil) (.var 0)) .nil
    (.bind (.app (.prim .force) (.app (.prim .cdr) (.var 0)))
      (.app (.app (.prim .cons) (.app (.prim .car) (.var 1))) (.delay .nil)))
def singletonProbe (b : UInt8) (rest : Cut) : Config :=
  (.eval probeBody [.pair (.byte b) (.tail rest)],[])

theorem source_demand (b : UInt8) : observe 64 (singletonProbe b .pending) = some .read := rfl
theorem source_eof (b : UInt8) : observe 64 (singletonProbe b .eof) = some (.write b) := rfl
theorem source_another_byte (b c : UInt8) (t : Cut) :
    observe 64 (singletonProbe b (.cell c t)) = some (.write b) := rfl

def inputCut (bs : List UInt8) (eof : Bool) : Cut :=
  bs.foldr Cut.cell (if eof then .eof else .pending)
def entry (input : Cut) : Config := (.pull input,[.call (.fn false probeBody [])])

theorem entry_pending (i : Nat) : observeAt 64 i (entry .pending) = some .read := rfl
theorem entry_empty (i : Nat) : observeAt 64 i (entry .eof) = some .done := rfl
theorem entry_waits (b : UInt8) (i : Nat) : observeAt 64 i (entry (.cell b .pending)) = some .read := rfl
theorem entry_closed (b : UInt8) : observe 64 (entry (.cell b .eof)) = some (.write b) := rfl
theorem entry_resumes (b c : UInt8) (t : Cut) :
    observe 64 (entry (.cell b (.cell c t))) = some (.write b) := rfl

theorem closed_finishes (b : UInt8) (i : Nat) :
    observeAt 64 (i+1) (entry (.cell b .eof)) = some .done := rfl
theorem resumed_finishes (b c : UInt8) (t : Cut) (i : Nat) :
    observeAt 64 (i+1) (entry (.cell b (.cell c t))) = some .done := rfl

def selfCall : Expr := .app (.var 1) (.var 0)
def loopFn : Val := .fn true selfCall []
def loopStart : Config :=
  (.eval (.bind (.app (.var 0) (.var 1)) .nil) [loopFn,.nil],[])
def loopState : Config :=
  (.eval selfCall [.nil,loopFn],[.bind .nil [loopFn,.nil]])

-- Five ordinary source transitions reproduce this configuration exactly.
theorem loop_state_silent : (n : Nat) → observe n loopState = none
  | 0 | 1 | 2 | 3 | 4 => rfl
  | k+5 => loop_state_silent k

theorem loop_never_returns (n : Nat) : observe n loopStart = none := by
  match n with
  | 0 | 1 | 2 | 3 | 4 | 5 => rfl
  | k+6 => exact loop_state_silent k

theorem observe_more (h : observeAt n i c = some r) (m : Nat) :
    observeAt (n+m) i c = some r := by
  induction n generalizing i c with
  | zero => cases h
  | succ n ih =>
    rw [Nat.succ_add]
    simp only [observeAt] at h ⊢
    cases e : wireStep c <;> simp only [e] at h ⊢
    case write => cases i <;> first | exact h | exact ih h
    all_goals first | exact ih h | exact h

theorem observe_unique (h : observeAt n i c = some r) (h' : observeAt m i c = some s) : r = s := by
  have a := observe_more h m
  have b := observe_more h' n
  rw [Nat.add_comm m n,a] at b
  exact Option.some.inj b

end Source

def CorrespondsAt (source : Source.Config) (target : C) (index : Nat := 0) :=
  ∀ r, (∃ n, Source.observeAt n index source = some r) ↔ Next index target r

theorem sameReply {source : Source.Config} (hs : Source.observeAt fuel i source = some r)
    (ht : Next i target r) : CorrespondsAt source target i := by
  intro other
  constructor
  · rintro ⟨n,h⟩; cases Source.observe_unique hs h; exact ht
  · intro h; cases ht.unique h; exact ⟨_,hs⟩

-- Seven symbolic head/tail facts suffice for all inputs and output positions
-- of the strict-let probe. The artifact generator supplies these facts using
-- the actual BLC8 bytes and forwards an arbitrary well-formed octet.
structure ProbeLaws (t : Term) : Prop where
  pending : ∀ i, Next i (subject t [] false) .read
  empty : ∀ i, Next i (subject t [] true) .done
  waits : ∀ b i, Next i (subject t [b] false) .read
  closedByte : ∀ b, Next 0 (subject t [b] true) (.write b)
  closedDone : ∀ b i, Next (i+1) (subject t [b] true) .done
  resumedByte : ∀ b c rest eof, Next 0 (subject t (b::c::rest) eof) (.write b)
  resumedDone : ∀ b c rest eof i, Next (i+1) (subject t (b::c::rest) eof) .done

theorem probe_correct (laws : ProbeLaws t) (bs : List UInt8) (eof : Bool) (i : Nat) :
    CorrespondsAt (Source.entry (Source.inputCut bs eof)) (subject t bs eof) i := by
  match bs,eof,i with
  | [],false,j => exact sameReply (Source.entry_pending j) (laws.pending j)
  | [],true,j => exact sameReply (Source.entry_empty j) (laws.empty j)
  | [b],false,j => exact sameReply (Source.entry_waits b j) (laws.waits b j)
  | [b],true,0 =>
    exact sameReply (Source.entry_closed b) (laws.closedByte b)
  | [b],true,j+1 =>
    exact sameReply (Source.closed_finishes b j) (laws.closedDone b j)
  | b::c::rest,e,0 =>
    exact sameReply (Source.entry_resumes b c (Source.inputCut rest e))
      (laws.resumedByte b c rest e)
  | b::c::rest,e,j+1 =>
    exact sameReply (Source.resumed_finishes b c (Source.inputCut rest e) j)
      (laws.resumedDone b c rest e j)


end StreamStrict

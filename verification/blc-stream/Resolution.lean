import Core

namespace ModuleResolution
open StreamCore Verificatum.Lazy

inductive Binder where | lam | self deriving DecidableEq
inductive Literal where | empty | byte (b : UInt8) deriving DecidableEq
inductive Named where
  | ref (name : String)
  | lit (value : Literal)
  | bind (kind : Binder) (name : String) (body : Named)
  | app (f x : Named)
  | let1 (name : String) (value body : Named)
  | branch (c a b : Named)
  | delay (body : Named)
  | opaque
  deriving DecidableEq

def free (x : String) : Named → Bool
  | .ref y => x == y
  | .bind _ y b => x != y && free x b
  | .app f a => free x f || free x a
  | .let1 y v b => free x v || (x != y && free x b)
  | .branch c a b => free x c || free x a || free x b
  | .delay b => free x b
  | _ => false

/-- Header parameters are curried before testing whether a self binder is needed. -/
def function (name : String) (args : List String) (body : Named) : Named :=
  let b := args.foldr (.bind .lam) body
  if free name b then .bind .self name b else b

structure Unit where
  name : String
  imports : List String
  exports : List String
  defs : List (String × Named)
abbrev World := List Unit

/-- Modules arrive in dependency order. Even unused imports must exist. -/
def wellFormed (seen : List String) : World → Bool
  | [] => true
  | u :: us =>
    let names := u.defs.map Prod.fst
    !seen.contains u.name && decide names.Nodup && u.imports.all seen.contains &&
      u.exports.all names.contains && wellFormed (u.name :: seen) us

def findUnit (w : World) (m : String) := w.find? (·.name == m)
def bodyAt (w : World) (m x : String) : Option Named := do
  let u ← findUnit w m
  u.defs.lookup x

inductive Prim where | pair | car | cdr | isNil | eq | force deriving DecidableEq
def builtin : String → Option Prim
  | "cons" => some .pair | "car" => some .car | "cdr" => some .cdr
  | "null?" => some .isNil | "=" => some .eq | "force" => some .force | _ => none

inductive Origin where
  | localVar (slot : Nat)
  | decl (owner : String)
  | prim (p : Prim)
  deriving DecidableEq

def slot (x : String) : List String → Option Nat
  | [] => none
  | y :: ys => if x = y then some 0 else (slot x ys).map Nat.succ

theorem nearest (x : String) (xs : List String) : slot x (x :: xs) = some 0 := by simp [slot]

theorem slotBound (h : slot x xs = some i) : i < xs.length := by
  induction xs generalizing i with
  | nil => simp [slot] at h
  | cons y ys ih =>
    simp only [slot] at h
    split at h
    · cases h; simp
    · cases e : slot x ys with
      | none => simp [e] at h
      | some n => simp [e] at h; subst i; exact Nat.succ_lt_succ (ih e)

def origin (w : World) (owner : String) (ctx : List String) (x : String) : Option Origin := do
  if let some i := slot x ctx then return .localVar i
  let u ← findUnit w owner
  if (u.defs.lookup x).isSome then return .decl owner
  let providers := u.imports.eraseDups.filter fun m =>
    ((findUnit w m).map (fun v => v.exports.contains x)).getD false
  match providers with
  | [m] => return .decl m
  | [] => return .prim (← builtin x)
  | _ => none

inductive Atom where | lit (v : Literal) | prim (p : Prim) deriving DecidableEq
def Atom.code : Atom → Term
  | .lit .empty => Code.no | .lit (.byte b) => Code.byte b
  | .prim .pair => Code.pair | .prim .car => Code.car | .prim .cdr => Code.cdr
  | .prim .isNil => Code.isNil | .prim .eq => Code.byteEq | .prim .force => Code.force

inductive Graph where
  | var (i : Nat)
  | global (owner name : String) (body : Graph)
  | atom (a : Atom)
  | bind (kind : Binder) (b : Graph)
  | app (f x : Graph)
  | let1 (v b : Graph)
  | branch (c a b : Graph)
  | delay (b : Graph)
  deriving DecidableEq

/-- Global edges of the elaborated graph. Self calls and parameters are lexical edges. -/
def Graph.globals : Graph → List (String × String)
  | .var _ | .atom _ => []
  | .global m x b => (m,x) :: b.globals
  | .bind _ b | .delay b => b.globals
  | .app f a | .let1 f a => f.globals ++ a.globals
  | .branch c a b => c.globals ++ a.globals ++ b.globals

/-- Declarative certificate. A global edge restarts with its provider's
namespace and empty lexical environment, including under a caller's binders. -/
inductive Binds (w : World) : String → List String → Named → Graph → Prop where
  | localVar : slot x ctx = some i → Binds w m ctx (.ref x) (.var i)
  | global : origin w m ctx x = some (.decl owner) → bodyAt w owner x = some body →
      Binds w owner [] body g → Binds w m ctx (.ref x) (.global owner x g)
  | prim : origin w m ctx x = some (.prim p) → Verificatum.Link.inScope 0 (Atom.prim p).code →
      Binds w m ctx (.ref x) (.atom (.prim p))
  | lit : Verificatum.Link.inScope 0 (Atom.lit v).code → Binds w m ctx (.lit v) (.atom (.lit v))
  | bind : Binds w m (x :: ctx) body g → Binds w m ctx (.bind k x body) (.bind k g)
  | app : Binds w m ctx f g → Binds w m ctx a h → Binds w m ctx (.app f a) (.app g h)
  | let1 : Binds w m ctx v a → Binds w m (x :: ctx) b h → Binds w m ctx (.let1 x v b) (.let1 a h)
  | branch : Binds w m ctx c u → Binds w m ctx a v → Binds w m ctx b t →
      Binds w m ctx (.branch c a b) (.branch u v t)
  | delay : Binds w m ctx b g → Binds w m ctx (.delay b) (.delay g)

/-- Search depth bounds unfolding; every successful answer carries a derivation. -/
def resolve (w : World) (fuel : Nat) (m : String) (ctx : List String) (src : Named) :
    Option {g // Binds w m ctx src g} :=
  match fuel with
  | 0 => none
  | n+1 =>
    match (motive := (s : Named) → Option {g // Binds w m ctx s g}) src with
    | .opaque => none
    | .ref x => do
      if h : (slot x ctx).isSome then
        return ⟨.var ((slot x ctx).get h), .localVar (Option.some_get h).symm⟩
      match ho : origin w m ctx x with
      | some (.decl owner) =>
        match hb : bodyAt w owner x with
        | some body =>
          let g ← resolve w n owner [] body
          return ⟨.global owner x g.val, .global ho hb g.property⟩
        | none => none
      | some (.prim p) =>
        if hc : Verificatum.Link.inScope 0 (Atom.prim p).code then return ⟨_, .prim ho hc⟩ else none
      | _ => none
    | .lit v => do
      if hc : Verificatum.Link.inScope 0 (Atom.lit v).code then return ⟨_, .lit hc⟩ else none
    | .bind k x body => do
      let b ← resolve w n m (x :: ctx) body
      return ⟨_, .bind (k := k) b.property⟩
    | .app f a => do
      let g ← resolve w n m ctx f
      let h ← resolve w n m ctx a
      return ⟨_, .app g.property h.property⟩
    | .let1 x v b => do
      let a ← resolve w n m ctx v
      let h ← resolve w n m (x :: ctx) b
      return ⟨_, .let1 a.property h.property⟩
    | .branch c a b => do
      let u ← resolve w n m ctx c
      let v ← resolve w n m ctx a
      let t ← resolve w n m ctx b
      return ⟨_, .branch u.property v.property t.property⟩
    | .delay b => do
      let h ← resolve w n m ctx b
      return ⟨_, .delay h.property⟩

/-- Embed an existing primitive's closed de Bruijn code into the PHOAS core. -/
def embed : Term → List Nat → Expr Nat
  | .var i, env => .var (env[i]?.getD 0)
  | .lam b, env => .lam fun x => embed b (x :: env)
  | .app f a, env => .app (embed f env) (embed a env)

def expand : Graph → List Nat → Expr Nat
  | .var i, env => .var (env[i]?.getD 0)
  | .global _ _ b, _ => expand b []
  | .atom a, _ => embed a.code []
  | .bind .lam b, env => .lam fun x => expand b (x :: env)
  | .bind .self b, env => .fixpoint fun x => expand b (x :: env)
  | .app f a, env => .app (expand f env) (expand a env)
  | .let1 v b, env => .let1 (expand v env) fun x => expand b (x :: env)
  | .branch c a b, env => .branch (expand c env) (expand a env) (expand b env)
  | .delay b, env => .delay (expand b env)

private def Fits (env visible : List Nat) := ∀ i ∈ env, i ∈ visible
private theorem fitsCons (h : Fits env vs) : Fits (d :: env) (d :: vs) := by
  intro i hi
  rcases List.mem_cons.mp hi with rfl | old
  · simp
  · exact List.mem_cons_of_mem _ (h _ old)

private theorem selected (h : i < env.length) (ok : Fits env vs) : env[i]?.getD 0 ∈ vs := by
  simpa [List.getElem?_eq_getElem h] using ok _ (List.getElem_mem h)

private theorem embedBound (t : Term) (env vs : List Nat) (d : Nat)
    (h : Verificatum.Link.inScope env.length t) (ok : Fits env vs) : Bound vs d (embed t env) := by
  induction t generalizing env vs d with
  | var i => exact selected (by simpa [Verificatum.Link.inScope] using h) ok
  | lam b ih => exact ih (d :: env) (d :: vs) (d+1) h (fitsCons ok)
  | app f a ih jh =>
    obtain ⟨hf,ha⟩ := Bool.and_eq_true_iff.mp h
    exact ⟨ih _ _ _ hf ok, jh _ _ _ ha ok⟩

theorem bindingPreservation (h : Binds w m ctx src g) (env vs : List Nat) (d : Nat)
    (len : env.length = ctx.length) (ok : Fits env vs) : Bound vs d (expand g env) := by
  induction h generalizing env vs d with
  | localVar hs => exact selected (len ▸ slotBound hs) ok
  | global _ _ _ ih => exact ih [] vs d rfl (by simp [Fits])
  | lit hc | prim _ hc => exact embedBound _ [] vs d hc (by simp [Fits])
  | bind hb ih =>
    cases ‹Binder› <;> exact ih (d :: env) (d :: vs) (d+1) (by simp [len]) (fitsCons ok)
  | app _ _ ih jh => exact ⟨ih _ _ _ len ok,jh _ _ _ len ok⟩
  | let1 _ _ ih jh => exact ⟨ih _ _ _ len ok,jh (d :: env) (d :: vs) (d+1) (by simp [len]) (fitsCons ok)⟩
  | branch _ _ _ ih jh kh => exact ⟨ih _ _ _ len ok,jh _ _ _ len ok,kh _ _ _ len ok⟩
  | delay _ ih => exact ih _ _ _ len ok

theorem closedArtifact (h : Binds w m [] src g) : Verificatum.Link.inScope 0 (compileEntry (expand g [])) :=
  compileClosed _ (bindingPreservation h [] [] 0 rfl (by simp [Fits]))

/-- Public roots must be exported by the root module. -/
def entry (w : World) (m x : String) (fuel : Nat) : Option Graph := do
  if !wellFormed [] w then none else
    let u ← findUnit w m
    if !u.exports.contains x then none else
      let src ← bodyAt w m x
      return (← resolve w fuel m [] src).val


theorem lexicalOrigin (h : slot x ctx = some i) :
    origin w m ctx x = some (.localVar i) := by simp [origin, h]

theorem firstBinder (h : slot x ctx = some i) :
    ∃ before after, ctx = before ++ x :: after ∧ x ∉ before ∧ i = before.length := by
  induction ctx generalizing i with
  | nil => simp [slot] at h
  | cons y ys ih =>
    by_cases e : x = y
    · subst y
      simp [slot] at h
      exact ⟨[], ys, rfl, by simp, h.symm⟩
    · cases hs : slot x ys with
      | none => simp [slot,e,hs] at h
      | some n =>
        obtain ⟨before,after,eqn,absent,rfl⟩ := ih hs
        exact ⟨y :: before, after, by simp [eqn], by simp [e,absent], by simpa [slot,e,hs] using h.symm⟩

/-- The declarative binding graph is unique, even for declarations with equal bodies. -/
theorem uniqueGraph (h : Binds w m ctx s g) : ∀ {q}, Binds w m ctx s q → g = q := by
  induction h <;> intro q hq <;> cases hq <;> first | grind | simp_all [origin]

theorem entrySound (h : entry w m x fuel = some g) :
    wellFormed [] w ∧ ∃ u s, findUnit w m = some u ∧ x ∈ u.exports ∧
      bodyAt w m x = some s ∧ Binds w m [] s g := by
  cases hw : wellFormed [] w with
  | false => simp [entry, hw] at h
  | true =>
    cases hu : findUnit w m with
    | none => simp [entry, hw, hu] at h
    | some u =>
      by_cases hx : x ∈ u.exports
      · cases hs : bodyAt w m x with
        | none => simp [entry, hw, hu, hs] at h
        | some s =>
          cases hr : resolve w fuel m [] s with
          | none => simp [entry, hw, hu, hs, hr] at h
          | some r =>
            have he : r.val = g := by simpa [entry, hw, hu, hx, hs, hr] using h
            exact ⟨rfl,u,s,rfl,hx,rfl,he ▸ r.property⟩
      · simp [entry, hw, hu, hx] at h

theorem entryClosed (h : entry w m x fuel = some g) : Verificatum.Link.inScope 0 (compileEntry (expand g [])) := by
  obtain ⟨_,_,_,_,_,_,hb⟩ := entrySound h
  exact closedArtifact hb


theorem importedBinding :
    Binds w m ctx (.ref x) (.global owner y g) ↔
    y = x ∧ origin w m ctx x = some (.decl owner) ∧
      ∃ body, bodyAt w owner x = some body ∧ Binds w owner [] body g := by
  constructor
  · intro h
    cases h with | global ho hb sub => exact ⟨rfl,ho,_,hb,sub⟩
  · rintro ⟨rfl,ho,_,hb,sub⟩
    exact .global ho hb sub

theorem localBinding :
    Binds w m ctx (.ref x) (.var i) ↔ slot x ctx = some i := by
  constructor
  · intro h; cases h; assumption
  · exact .localVar

/-- Lowering uses the level of the nearest source binder, including below
administrative delay binders which never enter the source environment. -/
theorem lowerLocal (h : Binds w m ctx (.ref x) g) (hs : slot x ctx = some i)
    (env : List Nat) (len : env.length = ctx.length) (d : Nat) :
    lower d (expand g env) = .var (d - env[i]'(len ▸ slotBound hs) - 1) := by
  have hg := uniqueGraph h (Binds.localVar hs)
  subst g
  simp [expand, lower, List.getElem?_eq_getElem (len ▸ slotBound hs : i < env.length)]

theorem definitionSite (owner name : String) (g : Graph) (caller : List Nat) :
    expand (.global owner name g) caller = expand g [] := rfl


private theorem noSlot (h : origin w m ctx x = some o) (h' : ∀ i, o ≠ .localVar i) : slot x ctx = none := by
  cases e : slot x ctx with
  | none => rfl
  | some i =>
    have hl := lexicalOrigin (w := w) (m := m) e
    rw [h] at hl
    exact False.elim (h' _ (Option.some.inj hl))

/-- Every finite derivation is found at all sufficiently large search depths. -/
theorem complete (h : Binds w m ctx s g) :
    ∃ k, ∀ n ≥ k, resolve w n m ctx s = some ⟨g,h⟩ := by
  induction h with
  | localVar hs =>
    refine ⟨1, ?_⟩
    rintro (_|n) hn
    · omega
    · simp [resolve,hs]
  | prim ho hc =>
    have miss := noSlot ho (by simp)
    refine ⟨1, ?_⟩
    rintro (_|n) hn
    · omega
    · simp [resolve,miss]
      split <;> grind
  | lit hc =>
    refine ⟨1, ?_⟩
    rintro (_|n) hn
    · omega
    · simp [resolve,hc]
  | global ho hb _ ih =>
    have miss := noSlot ho (by simp)
    obtain ⟨k,ih⟩ := ih
    refine ⟨k+1,?_⟩
    rintro (_|n) hn
    · omega
    · simp [resolve,miss]
      split <;> grind
  | bind _ ih | delay _ ih =>
    obtain ⟨k,ih⟩ := ih
    refine ⟨k+1,?_⟩
    rintro (_|n) hn
    · omega
    · simp [resolve,ih n (by omega)]
  | app _ _ ih jh | let1 _ _ ih jh =>
    obtain ⟨a,ha⟩ := ih
    obtain ⟨b,hb⟩ := jh
    refine ⟨max a b + 1, ?_⟩
    rintro (_|n) hn
    · omega
    · simp [resolve,ha n (by omega),hb n (by omega)]
  | branch _ _ _ ih jh kh =>
    obtain ⟨a,ha⟩ := ih
    obtain ⟨b,hb⟩ := jh
    obtain ⟨c,hc⟩ := kh
    refine ⟨max a (max b c) + 1, ?_⟩
    rintro (_|n) hn
    · omega
    · simp [resolve,ha n (by omega),hb n (by omega),hc n (by omega)]

/-- Export resolution succeeds exactly for a finite derivation from the
declared body in an admitted module graph. Search fuel counts unfolding depth. -/
theorem exportCorrespondence :
    (∃ fuel, entry w m x fuel = some g) ↔
    wellFormed [] w ∧ ∃ u s, findUnit w m = some u ∧ x ∈ u.exports ∧
      bodyAt w m x = some s ∧ Binds w m [] s g := by
  constructor
  · rintro ⟨_,h⟩
    exact entrySound h
  · rintro ⟨hw,u,s,hu,hx,hs,h⟩
    obtain ⟨k,hk⟩ := complete h
    exact ⟨k, by simp [entry, hw, hu, hx, hs, hk k (Nat.le_refl _)]⟩

namespace Controls
private def helper (m : String) : Unit :=
  ⟨m, [], ["apply"], [("hidden", .lit (.byte 10)),
    ("apply", .bind .lam "f" (.app (.ref "f") (.ref "hidden")))]⟩
private def caller (imports : List String) : Unit :=
  ⟨"client", imports, ["run"], [("run", .bind .lam "hidden" (.ref "apply"))]⟩
private def worldWith (imports : List String) : World := [helper "left", helper "right", caller imports]
private def correct (m : String) : Graph := .bind .lam (.global m "apply"
  (.bind .lam (.app (.var 0) (.global m "hidden" (.atom (.lit (.byte 10)))))))
private def captured : Graph := .bind .lam (.global "left" "apply" (.bind .lam (.app (.var 0) (.var 0))))

theorem distinctProviders :
    entry (worldWith ["left"]) "client" "run" 12 = some (correct "left") ∧
    entry (worldWith ["right"]) "client" "run" 12 = some (correct "right") ∧
    correct "left" ≠ correct "right" ∧
    compileEntry (expand (correct "left") []) = compileEntry (expand (correct "right") []) := by decide

theorem refusesWrongCapture :
    Verificatum.Link.inScope 0 (compileEntry (expand captured [])) ∧
    ¬ Binds (worldWith ["left"]) "client" [] (.bind .lam "hidden" (.ref "apply")) captured := by
  constructor
  · decide
  · intro wrong
    have ok := entrySound distinctProviders.1
    obtain ⟨_,_,s,_,_,hs,h⟩ := ok
    have e : s = .bind .lam "hidden" (.ref "apply") := by
      change some (.bind .lam "hidden" (.ref "apply") : Named) = some s at hs
      exact (Option.some.inj hs).symm
    subst s
    have clash := uniqueGraph h wrong
    exact (by decide : correct "left" ≠ captured) clash

theorem moduleRefusals :
    entry (worldWith ["left", "right"]) "client" "run" 12 = none ∧
    entry (worldWith ["missing"]) "client" "run" 12 = none ∧
    entry (worldWith ["left"]) "left" "hidden" 12 = none := by decide

theorem shadowAndDelay :
    (resolve [] 8 "" [] (.bind .lam "x" (.let1 "x" (.ref "x") (.delay (.ref "x"))))).map Subtype.val =
      some (.bind .lam (.let1 (.var 0) (.delay (.var 0)))) ∧
    lower 0 (expand (.bind .lam (.bind .lam (.delay (.var 1)))) []) =
      .lam (.lam (.lam (.var 2))) ∧
    function "f" ["f"] (.ref "f") = .bind .lam "f" (.ref "f") := by decide
end Controls

end ModuleResolution

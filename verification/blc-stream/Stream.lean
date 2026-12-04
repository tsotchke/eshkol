import Init

namespace DelayedStream

-- A finite input observation ends either with EOF or with the writer still
-- open. Every finite cut of an infinite input can be represented.
inductive Cut where
  | eof
  | pending
  | cell (head : UInt8) (tail : Cut)
deriving DecidableEq, Repr

inductive Stage where
  | map (f : UInt8 → UInt8)
  | through (stop : UInt8 → Bool)
  | seq (first second : Stage)

-- Extensional semantics of the two recursive, explicitly delayed stream
-- definitions, stream-map of core.streams and an inclusive prefix, for pure
-- total callbacks.
def mapCut (f : UInt8 → UInt8) : Cut → Cut
  | .eof => .eof
  | .pending => .pending
  | .cell b tail => .cell (f b) (mapCut f tail)

def throughCut (stop : UInt8 → Bool) : Cut → Cut
  | .eof => .eof
  | .pending => .pending
  | .cell b tail => .cell b (if stop b then .eof else throughCut stop tail)

def denote : Stage → Cut → Cut
  | .map f => mapCut f
  | .through p => throughCut p
  | .seq p q => fun input => denote q (denote p input)

-- Lower to a single loop. Its callback returns the byte to publish and a
-- decision whether the loop needs another input cell.
def lower : Stage → UInt8 → UInt8 × Bool
  | .map f, b => (f b, true)
  | .through stop, b => (b, !stop b)
  | .seq p q, b =>
    let (x, moreP) := lower p b
    let (y, moreQ) := lower q x
    (y, moreP && moreQ)

inductive Event where
  | demand | read (b : UInt8) | write (b : UInt8) | eof | complete
deriving DecidableEq, Repr

def run (next : UInt8 → UInt8 × Bool) : Cut → List Event
  | .pending => [.demand]
  | .eof => [.demand, .eof, .complete]
  | .cell b tail =>
    let (x, more) := next b
    .demand :: .read b :: .write x :: (if more then run next tail else [.complete])

def streaming : List Event → List Event :=
  List.filter (fun e => match e with | .write _ | .complete => true | _ => false)

def observe : Cut → List Event
  | .pending => []
  | .eof => [.complete]
  | .cell b tail => .write b :: observe tail

private theorem empty (p : Stage) : denote p .eof = .eof := by
  induction p <;> simp [denote, mapCut, throughCut, *]

private theorem pending (p : Stage) : denote p .pending = .pending := by
  induction p <;> simp [denote, mapCut, throughCut, *]

private theorem cell (p : Stage) (b : UInt8) (tail : Cut) :
    denote p (.cell b tail) =
      .cell (lower p b).1 (if (lower p b).2 then denote p tail else .eof) := by
  induction p generalizing b tail with
  | map => rfl
  | through f => cases h : f b <;> simp [denote, throughCut, lower, h]
  | seq p q hp hq =>
    simp only [denote, hp, hq, lower]
    by_cases a : (lower p b).2 = true <;> by_cases c : (lower q (lower p b).1).2 = true <;> simp [a, c, empty]

theorem streaming_correct (p : Stage) (input : Cut) :
    streaming (run (lower p) input) = observe (denote p input) := by
  induction input with
  | eof => simp [empty, run, streaming, observe]
  | pending => simp [pending, run, streaming, observe]
  | cell b tail ih =>
    rw [cell]
    cases h : (lower p b).2 <;> simp_all [run, streaming, observe]

def firstLine := Stage.seq (.map (fun b => if b == 13 then 10 else b))
                           (.through (fun b => b == 10))

theorem cr_finishes_without_eof (tail : Cut) :
    run (lower firstLine) (.cell 97 (.cell 13 tail)) =
      [.demand, .read 97, .write 97, .demand, .read 13, .write 10, .complete] := rfl

end DelayedStream

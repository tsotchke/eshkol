import Eager

namespace EagerCursor
open Verificatum.Lazy StreamLink DelayedStream Residual

-- The witness is the closure reached by following the actual emitted tails.
-- The same closure exposes the next boundary after finitely many machine ticks.
def Productive (program : Term) (f : Cut → Cut) : Prop :=
  ∀ (bs : List UInt8) (eof : Bool) (emitted : List UInt8) (cursor : C),
    Consumed emitted (subject program bs eof) cursor →
    ∃ rest, f (bs.foldr Cut.cell (if eof then .eof else .pending)) = emitted.foldr Cut.cell rest ∧
      (∀ i r, Next i cursor r ↔ r = observeCut i rest) ∧
      Acc (fun next now => Tick now next) (Control.eval cursor, listArgs)

private theorem productive
    (h : ∀ t e, (stream false t ⟹ stream false (f t)) (.code p e)) : Productive p f := by
  intro bs eof emitted cursor past
  obtain ⟨rest, split, live⟩ := consumedSound past (targetCut h bs eof)
  refine ⟨rest, split, ?_, ?_⟩
  · intro i r
    have ready := nextCut live i
    exact ⟨fun actual => actual.unique ready, fun eqn => eqn ▸ ready⟩
  · cases rest with
    | eof => exact lookTerminates (listEnd live)
    | pending => obtain ⟨_, look⟩ := listWait live; exact lookTerminates look
    | cell b t => obtain ⟨_, _, look, _, _⟩ := listCell live; exact lookTerminates look

theorem mapper : Productive EagerCode.p (mapCut cr) :=
  productive (fun t _ => Eager.pResidual t)
theorem through : Productive EagerCode.q (throughCut lf) :=
  productive (fun t _ => Eager.qResidual t)
theorem linked : Productive EagerCode.pq (denote firstLine) :=
  productive (fun t _ => Eager.pqResidual t)

end EagerCursor

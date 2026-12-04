prelude

namespace Selector

def expected : Prop := ∀ (X Y : Prop), X → Y → X

theorem first (A B : Prop) (left : A) (_right : B) : A := (fun (v : A) => v) left
theorem renamed (P Q : Prop) (x : P) (_y : Q) : P := (fun (w : P) => w) x

inductive Bit : Type where
  | low
  | high

def bitExpected : Prop := ∀ (p : Bit → Prop), p Bit.low → p Bit.low
theorem bitCase (p : Bit → Prop) (h : p Bit.low) : p Bit.low := h

example : expected := first
example : expected := renamed
example : bitExpected := bitCase

end Selector

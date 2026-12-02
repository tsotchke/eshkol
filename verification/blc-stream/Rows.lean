import Interaction

/-! Replies of the three stream specifications on a fixed corpus of finite
observations, printed as data for the native Eshkol gate. Each row is an input
prefix, whether the writer has closed, an output position and the reply. -/

namespace StreamRows
open DelayedStream StreamLink

-- A letter, CR, LF and the largest octet: every branch of both filters.
def alphabet : List UInt8 := [0x41, 0x0D, 0x0A, 0xFF]

def strings : Nat → List (List UInt8)
  | 0 => [[]]
  | n+1 => (strings n).flatMap fun s => alphabet.map (· :: s)

-- Every string of length at most three, and four longer ones that cross a
-- line end, hold a NUL and end without a delimiter.
def inputs : List (List UInt8) :=
  (List.range 4).flatMap strings ++
  [[0x61, 0x00, 0xFF, 0x0D, 0x62, 0x0A, 0x63], [0x0D, 0x0D, 0x0A, 0x0A, 0x41],
   [0x41, 0x42, 0x43, 0x44, 0x45, 0x46], [0x00, 0x00, 0x00, 0x00, 0x0A, 0x00]]

def programs : List (String × (Cut → Cut)) :=
  [("p", mapCut cr), ("q", throughCut lf), ("pq", denote firstLine)]

private def replyText : Reply → String
  | .read => "read"
  | .write b => s!"(write {b.toNat})"
  | .done => "done"
  | .invalid => "invalid"

private def bytesText (bs : List UInt8) :=
  "(" ++ " ".intercalate (bs.map fun b => toString b.toNat) ++ ")"

def emit : IO Unit := do
  for (name, f) in programs do
    for bs in inputs do
      for eof in [false, true] do
        for i in List.range (bs.length + 2) do
          let cut := bs.foldr Cut.cell (if eof then .eof else .pending)
          IO.println s!"({name} {bytesText bs} {if eof then "#t" else "#f"} {i} {replyText (observeCut i (f cut))})"

end StreamRows

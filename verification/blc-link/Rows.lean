import Link

/-! Expected results of the packed codec and the linker on a fixed corpus,
printed as data for the `core.blc_link` gate. Rows carry bit strings and
octets only, which are the same in the zero-based model and in `core.blc`. -/

namespace Verificatum.Link.Rows
open Verificatum.Lazy Verificatum.Syntax Verificatum.Link

private def grow (ts : List Term) : List Term :=
  [.var 0, .var 1, .var 2] ++ ts.map .lam ++ ts.flatMap fun f => ts.map fun a => .app f a

private def spine : Nat → Term
  | 0 => .var 0
  | n+1 => .app (.var 1) (spine n)

-- 243 open and closed terms of height at most two, and thirteen numerals
-- whose encodings cross several octet boundaries.
def terms : List Term :=
  grow (grow [.var 0, .var 1, .var 2]) ++ (List.range 13).map fun n => .lam (.lam (spine n))

private def octets : List Char → List UInt8
  | a :: b :: c :: d :: e :: f :: g :: h :: rest =>
    UInt8.ofNat ([a,b,c,d,e,f,g,h].foldl (fun n bit => 2*n + if bit = '1' then 1 else 0) 0)
      :: octets rest
  | _ => []

-- The same packed term with every padding bit set.
private def filled (t : Term) : List UInt8 :=
  let mask := UInt8.ofNat (2 ^ padding (wire t).length - 1)
  match (encodeBytes t).reverse with
  | last :: front => ((last ||| mask) :: front).reverse
  | [] => []

def inputs : List (List UInt8) :=
  (List.range 256).map (fun b => [UInt8.ofNat b]) ++
  ((List.range 256).flatMap fun a => [0x00, 0x7F, 0x80, 0xFF].map fun b => [UInt8.ofNat a, b]) ++
  (terms.flatMap fun t => [encodeBytes t, encodeBytes t ++ [0xFF, 0x12], filled t,
    (encodeBytes t).dropLast])

-- Closed, open, truncated, trailing and empty operands for the linker.
def operands : List (List UInt8) :=
  ((terms.filter (inScope 0)).take 8).map encodeBytes ++
  ((List.range 4).map fun n => encodeBytes (.lam (.lam (spine n)))) ++
  [[0x80], [0x00], [0x20, 0x00], []]

private def bitsText (t : Term) := "\"" ++ String.ofList (wire t) ++ "\""
private def bytesText (bs : List UInt8) :=
  "(" ++ " ".intercalate (bs.map fun b => toString b.toNat) ++ ")"
private def orFalse {α} (text : α → String) : Option α → String
  | some a => text a
  | none => "#f"

def emit : IO Unit := do
  for t in terms do
    IO.println s!"(pack {bitsText t} {bytesText (encodeBytes t)})"
  for bs in inputs do
    let frame := readFrame (unpackBytes bs)
    IO.println s!"(read {bytesText bs} {orFalse (fun p => bitsText p.1) frame} {orFalse (fun p => bytesText (octets p.2)) frame} {orFalse bitsText (artifact (unpackBytes bs))})"
  for a in operands do
    for b in operands do
      IO.println s!"(link {bytesText a} {bytesText b} {orFalse bytesText (linkBytes a b)})"

end Verificatum.Link.Rows

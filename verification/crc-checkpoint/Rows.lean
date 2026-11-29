import Observability

/-! EOF answers of the CRC-32 model after a checkpoint, printed as data for
the Eshkol gate. Each row is a history index, the remaining allowance, the
checkpoint octet for that allowance, a suffix and the low bit of the checksum
of the history followed by the suffix. -/

namespace CRCCheckpoint.Rows
open CRCCheckpoint CRCCheckpoint.IEEE

def bytes (ns : List Nat) : List Byte := ns.map (BitVec.ofNat 8)

-- The separating pair, the empty history, the standard check string and
-- every octet once.
def histories : List (List Byte) :=
  [bytes [0, 0, 0, 0], bytes [0x6e, 0x2b, 0xac, 0xd8], [],
   bytes [0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39], bytes (List.range 256)]

-- The predictions for zero through `allowance` further zero octets, low first.
def payload (allowance : Nat) (s : Word) : Nat :=
  (List.range (allowance + 1)).foldl
    (fun acc k => acc + (if crc.probe s k then 2 ^ k else 0)) 0

-- Zero, all-ones and counting suffixes, and one set bit in the first octet.
def suffixes (length : Nat) : List (List Nat) :=
  ([List.replicate length 0, List.replicate length 255, List.range length] ++
    (if length = 0 then [] else
      (List.range 8).map fun j => 2 ^ j :: List.replicate (length - 1) 0)).eraseDups

private def listText (ns : List Nat) := "(" ++ " ".intercalate (ns.map toString) ++ ")"

def emit : IO Unit := do
  let mut index := 0
  for history in histories do
    let s := crc.run initial history
    for allowance in List.range 8 do
      for length in List.range (allowance + 1) do
        for suffix in suffixes length do
          let bit := if crc.eof (crc.run s (bytes suffix)) then 1 else 0
          IO.println s!"(crc {index} {allowance} {payload allowance s} {listText suffix} {bit})"
    index := index + 1

end CRCCheckpoint.Rows

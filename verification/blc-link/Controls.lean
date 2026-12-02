import Link

/-! Concrete cases checked by kernel evaluation. Expected octets are written
out independently of the encoder. Indices are zero-based, as in
`Verificatum.Lazy.Term`: `var 0` has wire form `10`. -/

namespace Verificatum.Link.Controls
open Verificatum.Lazy Verificatum.Syntax Verificatum.Link

def identity : Term := .lam (.var 0)
def first : Term := .lam (.lam (.var 1))

-- 0010 and 0000110, each padded with zeros to one octet.
example : encodeBytes identity = [0x20] := by decide
example : encodeBytes first = [0x0C] := by decide

-- 00 01 0000110 01 0010 10 is 19 bits: 4 + 7 + 8.
example : (wire (link identity first)).length = 19 := by decide
example : linkBytes [0x20] [0x0C] = some [0x10, 0xC9, 0x40] := by decide

-- The opposite order gives a different artifact of the same size.
example : linkBytes [0x0C] [0x20] = some [0x12, 0x43, 0x40] := by decide

-- Bits after the term in its final octet are ignored.
example : artifact (unpackBytes [0x2F]) = some identity := by decide

-- A whole octet after the frame is refused.
example : artifact (unpackBytes [0x20, 0x00]) = none := by decide

-- `var 0` parses as a frame and is refused because it is open.
example : readFrame (unpackBytes [0x80]) = some (.var 0, []) := by decide
example : artifact (unpackBytes [0x80]) = none := by decide
example : linkBytes [0x80] [0x0C] = none := by decide

-- Eight zeros open four abstractions and supply no body.
example : artifact (unpackBytes [0x00]) = none := by decide
example : artifact (unpackBytes []) = none := by decide

end Verificatum.Link.Controls

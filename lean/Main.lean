import PCMU.Basic

/-!
Command-line checker. Reads a certificate written by `src/extract_certificate.py`:

    PCMU-CERT 1
    count <number of protected vectors>
    vec <name> <epsNum> <epsDen> <length>
    c <hex: 4 hex digits per bfloat16 value, candidate>
    r <hex: 4 hex digits per bfloat16 value, reference>
    ...

Prints one line per vector and `ACCEPT` or `REJECT`; exit code 0 on ACCEPT, 1 on
REJECT, 2 on a malformed certificate. The decision is `PCMU.checkCert`, whose
soundness is `PCMU.checkCert_sound`.
-/

open PCMU

def hexDigit (c : Char) : Option Nat :=
  if '0' ≤ c ∧ c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'a' ≤ c ∧ c ≤ 'f' then some (c.toNat - 'a'.toNat + 10)
  else if 'A' ≤ c ∧ c ≤ 'F' then some (c.toNat - 'A'.toNat + 10)
  else none

/-- Parse a string of 4-hex-digit groups into 16-bit numbers. -/
partial def parseHex (cs : List Char) (acc : Array Nat) : Except String (Array Nat) :=
  match cs with
  | [] => .ok acc
  | a :: b :: c :: d :: rest =>
    match hexDigit a, hexDigit b, hexDigit c, hexDigit d with
    | some a, some b, some c, some d => parseHex rest (acc.push (((a * 16 + b) * 16 + c) * 16 + d))
    | _, _, _, _ => .error "bad hex digit"
  | _ => .error "hex length is not a multiple of 4"

def parseNat (s : String) : Except String Nat :=
  match s.toNat? with
  | some n => .ok n
  | none => .error s!"not a number: {s}"

partial def parseVecs (ls : List String) (acc : Array Vec) : Except String (Array Vec) :=
  match ls with
  | [] => .ok acc
  | l :: rest =>
    if l.trim.isEmpty then parseVecs rest acc else
    match l.splitOn " ", rest with
    | ["vec", name, en, ed, len], cl :: rl :: rest' => do
      let en ← parseNat en
      let ed ← parseNat ed
      let len ← parseNat len
      unless cl.startsWith "c " && rl.startsWith "r " do
        throw s!"vector {name}: expected c and r lines"
      let c ← parseHex ((cl.drop 2).trim.toList) #[]
      let r ← parseHex ((rl.drop 2).trim.toList) #[]
      unless c.size == len && r.size == len do
        throw s!"vector {name}: length mismatch"
      parseVecs rest' (acc.push { name, epsNum := en, epsDen := ed, cand := c.toList, ref := r.toList })
    | _, _ => .error s!"unexpected line: {l.take 60}"

def parseCert (txt : String) : Except String Cert := do
  let ls := txt.splitOn "\n" |>.map (·.trimRight)
  match ls with
  | hdr :: cnt :: rest =>
    unless hdr.trim == "PCMU-CERT 1" do throw "bad header"
    match cnt.splitOn " " with
    | ["count", n] =>
      let n ← parseNat n
      let vs ← parseVecs rest #[]
      return { expected := n, vecs := vs.toList }
    | _ => throw "bad count line"
  | _ => throw "empty certificate"

def main (args : List String) : IO UInt32 := do
  match args with
  | [path] =>
    let txt ← IO.FS.readFile path
    match parseCert txt with
    | .error e =>
      IO.println s!"MALFORMED {e}"
      return 2
    | .ok cert =>
      for v in cert.vecs do
        IO.println s!"{if checkVec v then "ok  " else "FAIL"} {v.name}"
      if checkCert cert then
        IO.println s!"ACCEPT {cert.vecs.length}/{cert.expected} vectors"
        return 0
      else
        IO.println s!"REJECT ({cert.vecs.length} vectors present, {cert.expected} expected)"
        return 1
  | _ =>
    IO.println "usage: pcmu_check <certificate>"
    return 2

import PCMU.Rule

/-!
Checks one checkpoint file of an update against the input-space rule.

    pcmu_rule <policy> <original.safetensors> <candidate.safetensors> <claims> [threads]

* `policy` is frozen before any update: for each weight matrix its place in the file, its
  directions and its limit. It is trusted, like the original checkpoint.
* `claims` comes with the update and is not trusted: the products `(W₁ - W₀) Q`.

Both checkpoints are read directly, so no extractor has to be trusted. Every byte outside the
listed matrices (names, shapes, embeddings, norms) must equal the original. Each matrix is decided
by `PCMU.Rule.check`; `PCMU.Rule.check_sound` bounds the chance that a rule-breaking matrix passes
by 1 in 2⁶⁴. The random numbers are drawn here, after the claims of that matrix have been read.
Exit code 0 on ACCEPT, 1 on REJECT, 2 on unusable input.
-/

open PCMU.Rule

partial def readExact (h : IO.FS.Handle) (n : Nat) : IO ByteArray := do
  let mut out := ByteArray.mkEmpty n
  while out.size < n do
    let b ← h.read (USize.ofNat (min (n - out.size) (64 * 1024 * 1024)))
    if b.isEmpty then throw (IO.userError "file is too short")
    out := out ++ b
  return out

def atEnd (h : IO.FS.Handle) : IO Bool := return (← h.read 1).isEmpty

def leNat (b : ByteArray) (start len : Nat) : Nat := Id.run do
  let mut v := 0
  for i in [0:len] do
    v := v * 256 + (b.get! (start + len - 1 - i)).toNat
  return v

def readNat (h : IO.FS.Handle) (len : Nat) : IO Nat := return leNat (← readExact h len) 0 len

/-- Compare the next `n` bytes of both files. -/
partial def sameNext (a b : IO.FS.Handle) (n : Nat) : IO Bool := do
  let mut left := n
  while left > 0 do
    let c := min left (32 * 1024 * 1024)
    unless sameBytes (← readExact a c) (← readExact b c) c do return false
    left := left - c
  return true

def randomVector (k : Nat) : IO (Array Nat) := do
  let b ← IO.getRandomBytes (USize.ofNat (8 * k))
  return (Array.range k).map (fun i => leNat b (8 * i) 8)

def run (policy orig cand claims : String) (threads : Nat) : IO UInt32 := do
  let hp ← IO.FS.Handle.mk policy .read
  let ho ← IO.FS.Handle.mk orig .read
  let hc ← IO.FS.Handle.mk cand .read
  let hq ← IO.FS.Handle.mk claims .read
  unless String.fromUTF8! (← readExact hp 8) == "PCMURUL1" do throw (IO.userError "not a policy file")
  unless String.fromUTF8! (← readExact hq 8) == "PCMUCLM1" do throw (IO.userError "not a claims file")
  let count ← readNat hp 8
  let size ← readNat hp 8
  let mut pos := 0
  let mut ok := true
  let mut pending : Array (String × Task Bool) := #[]
  let mut next := 0
  let finish (p : String × Task Bool) : IO Bool := do
    let r := p.2.get
    IO.println s!"{if r then "ok  " else "FAIL"} {p.1}"
    return r
  for _ in [0:count] do
    let name := ((String.fromUTF8! (← readExact hp 64)).takeWhile (· != '\x00'))
    let off ← readNat hp 8
    let m ← readNat hp 8
    let n ← readNat hp 8
    let k ← readNat hp 8
    let tau2 ← readNat hp 32
    if off < pos then throw (IO.userError "policy matrices are out of order")
    unless ← sameNext ho hc (off - pos) do
      IO.println s!"FAIL bytes before {name} differ from the original"
      ok := false
    let ref ← readExact ho (2 * m * n)
    let cnd ← readExact hc (2 * m * n)
    let q ← readExact hp (2 * k * n)
    let p ← readExact hq (6 * m * k)
    pos := off + 2 * m * n
    let r ← randomVector k                       -- after the claims have been read
    let b : Block := { m, n, k, tau2, ref, cand := cnd, q, p }
    pending := pending.push (name, Task.spawn (fun _ => check b r))
    if pending.size - next ≥ threads then
      let good ← finish pending[next]!
      ok := ok && good
      pending := pending.set! next ("", Task.pure true)
      next := next + 1
  while next < pending.size do
    let good ← finish pending[next]!
    ok := ok && good
    next := next + 1
  if size < pos then throw (IO.userError "policy file size is wrong")
  unless ← sameNext ho hc (size - pos) do
    IO.println "FAIL bytes after the last matrix differ from the original"
    ok := false
  unless (← atEnd ho) && (← atEnd hc) && (← atEnd hq) && (← atEnd hp) do
    IO.println "FAIL a file is longer than the policy says"
    ok := false
  IO.println s!"{if ok then "ACCEPT" else "REJECT"} {count} matrices"
  return (if ok then (0 : UInt32) else 1)

def main (args : List String) : IO UInt32 := do
  match args with
  | p :: o :: c :: q :: rest =>
    let threads := max 1 ((rest.head?.bind String.toNat?).getD 4)
    try run p o c q threads
    catch e =>
      IO.println s!"REJECT unusable input: {e}"
      return (2 : UInt32)
  | _ =>
    IO.println "usage: pcmu_rule <policy> <original> <candidate> <claims> [threads]"
    return (2 : UInt32)

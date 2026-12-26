"""Check Lean's arithmetic output and rejection of invalid witness files."""
from pathlib import Path
import sys,json,subprocess,tempfile


def main():
    lean=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/"lean"
    checker=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else lean/"Centered.lean"
    src=Path("results/pair_lean.json").resolve()
    def run(path,expected):
        r=subprocess.run(["lean","--run",str(checker),str(path)],cwd=lean,capture_output=True,text=True,encoding="utf8")
        if r.returncode!=expected: print(r.stdout,r.stderr)
        assert r.returncode==expected
        return r.stdout
    correct=run(src,0)
    print(correct,flush=True)
    assert "Checked 3840 rows, accepted 1708, above 0.05 986." in correct
    row=json.loads(src.read_bytes())[0]
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"reject.json"
        for x,code in [([],1),([row,row],1),([dict(row,upper=0)],1),([dict(row,gap=-1)],2)]:
            path.write_text(json.dumps(x),encoding="utf8")
            run(path,code)
    print("Rejected empty, duplicate, invalid denominator and malformed witnesses.")


if __name__=="__main__":
    main()

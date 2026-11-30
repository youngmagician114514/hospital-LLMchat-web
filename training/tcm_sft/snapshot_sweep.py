"""Archive experiment records, excluding checkpoints and model tensors."""
import argparse
from pathlib import Path
import tarfile


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",required=True)
    ap.add_argument("--out",required=True)
    args=ap.parse_args()
    root=Path(args.root).resolve();out=Path(args.out).resolve()
    assert root not in out.parents, "Put snapshot archive outside its source directory"
    keep=[]
    for p in root.rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        rel=p.relative_to(root)
        if rel.parts[0]=="runs" and p.name in {"tokenizer.json","vocab.json","merges.txt"}:
            continue
        if p.suffix in {".json",".jsonl",".log",".py",".md",".txt",".png",".sh"}:
            if p.name=="training_args.bin":
                continue
            keep.append((p,rel))
    with tarfile.open(out,"w:gz") as tar:
        for p,rel in sorted(keep):
            tar.add(p,arcname=rel.as_posix())
    print(str(out),out.stat().st_size,len(keep),flush=True)


if __name__=="__main__":
    main()

"""Create a reviewable source/results package without upstream weights or caches."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('dist/world-model-recovery-review.zip'))
    parser.add_argument('--include-data',action='store_true')
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    paths=[]
    for name in ('README.md','LICENSE','pyproject.toml','uv.lock','.gitignore','RESULTS.md'):
        if (root/name).is_file():paths.append(root/name)
    for folder in ('wm_recovery','scripts','integrations','tests','docs','results','models','contributions'):
        paths.extend(p for p in (root/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    if args.include_data:
        paths.extend(p for p in (root/'artifacts/data').rglob('*') if p.is_file())
    paths=sorted(set(paths));manifest=[]
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in paths:
            relative=str(path.relative_to(root))
            data=path.read_bytes()
            manifest.append({'file':relative,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
            archive.writestr('world-model-recovery/'+relative,data)
        archive.writestr('world-model-recovery/PACKAGE-MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'archive':str(args.out),'files':len(paths),'bytes':args.out.stat().st_size,
                      'sha256':hashlib.sha256(args.out.read_bytes()).hexdigest()}))


if __name__=='__main__':main()

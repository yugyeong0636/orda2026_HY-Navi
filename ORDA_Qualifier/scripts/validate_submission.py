"""Structural validator. Static checks do not prove algorithm honesty or sandbox code."""
import argparse
import os
from pathlib import Path
import stat
import zipfile
import xml.etree.ElementTree as ET

PACKAGE='hanyang_autonomy'
MAX_BYTES=200*1024*1024
OMIT={'build','install','log','__pycache__','.git','.pytest_cache'}
def validate(root):
    root=Path(root)
    if root.name != PACKAGE or not root.is_dir() or root.is_symlink():
        raise ValueError('Submit exactly one directory named hanyang_autonomy.')
    files=[]
    total=0
    for folder, dirs, names in os.walk(root, followlinks=False):
        for name in dirs+names:
            path=Path(folder)/name
            if path.is_symlink():
                raise ValueError(f'Symlink forbidden: {path}')
        dirs[:]=[d for d in dirs if d not in OMIT]
        for name in names:
            path=Path(folder)/name
            if not stat.S_ISREG(path.stat().st_mode):
                raise ValueError(f'Not a regular file: {path}')
            total+=path.stat().st_size
            files.append(path)
    manifests=[p for p in files if p.name=='package.xml']
    if manifests != [root/'package.xml']:
        raise ValueError('Exactly one root package.xml is required; nested packages are forbidden.')
    if ET.parse(root/'package.xml').getroot().findtext('name') != PACKAGE:
        raise ValueError('The ROS package name must be hanyang_autonomy.')
    for rel in ['setup.py','setup.cfg','resource/hanyang_autonomy','launch/participant.launch.py']:
        if root/rel not in files:
            raise ValueError(f'Missing required file: {rel}')
    if total > MAX_BYTES:
        raise ValueError('Submission exceeds 200 MiB.')
    return files

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('package')
    parser.add_argument('--zip')
    args=parser.parse_args()
    root=Path(args.package)
    files=validate(root)
    if args.zip:
        out=Path(args.zip)
        if out.exists():
            raise ValueError('Output already exists; choose a new ZIP filename.')
        with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(files):
                archive.write(path,Path(PACKAGE)/path.relative_to(root))
        print(f'Saved {out}')
    print(f'PASS: {PACKAGE}, {len(files)} files')

if __name__=='__main__':
    main()

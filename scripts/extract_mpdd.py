"""Validate and extract an MPDD archive into a new, empty directory.

Run with Python -I; the archive is untrusted input, not executable code.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    archive, dest = args.archive.resolve(), args.destination.resolve()
    if dest.exists():
        raise SystemExit(f'Destination already exists: {dest}')
    digest = hashlib.sha256()
    with archive.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    with zipfile.ZipFile(archive) as z:
        seen = set()
        total = 0
        for info in z.infolist():
            name = info.filename
            path = PurePosixPath(name)
            parts = path.parts
            if (not parts or path.is_absolute() or '\\' in name or
                    any(p in ('', '.', '..') or ':' in p or p.endswith(('.', ' ')) for p in parts) or
                    parts[0] != 'mpdd' or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError(f'Unsafe archive member: {name!r}')
            key = name.rstrip('/').casefold()
            if key in seen:
                raise ValueError(f'Duplicate archive member: {name!r}')
            seen.add(key)
            total += info.file_size
            if total > 12 * 1024**3:
                raise ValueError('Archive exceeds extraction size limit')
        bad = z.testzip()
        if bad:
            raise ValueError(f'Corrupt archive member: {bad}')
        dest.mkdir(parents=True, exist_ok=False)
        z.extractall(dest)
    print(json.dumps({'archive': str(archive), 'sha256': digest.hexdigest(),
                      'destination': str(dest), 'entries': len(seen),
                      'uncompressed_bytes': total}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

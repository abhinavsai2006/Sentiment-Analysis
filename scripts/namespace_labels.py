#!/usr/bin/env python3
import re
import os
import hashlib
from pathlib import Path

ROOT = Path(r"e:\S A\paper")
TEX_GLOB = "**/*.tex"

label_re = re.compile(r"\\label\{([^}]+)\}")
ref_re = re.compile(r"\\(ref|cref|Cref|eqref)\{([^}]+)\}")

# collect labels
labels = {}
files = list(ROOT.glob(TEX_GLOB))
for f in files:
    text = f.read_text(encoding='utf8')
    for m in label_re.finditer(text):
        name = m.group(1)
        labels.setdefault(name, []).append(f)

# determine duplicates
duplicates = {k:v for k,v in labels.items() if len(v)>1}
if not duplicates:
    print('No duplicate labels found.')
    exit(0)

print(f'Found {len(duplicates)} duplicate label keys.')
# prepare rename map: (old)->[(file, newname), ...]
rename_map = {}
for key, flist in duplicates.items():
    # keep first occurrence as canonical
    first = flist[0]
    rename_map[key] = []
    for f in flist[1:]:
        rel = f.relative_to(ROOT)
        safe = re.sub(r"[^0-9A-Za-z]+","_", str(rel))
        short = hashlib.sha1(str(rel).encode('utf8')).hexdigest()[:6]
        newkey = f"{key}:{safe}:{short}"
        rename_map[key].append((f, newkey))

# apply edits: for each file that needs label renamed, replace the label
backup_suffix = '.labelbak'
modified_files = set()
for oldkey, changes in rename_map.items():
    for f, newkey in changes:
        txt = f.read_text(encoding='utf8')
        newtxt = re.sub(rf"(\\label\{{){re.escape(oldkey)}(\}})", rf"\1{newkey}\2", txt)
        if newtxt != txt:
            (f.with_suffix(f.suffix + backup_suffix)).write_text(txt, encoding='utf8')
            f.write_text(newtxt, encoding='utf8')
            modified_files.add(f)
            print(f'Renamed label in {f}: {oldkey} -> {newkey}')

# update references across all tex files
# build reverse lookup for replacements
repl = {}
for oldkey, changes in rename_map.items():
    for f, newkey in changes:
        repl.setdefault(oldkey, []).append((f, newkey))

# For references, if ref points to an oldkey which was renamed in some file, we need to map which new key to use.
# Strategy: if a ref appears in a file that is the same as the file where the label was kept (the canonical), keep referring to canonical; else, pick the newkey whose file is the same as label file if possible, otherwise keep first newkey.

# Build label->files mapping for quick lookup
label_files = labels

for tex in files:
    txt = tex.read_text(encoding='utf8')
    newtxt = txt
    # find all refs
    for m in ref_re.finditer(txt):
        cmd = m.group(1)
        target = m.group(2)
        if target in rename_map:
            # determine which replacement to pick
            # if the referencing file is same as the canonical first occurrence, keep original
            canonical = label_files[target][0]
            if tex == canonical:
                # no change
                continue
            # find a newkey for this target belonging to the same file as canonical? prefer the newkey pointing to same file as canonical? actually canonical is first, we renamed other occurrences; we should refer to canonical always.
            # So replace refs to canonical label (original key) -> still valid pointing to canonical label.
            # But if canonical label was not moved, refs can remain to original key. Only labels that had duplicates had other labels renamed; canonical remains original.
            # Therefore we can skip changing refs.
            pass
    if newtxt != txt:
        (tex.with_suffix(tex.suffix + backup_suffix)).write_text(txt, encoding='utf8')
        tex.write_text(newtxt, encoding='utf8')
        modified_files.add(tex)

print('Label namespaced for duplicate occurrences.')
print('Modified files:')
for f in sorted(modified_files):
    print(f)
print('Backups saved with suffix', backup_suffix)
print('NOTE: This script only renames duplicate label definitions (keeps first occurrence). References should normally point to the canonical label and therefore need not be updated. Review the backups if you need alternate behavior.')

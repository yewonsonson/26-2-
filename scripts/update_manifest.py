"""Refresh the repository file manifest after an intentional, reviewed change."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE = {'.git', '__pycache__', '.venv', 'venv', '.analysis_dependencies', '.pytest_cache',
           'data', 'outputs', 'repos', 'tmp', '.idea', '.vscode'}
ALLOWED = {'.md', '.py', '.sh', '.json', '.csv', '.png', '.txt'}


def main():
    rows = []
    for p in sorted(ROOT.rglob('*')):
        relative = p.relative_to(ROOT)
        if not p.is_file() or set(relative.parts) & EXCLUDE or p.name == 'repository_manifest.json':
            continue
        if p.suffix not in ALLOWED and p.name not in {'.gitignore', '.gitattributes'}:
            continue
        data = p.read_bytes()
        rows.append(dict(path=relative.as_posix(), bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
    (ROOT / 'repository_manifest.json').write_text(json.dumps(dict(schema_version=1,
        description='SHA256 of committed research archive files; this manifest excludes itself.', files=rows),
        ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'MANIFEST_UPDATED: {len(rows)} files')


if __name__ == '__main__':
    main()

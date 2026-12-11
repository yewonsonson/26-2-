"""Verify upload file bytes. This command does not import GPU libraries."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'package_manifest.json').read_text(encoding='utf-8'))
for name, info in manifest['files'].items():
    p = (root / name).resolve()
    assert p.is_relative_to(root), 'Unsafe package member'
    assert p.stat().st_size == info['bytes'], f'Upload size mismatch: {name}'
    assert hashlib.sha256(p.read_bytes()).hexdigest() == info['sha256'], f'Upload changed: {name}'
print('COMPLETION_PACKAGE_VERIFIED')

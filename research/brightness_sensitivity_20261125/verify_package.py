import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parent
manifest=json.loads((root/'package_manifest.json').read_text(encoding='utf-8'))
for name,info in manifest['files'].items():
    path=(root/name).resolve();assert path.is_relative_to(root)
    assert path.stat().st_size==info['bytes'] and hashlib.sha256(path.read_bytes()).hexdigest()==info['sha256'],name
print('BRIGHTNESS_SENSITIVITY_PACKAGE_VERIFIED')

"""Verify source and model integrity."""
import ast
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'RELEASE_MANIFEST.json').read_text())
for relative, digest in manifest['files'].items():
    path = root / relative
    assert path.is_file() and not path.is_symlink(), relative
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, relative
    if path.suffix == '.py':
        ast.parse(path.read_text(encoding='utf-8-sig'), filename=relative)
print(json.dumps({'status': 'PASS', 'files': len(manifest['files']),
                  'python_files': sum(p.endswith('.py') for p in manifest['files'])}))

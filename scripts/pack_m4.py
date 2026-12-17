"""Emit a pasteable shell block for a previously authenticated Bash session."""
from pathlib import Path
import base64
import hashlib
import json
import textwrap
import zlib

files = """scripts/m3_features.py scripts/validate_manifest.py scripts/validate_personas.py
scripts/audit_m4.py scripts/start_m4.sh scripts/submit_m4.sh
schemas/__init__.py schemas/constants.py schemas/models.py
utils/__init__.py utils/persona_loader.py utils/feature_dataset.py""".split()
data = json.dumps({n: Path(n).read_text() for n in files}).encode()
encoded = base64.b64encode(zlib.compress(data)).decode()
print("python - <<'M4_TRANSFER'")
print("from pathlib import Path")
print("import os, base64, zlib, hashlib, json")
print("data=zlib.decompress(base64.b64decode('''")
print(textwrap.fill(encoded, 76))
print("'''))")
print(f"if hashlib.sha256(data).hexdigest() != '{hashlib.sha256(data).hexdigest()}': raise ValueError('Transfer corrupted')")
print("root=Path(os.environ['PROJECT'])/'milestone4'")
print("(root/'scripts').mkdir(parents=True,exist_ok=True)")
print("for name, contents in json.loads(data).items():")
print("    (root/name).parent.mkdir(parents=True, exist_ok=True)")
print("    (root/name).write_text(contents)")
print("print('Transfer verified:',root)")
print("M4_TRANSFER")

"""Emit a pasteable shell block for a previously authenticated Bash session."""
from pathlib import Path
import base64
import hashlib
import json
import textwrap
import zlib

files = ["scripts/" + n for n in ("m3_features.py", "start_m3.sh", "submit_m3.sh")]
data = json.dumps({n: Path(n).read_text() for n in files}).encode()
encoded = base64.b64encode(zlib.compress(data)).decode()
print("python - <<'M3_TRANSFER'")
print("from pathlib import Path")
print("import os, base64, zlib, hashlib, json")
print("data=zlib.decompress(base64.b64decode('''")
print(textwrap.fill(encoded, 76))
print("'''))")
print(f"if hashlib.sha256(data).hexdigest() != '{hashlib.sha256(data).hexdigest()}': raise ValueError('Transfer corrupted')")
print("root=Path(os.environ['PROJECT'])/'milestone3'")
print("(root/'scripts').mkdir(parents=True,exist_ok=True)")
print("for name, contents in json.loads(data).items():")
print("    (root/name).write_text(contents)")
print("print('Transfer verified:',root)")
print("M3_TRANSFER")

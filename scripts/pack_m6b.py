"""Print a pasteable transfer for the existing authenticated shell."""
from pathlib import Path
import base64,hashlib,json,textwrap,zlib
files=['scripts/m6_labels.py','scripts/submit_m6b.sh','configs/track_a/reaction_policy.json',
       'schemas/__init__.py','schemas/models.py','schemas/constants.py']
data=json.dumps({f:Path(f).read_text() for f in files}).encode()
print("python - <<'M6B_TRANSFER'")
print("from pathlib import Path")
print("import os,base64,zlib,json,hashlib")
print("data=zlib.decompress(base64.b64decode('''")
print('\n'.join(textwrap.wrap(base64.b64encode(zlib.compress(data)).decode(),76)))
print("'''))")
print(f"if hashlib.sha256(data).hexdigest()!='{hashlib.sha256(data).hexdigest()}': raise ValueError('Corrupt transfer')")
print("""root=Path(os.environ['PROJECT'])/'milestone6'
for k,v in json.loads(data).items():
    (root/k).parent.mkdir(parents=True,exist_ok=True)
    (root/k).write_text(v)
print('M6B ready')
M6B_TRANSFER""")

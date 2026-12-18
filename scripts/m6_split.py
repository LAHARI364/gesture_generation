"""Validate the original pair assignment and describe listener generalization."""
from collections import Counter
from scripts.validate_manifest import expected_group, held_out

def audit_split(rows, expected=None):
    counts, val = Counter(), Counter()
    listeners = {'train':set(), 'val':set()}
    trained, protected = set(), set()
    for i, r in enumerate(rows):
        a,b,s = r['speaker_pkey'],r['listener_pkey'],r['group']
        if s != expected_group(a,b):
            raise ValueError(f'Hash assignment mismatch at row {i}')
        counts[s]+=1
        listeners[s].add(b)
        if s=='train':
            trained.update((a,b))
        else:
            protected.update(p for p in (a,b) if held_out(p))
            val['both' if held_out(b) and held_out(a) else
                'listener_only' if held_out(b) else 'speaker_only']+=1
    if protected & trained:
        raise ValueError('Held-out participant in training')
    if expected is not None and counts!=expected:
        raise ValueError(f'Row counts {dict(counts)} differ from {expected}')
    return dict(rows=dict(counts),val_by_held_out_role=dict(val),
                held_out_listener_rows=val['both']+val['listener_only'],
                held_out_listeners=sum(held_out(k) for k in listeners['val']),
                listener_overlap=len(listeners['val'] & listeners['train']),
                val_listeners_seen_in_any_train_role=len(listeners['val'] & trained),
                held_out_in_training=0)

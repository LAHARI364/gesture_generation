# M5B experimental motion adapter

Requires NumPy and scripts/m5_fk.py from M5A. Submit from PROJECT with
`sbatch milestone5/scripts/submit_m5b.sh --hands flat --axes native`.
Default pilot uses first 100 manifest pairs. Add --full only after calibration.
Each mode writes its own signature directory. Rerun identical arguments to
resume after timeout with unchanged source data. Avoid concurrent writers.
An invalid existing archive aborts the run. Move the identified file aside before retrying.
VERSION.txt describes the last completed extraction. Keep raw input immutable.

Each recording has one NPZ with seconds formatted to two decimals.
Each float32 [100,189] has a matching valid_<seconds> boolean [100].
Use only true frames. Exclude fully masked windows. Never interpret zeros as rest.
Use manifest role paths and splits unchanged. Invalid interpolation endpoints
invalidate the target. XYZ interpolation after FK uses (t0+i/25)*fps.
Facing uses first valid frame. Floor uses valid frames only.

Assumptions to check against Seamless reference renders before evaluation:
neutral shape, radians, metres for translation, Y up (native) or rotation
by pi around X (flip-yz), direct hand angles (flat) or model mean added (mean).
No fitted participant shapes. The 23 body slots use HeadEnd approximated by
head plus head-minus-neck, neck, left collar, spine1, spine2, then paired
shoulder/elbow/wrist/hand-mid chains, then paired hip/knee/ankle/foot/toe-end
chains. Toe ends use 40% of horizontal ankle-to-foot displacement beyond the
foot. Neither endpoint rule is calibrated. HandMid averages wrist and thumb,
index, ring and little bases. Each hand has thumb/index/middle/ring/little,
three joints plus a skinned tip. ConvoFusion anchors at HeadEnd, uses indices
18/13/9/5 for facing, wrist slots 7/11 and scale 3. No mm conversion for
metre inputs. Do not apply process_motion twice. Validate orientation, scale,
endpoint proxies and hand convention on real data before using FGD.

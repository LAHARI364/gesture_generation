import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
WAV2LIP_DIR = Path("/scratch/scratch26/24ec10047/gesture_project/tools/Wav2Lip")
SYNCNET_DIR = Path("/scratch/scratch26/24ec10047/gesture_project/tools/syncnet_python")
FFMPEG_BIN = "/home/apps/DL-CondaPy3.7-new/bin/ffmpeg"

sys.path.insert(0, str(SYNCNET_DIR))
from SyncNetInstance import SyncNetInstance


def extract_reference_faces(out_dir: Path, n_needed: int) -> list:
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4s = sorted(glob.glob("/scratch/scratch26/24ec10047/gesture_project/storage/data/seamless_splits/improvised/dev/0000/0000/*.mp4"))
    faces = []
    for i, mp4 in enumerate(mp4s):
        img_path = out_dir / f"ref_face_{i:02d}.png"
        if not img_path.exists():
            cap = cv2.VideoCapture(mp4)
            cap.set(cv2.CAP_PROP_POS_FRAMES, 25)
            ok, frame = cap.read()
            cap.release()
            if ok:
                cv2.imwrite(str(img_path), frame)
        if img_path.exists():
            faces.append(img_path)
        if len(faces) >= n_needed:
            break
    return faces


def main():
    os.environ["PATH"] = "/home/apps/DL-CondaPy3.7-new/bin:" + os.environ.get("PATH", "")
    out_base = Path("/scratch/scratch26/24ec10047/gesture_project/storage/outputs/baseline_b0")
    plan_dir = out_base / "plans"
    face_dir = out_base / "face_videos"
    ref_face_dir = out_base / "ref_faces"
    sync_work = out_base / "syncnet_work"
    face_dir.mkdir(parents=True, exist_ok=True)
    sync_work.mkdir(parents=True, exist_ok=True)
    (WAV2LIP_DIR / "temp").mkdir(exist_ok=True)

    clips = json.loads((REPO_DIR / "evaluation" / "phase0_eval_clips.json").read_text(encoding="utf-8"))
    ref_faces = extract_reference_faces(ref_face_dir, len(clips))
    assert ref_faces, "No reference face images found from seamless_splits mp4s!"

    # Load SyncNet once
    os.chdir(SYNCNET_DIR)
    s_model = SyncNetInstance()
    s_model.loadParameters(str(SYNCNET_DIR / "data" / "syncnet_v2.model"))

    class Opt:
        initial_model = str(SYNCNET_DIR / "data" / "syncnet_v2.model")
        batch_size = 20
        vshift = 15
        data_dir = str(sync_work)
        avi_dir = str(sync_work / "pyavi")
        tmp_dir = str(sync_work / "pytmp")
        work_dir = str(sync_work / "pywork")
        crop_dir = str(sync_work / "pycrop")

    lse_c_vals, lse_d_vals, per_clip = [], [], []
    rendered_faces = 0

    for idx, c in enumerate(clips):
        clip_tag = f"clip_{idx:02d}_{c['interaction']}_{c.get('listener_mode', 'UNK')}"
        plan_rec = json.loads((plan_dir / f"{clip_tag}.json").read_text(encoding="utf-8"))
        mode = plan_rec["reply_plan"]["mode"]
        audio_path = plan_rec["tts_audio_path"]
        ref_img = ref_faces[idx % len(ref_faces)]
        out_mp4 = face_dir / f"{clip_tag}_face.mp4"

        if mode == "SILENT":
            subprocess.run(
                [FFMPEG_BIN, "-y", "-loop", "1", "-i", str(ref_img), "-i", audio_path,
                 "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "mpeg4", "-q:v", "5",
                 "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out_mp4)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            rendered_faces += 1
            per_clip.append({"clip_tag": clip_tag, "mode": mode, "lse_c": None, "lse_d": None, "note": "SILENT"})
            print(f"[{idx + 1}/{len(clips)}] {clip_tag} -> SILENT static render", flush=True)
            continue

        # Run Wav2Lip post-hoc lip-sync
        subprocess.run(
            [sys.executable, str(WAV2LIP_DIR / "inference.py"),
             "--checkpoint_path", str(WAV2LIP_DIR / "checkpoints" / "wav2lip_gan.pth"),
             "--face", str(ref_img), "--audio", audio_path, "--outfile", str(out_mp4),
             "--static", "True", "--fps", "25"],
            cwd=str(WAV2LIP_DIR), check=True,
        )
        rendered_faces += 1

        # Run SyncNet face crop + evaluation
        subprocess.run(
            [sys.executable, str(SYNCNET_DIR / "run_pipeline.py"),
             "--videofile", str(out_mp4), "--reference", clip_tag, "--data_dir", str(sync_work)],
            cwd=str(SYNCNET_DIR), check=True,
        )
        crops = sorted(glob.glob(str(sync_work / "pycrop" / clip_tag / "0*.avi")))
        lse_c = lse_d = None
        if crops:
            os.chdir(SYNCNET_DIR)
            opt = Opt(); opt.reference = clip_tag
            _offset, conf, dists_npy = s_model.evaluate(opt, videofile=crops[0])
            mdist = np.mean(dists_npy, axis=0)
            lse_c = round(float(conf), 4)
            lse_d = round(float(np.min(mdist)), 4)
            lse_c_vals.append(lse_c)
            lse_d_vals.append(lse_d)
        per_clip.append({"clip_tag": clip_tag, "mode": mode, "text": plan_rec["reply_plan"]["text"], "lse_c": lse_c, "lse_d": lse_d})
        print(f"[{idx + 1}/{len(clips)}] {clip_tag} -> LSE-C={lse_c}, LSE-D={lse_d}", flush=True)

    res_path = REPO_DIR / "evaluation" / "baseline_b0_results.json"
    results = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
    results.update({
        "pipeline": "full_7step_b0_with_wav2lip_and_syncnet",
        "rendered_face_videos": rendered_faces,
        "spoken_clips_evaluated": len(lse_c_vals),
        "lse_c": round(float(np.mean(lse_c_vals)), 4) if lse_c_vals else None,
        "lse_d": round(float(np.mean(lse_d_vals)), 4) if lse_d_vals else None,
        "lse_note": "Computed via syncnet_python on Wav2Lip static-face renders for non-SILENT clips.",
        "face_videos_dir": str(face_dir),
        "per_clip_syncnet": per_clip,
    })
    res_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Updated baseline_b0_results.json:", json.dumps({k: results[k] for k in ("lse_c", "lse_d", "spoken_clips_evaluated", "rendered_face_videos")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
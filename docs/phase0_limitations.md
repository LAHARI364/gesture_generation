# Phase 0 (Baseline B0) Limitations & Known Failures

1. **Zero-shot Domain Mismatch (BEAT/DnD vs. Seamless Interaction):**
   Pretrained `beatdndspk_joints_rld_*` was trained on BEAT/DnD motion and audio; zero-shot predictions on Seamless Interaction show high error and weak audio-motion coupling.
2. **100-Frame vs. 128-Frame Mismatch:**
   Track A caches 4.0s windows (`100` frames at 25 fps), whereas ConvoFusion's VAE latent structure always decodes `128` frames (`5.12s`). Inputs are edge-padded `100 → 128` and outputs cropped `[:100]` for comparison.
3. **Prior `baseline_b0_results.json` Metric Bugs (Fixed in Phase 0):**
   - `FGD_ref: 57945001.1563` resulted from comparing unnormalized raw pixel keypoints (`boxes_and_keypoints:keypoints`) against ConvoFusion normalized `189`-dim outputs.
   - `LSE_D_ref` previously computed `pdist` (inter-clip diversity), and `LSE_C_ref` measured body velocity vs. audio envelope rather than SyncNet lip-sync.
4. **FGD Validity Pending:**
   `FGD` cannot be reported until `scripts/verify_b0_compat.py` confirms coordinate/scale compatibility with `baseline_convofusion/experiments/eval/archive/` and M5C's `flip-yz` / `flat` hand / estimated `HeadEnd` & toe proxies.
5. **Seven-Step Baseline Pipeline Components Still Needed for Full B0 Video Evaluation:**
   - **Speech Synthesis (Step 5 in B0):** `speech/tts_wrapper.py` is currently a stub (`tts` env with XTTS-v2 / StyleTTS2 not yet built on cluster).
   - **Photorealistic Rendering & Post-hoc Lip-Sync (Steps 6–7 in B0):** `render/renderer.py` currently relies on skeleton rendering (`matplotlib` + `ffmpeg`); photorealistic rendering (LivePortrait / GAGAvatar), Wav2Lip post-hoc lip-sync, and SyncNet LSE-C / LSE-D evaluation require dedicated `render` / `syncnet` environments and weights on PARAM Shakti.
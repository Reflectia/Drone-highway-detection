# CVAT import / review / export

Packages are built by `scripts/make_cvat_package.py` (one folder per video under `data/cvat_package/<split>/<video>/`).
Current labels: `data/labels_v3` (ensemble pseudo-labels). Test first, train after labeling finishes.

## 1. Create a task (once per video)
1. CVAT -> **Tasks -> + -> Create new task**. Name it after the video (e.g. `test_2836001`).
2. **Labels -> Add label**: name exactly `vehicle`, type **Rectangle**. (Exactly one label.)
3. **Select files -> My computer**: add that video's `images.zip`. Leave "Use cache" on. Submit.
   Do not tick any option that sorts or reorders frames: names are zero-padded and sort in time order.

## 2. Load the pseudo-labels
Open the task -> **Actions (task menu) -> Upload annotations** -> format **YOLO 1.1** -> choose
`yolo11_annotations.zip`.
If it complains, use format **CVAT 1.1** with `cvat11_annotations.zip` instead (same boxes).

## 3. Correct
Fix every frame: delete false boxes, add missed vehicles (small / far ones, motorcycles, trucks), split merged boxes.
Keep to the rule: **one box = one vehicle** (a motorcycle with its rider is one box). Be consistent between videos.
Then **Save**.

## 4. Export the corrected labels
Task menu -> **Export task dataset** -> format **YOLO 1.1**, **untick "Save images"** -> download the zip.
Then, from the project root:

    python scripts/from_cvat_export.py <export_video1.zip> <export_video2.zip> --split test

This writes `data/labels_cvat/test/*.txt` (the original labels are not touched) and warns about frames without labels.
Evaluate against the corrected labels with `python -m detector.evaluate ... --labels labels_cvat`.

## Notes
- Test frames: `13722963` is portrait 1080x1920, `2836001` is 1280x720 (not 1920x1080 despite its name).
- Not tested against a running CVAT (no instance available when this was written). The YOLO 1.1 layout follows the CVAT
  docs; the CVAT 1.1 xml is the fallback.

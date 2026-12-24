# Data, splits and distance estimation (sections 4-5)

> Section numbers are project-wide (see [README.md](README.md) for the map); references like "section 11.2" may point to another file.

## 4. Distance estimation (decisions)
- No FOV is known for any video and the files carry no camera metadata. **Assumed FOV: 74 deg along the longer image
  side, reference car length 4.5 m** (`configs/camera.json`, per-video overrides possible).
  Distance scales with the focal length, so a wrong FOV moves all distance bins.
- Chosen methods A+B+C+D:
  - **A** size-based bins (do not need the FOV)
  - **B** FOV sensitivity table (60 / 74 / 90 deg)
  - **C** oblique videos: distance = f * L / fitted_size(image row), a robust linear fit of box size vs row per video (class-agnostic)
  - **D** top-down videos (no size-vs-row trend): one distance per video = camera height from the median box size
- The fit uses the GT boxes of the video itself, so wrong or missing labels give wrong distances.
- **Per-video settings** in `configs/camera.json` (`videos: {<video id>: {...}}`): `fov_deg` (known FOV, kept in every row of
  the report; the 60/90 deg sweep only changes videos without it), `car_length_m`, and for top-down videos whose height changes:
  `time_window_s` (distance follows the median box size within +-N s of each frame) or `distance_m` (`[[t_s, metres], ...]`,
  known height over time, FOV-independent). Time = frame number in the file name / fps. **Set 2026-12-04:** `time_window_s: 2`
  for 3405804 and 8457857. On the corrected labels at 74 deg the distance then runs 59-119 m (3405804) and 47-210 m (8457857,
  so its last frames fall into the 200-400 m row), against one constant 87 m / 143 m before. Results produced before this
  change (sections 10 and 10.1) used one constant distance per top-down video.
- **View (top-down / oblique) is a setting too (2026-12-04):** `view: auto | topdown | oblique` per video in `configs/camera.json`
  (auto = decided from the labelled boxes with `oblique_min_r2` 0.25, `oblique_min_ratio` 1.5, `min_boxes` 30, `min_size_px` 3;
  the other two force it), and `distance_bins_m` (200, 400). **All six videos are set to `auto`; the list below is what the script
  decides on the corrected labels** (the report prints the live decision, "auto-detected" or "FORCED", for every video).
  This replaces the earlier hand-written classification: 8968356 and test 13722963 were assumed top-down, the script finds them oblique.
- Videos, view as decided by the script (R2 of size vs image row / size ratio 90th-10th percentile row):
  - 3405804: **top-down** (R2 0.00, ratio 1.1); one distance ~87 m, or 59-119 m with `time_window_s`
  - 8457857: **top-down** (R2 -0.01, ratio 1.1); ~143 m, or 47-210 m with `time_window_s`
  - 8968356: **oblique** (R2 0.46, ratio 1.8); weak trend, distance per image row (assumed top-down ~326 m before the labels were completed)
  - 5382494: **oblique** (R2 0.92, ratio 4.8), tiny far cars
  - test 13722963: **oblique by the script** (R2 0.94, ratio 1.6), but **top-down by eye** (the author's judgement); portrait 1080x1920, close range.
    Not forced: `view` stays `auto`. All its 490 GT land in 0-200 m; forcing `topdown` would give one distance per video and may change its bins.
  - test 2836001: **oblique** (R2 0.91, ratio 3.3), highway, long range; added to cover 200-400 m
  The distances in this list are at the assumed FOV.

## 5. Data and splits
- Layout: `data/train/*.mp4`, `data/test/*.mp4` (videos); `data/images/{train,test}` (frames);
  `data/labels/{train,test}` (YOLO txt, class 0); `runs/` (outputs); `weights/` (YOLOv8x, RT-DETR-L).
- **Train = 4 videos, test = 2 videos.** Splits are always **by video, never by frame** (frames 1/6 s apart are near duplicates).
- Validation during development: **2 runs, each trains on 3 videos and validates on the 4th**:
  - run 1: validate on **8457857** (top-down, the 0-200 m range at first, see above): `--val 8457857-hd_1920_1080_24fps`
    (labels of 8457857 look more complete than 3405804).
  - **Decision: 3405804 stays in TRAINING with its current (incomplete) labels.**
  - run 2: validate on **8968356** (oblique by the script, the 200-400 m range): `--val 8968356-hd_1920_1080_30fps`.
  - These runs are for choosing settings (threshold, epochs).
  Final model: train on all 4 train videos (`--val none`), then **run the test set once**.
- Test frames: 13722963 (184), 2836001 (58). New 2836001 video is added to the test set, to have all 0-400 m range for evaluation.

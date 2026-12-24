# Status and next steps (section 9)

> Section numbers are project-wide (see [README.md](README.md) for the map); references like "section 11.2" may point to another file.

## 9. Status and next steps
- Done: folders, frame extraction, ensemble labeling of all test + train frames (`data/labels_v3`), model/training/metrics/report
  code, CVAT packages for test and train (`data/cvat_package/`), **both test videos corrected** (`data/labels_cvat/test`).
  **All train and test labels are now manually corrected** (`data/labels_cvat/{train,test}`); `detector.train` and
  `detector.evaluate` read them by default (`--labels labels_cvat`). `data/labels/` holds stale v2 labels, ignore it.
- Done (validation stage): both validation folds (0-200 m: 8457857, 200-400 m: 8968356) for CenterNet cn050 / cn075 / cn100,
  FastestDet and the stride-8 FastestDet (section 10, 11); threshold tuning per fold (10.1, 11.1); **thresholds fixed as the
  average of the two folds** (11.2, written into `configs/experiment.yaml`); distance-bin tables of all runs refreshed with the
  latest camera/distance code (section 12, re-run with `python -m detector.evaluate`; the helper script was deleted).
- Done (final stage): **final FastestDet** trained on all train videos with no validation and evaluated on the test set: 60 epochs
  (`scripts/run_final_fastestdet.sh`, section 13) and, after the validation curves showed over-training, 15 epochs
  (`scripts/run_final_fastestdet_ep15.sh`, section 13.1, also scale 1.5 with the thresholds from 11.2). **The 15-epoch model at scale 1.0,
  thr 0.425 is the final model** (test AP50 0.231); the test set was opened twice, so this choice is slightly selected. Per-video
  results 13.2, summary 14, IoU 0.3 diagnostic 15, box-size check 16. Nothing was retuned on test.
- Done (write-up): results, assumptions (FOV 74 deg with the 60/90 deg sensitivity, 4.5 m car, camera/distance settings per video,
  incomplete-label caveats) are in the main `README.md` (Eval setup, Results). Note: test video 13722963 is top-down by eye, but the
  script decides oblique (section 4).
- Done (2026-12-24): box-size decode fix (`FastestDet.train_size`, was x1.25 too large at tile 640). Validation re-run for FastestDet (sections 10-12, thresholds
  re-tuned: 0.40 at scale 1.0, 0.50 at scale 1.5, set in `configs/experiment.yaml`). **Not yet re-run: the test results (13-16) and the per-epoch
  validation curves in 7.2**; the 15-epoch choice may need a second look.
- Next: see "What next" in the main `README.md` (false positives on test, box-size bias, long range, other architectures, complete
  the labels of 3405804 and 8968356).

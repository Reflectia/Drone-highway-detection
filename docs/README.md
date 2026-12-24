# Drone highway vehicle detection - project notes

Read this first. It records the task conditions, the constraints and the decisions already made.
Items marked **(assumption)** are not confirmed facts.

The notes are split by topic. Section numbers are kept from the original single file, so a reference such as
"section 11.2" is found with the table below.

| Sections | File | Contents |
|---|---|---|
| 1-3 | [01-task-and-constraints.md](01-task-and-constraints.md) | Task, constraints, metrics |
| 4-5 | [02-data-and-distance.md](02-data-and-distance.md) | Data, splits and distance estimation |
| 6 | [03-labeling.md](03-labeling.md) | Labeling |
| 7-8 | [04-model-and-training.md](04-model-and-training.md) | Model, training and environment |
| 9 | [status.md](status.md) | Status and next steps |
| 10-11 | [05-validation-and-thresholds.md](05-validation-and-thresholds.md) | Validation results and threshold tuning |
| 12-16 | [06-test-results.md](06-test-results.md) | Distance bins, test results and box-size checks |

Quick pointers:

- Final model and why: [05-validation-and-thresholds.md](05-validation-and-thresholds.md) 11.3; test result: [06-test-results.md](06-test-results.md) 13-14.
- Label quality and CVAT edits: [03-labeling.md](03-labeling.md) 6.3-6.4.
- Training settings, loss, augmentation: [04-model-and-training.md](04-model-and-training.md) 7.2.
- What is next: [status.md](status.md).

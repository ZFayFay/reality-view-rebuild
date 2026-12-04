# Pre-registration: a small rebuild of Tesla's Reality View on Waymo camera data

Written and committed before any data was downloaded or any model was trained.

## What is known and what is not

Tesla has published no paper, code or data for Reality View (FSD v15, November 2026). News reports of Elon Musk's posts on X say it is a diffusion model of about 1 billion parameters that takes the previous generated frame, adds noise, and denoises it into the next frames, conditioned on features from the car's cameras. I have not verified those posts myself. This project tests the reported recipe at small scale. It does not reproduce Tesla's model and cannot be compared with Tesla's output.

## Data

- Real data: Waymo Open Dataset, Perception v2 (cameras, lidar, 3D box labels), under its non-commercial license.
- Train on segments from the training split. Validation segments, sorted by name: the first 20% are dev (all tuning), the rest are test (scored once).
- The number of segments is set by one rule before training: as many as fit in 150 GB of disk, same ratio of train to validation as the dataset.
- Frames are used at 5 Hz (every second frame). This is a choice to halve compute.
- A few of my own Tesla dashcam clips are used only for an unscored demo video. Tesla cameras differ from Waymo's, so that demo may look poor. It is exploratory and is not part of any hypothesis.

## Target: the true overhead image

For each frame, lidar points are colored with the camera pixels they project to, then drawn from above on a 128 x 128 grid of 0.3 m cells centered on the car (38.4 m square). Cells with no lidar point are masked and never scored.

## Models (about 50 million parameters each, same camera encoder, same number of training steps)

- Regression: predicts the overhead image directly (L2 loss).
- Diffusion: conditioned on camera features and the previous overhead frame (clean previous frame in training). 32 sampling steps.
- Diffusion with the fix: same, but the previous frame is corrupted with random noise during training and the model is told the noise level (the noise-augmentation idea from GameNGen, Valevski et al. 2024).
- Training steps are set by a speed check so each model trains in at most 8 hours on an M1 Max.

## How models are scored

- Rollout: on each test segment the model generates every frame from the cameras and its own previous output, never the true previous frame. The first frame uses a blank previous frame.
- Image error: mean absolute error on unmasked cells.
- Object reader: a small network trained on true overhead images to mark vehicle footprints from the 3D box labels. It is trained and frozen before any generator is scored. A read vehicle matches a labeled one (with at least 5 lidar points) if their centers are within 2 m.
  - Hallucination rate: read vehicles with no match, per frame, minus the same count on the true images.
  - Recall: share of labeled vehicles that are read, compared with the same on the true images.
- Pedestrians and cyclists are reported as secondary. At 0.3 m per cell they may be too small to read.
- Intervals: paired bootstrap over test segments, 2,000 draws, 95%. Diffusion models are trained with 2 seeds; results are averaged.

## Hypotheses and pass rules

- H1. Diffusion shows more of the real vehicles than regression: recall higher by at least 3 points, interval above 0.
- H2. Diffusion invents more vehicles than regression: hallucination rate higher, interval above 0.
- H3. Feeding back its own frames makes plain diffusion drift: image error in the last 5 seconds of a segment is at least 20% higher than in seconds 1 to 5.
- H4. The fix cuts that late-minus-early gap by at least 50%, and its error in seconds 1 to 5 is no more than 5% worse than plain diffusion.
- H5. The fix lowers the hallucination rate in the last 5 seconds by at least 25%.
- H6. Sampling with 4 steps instead of 32 costs little: image error within 5% and recall within 2 points. (This is a step-count test, not Tesla's reported mean-flow method.)

## Checks fixed in advance

By seed; day vs night segments; by ego speed (below and above 5 m/s); reader accuracy on true images; results with the true previous frame (teacher forcing) for reference.

Anything added after seeing results will be labeled post-hoc.

## Addendum, December 3, 2026 (before the full download; only one probe segment had been inspected for its file layout)

The project is also meant as a framework for other cars: anyone with several cameras and their positions should be able to run it. Three additions follow from that.

- The camera encoder gets no camera identity. Each image patch is tagged with the direction of its viewing ray in the car's frame, computed from the camera calibration, so a different set of cameras can be plugged in with a calibration file.
- During training each example keeps a random non-empty subset of the five Waymo cameras.
- H7. The model still works with fewer cameras: using only the three front cameras (front, front-left, front-right), image error on the cells those cameras can see (cells whose true color came from one of them) is at most 10% higher than with all five cameras, for the diffusion model with the fix.

What this can and cannot claim: H7 tests fewer cameras on the same car. It does not test a different car. The Tesla clips (NATIX dataset, if its license allows) are an unscored demo of a different car. The model is not real-time; frames per second on the laptop will be reported as measured.

## Addendum 2, December 3, 2026 (before the full download; one probe segment had been processed to test the code)

On the probe segment a single lidar sweep colored only about 15% of the overhead cells. The true overhead image is therefore built from more than one sweep: colored lidar points that lie outside every labeled object box are also taken from the kept frames within 1 second before and after, moved into the current frame with the recorded car poses. Points inside labeled object boxes (vehicles, pedestrians, cyclists) come from the current frame only, so moving things are not smeared. Scoring rules and hypotheses are unchanged.

Segments: the first 200 training and the first 50 validation segments by name (about 150 GB, the dataset's own train to validation ratio). Validation segments 1 to 10 are dev, 11 to 50 are test.

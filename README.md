# TKD-Kick3 Demo

Standalone Streamlit demo. Upload a video, runs MediaPipe Pose + an LSTM
checkpoint trained on the open TKD-Kick3 dataset to detect **front / roundhouse
/ axe kicks only**. Other movements (side, back, hook, standing, walking) are
intentionally left unlabeled -- the model was never trained on them.

Separate from the `taekwondo-ai` project: different feature format (13
MediaPipe landmarks, raw pixel coords, 52-D pos+velocity, 96-frame uniform
resample) than `taekwondo-ai`'s own pipeline (16 landmarks, hip-centered,
torso-normalized, 64-D).

## Setup

```bash
bash setup.sh
source .venv/bin/activate
streamlit run app.py
```

## Provenance

- Checkpoint: `models/sample_lstm_uniform_seed0.pt`, LSTM/uniform-alignment,
  75.3% +/- 2.3% validation accuracy (3-class).
- Source dataset/code: TKD-Kick3, Zenodo DOI `10.5281/zenodo.20390892`,
  CC BY 4.0. Paper: "Recognition and Explainable Quantitative Evaluation of
  Fundamental Taekwondo Kicks from Smartphone Videos" (MDPI Sensors).
- Preprocessing code in `model.py` is adapted verbatim from the dataset's
  own `train_kick3_baselines.py` so inference matches training exactly.

## How it works

1. MediaPipe Pose extracts 13 landmarks (nose, shoulders, elbows, wrists,
   hips, knees, ankles) per frame as raw pixel coordinates.
2. A sliding window (~1.2s, 0.3s stride) is classified by the LSTM.
3. A label is drawn only after one leg is raised to about hip height and the
   confidence is above 70%. The name and best score then stay for 2 seconds. Otherwise the person is not highlighted. An unknown
   kick can still be mislabeled, because the model only knows 3 classes.


## ref
https://pmc.ncbi.nlm.nih.gov/articles/PMC13416710/

https://zenodo.org/records/20390892

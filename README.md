# voice-lab

Renders expressive voice-overs with Chatterbox on GitHub Actions, so a weak laptop never runs the model.

Push a script to `jobs/` on the `lab` branch; the `render` workflow renders every line and attaches the WAVs plus `report.json` as the `audio` artifact.

Script format:

```
ref: none, refs/af_heart.wav
seed: 7
[hype] Line spoken with high energy.
[calm exaggeration=0.2] Line with a mood preset and an override.
```

Moods: neutral, calm, hype, urgent, serious, sad, whisper. Overrides: `exaggeration`, `cfg_weight`, `temperature`. `ref` lists reference voices to clone (`none` uses the model's default voice); every line renders once per reference.

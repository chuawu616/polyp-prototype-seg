# Follow-up runs (checkpoint selected on a 10 % validation split)

> **Round 1, lab server (Sep 2026).** Rebuilt by `python tools/summarize_runs.py docs/results/verification/followup_logs/server`
> from the copied `train.log` files. Trained with the refactored code as it was then: the structure loss of the TA
> baseline (edge weighting inactive) for *both* `linear` and `proto_fb88`, and superpixels still grouped across the
> images of a batch in `pseudo_sp50` / `pseudo_sp800`. Round 2 (Nov 2026, another machine, both issues handled):
> [`verification/followup_runs.md`](verification/followup_runs.md) and [`verification.md`](../verification.md) §5.

| run | best epoch (of) | val Dice | CVC-ClinicDB | Kvasir | CVC-300 | CVC-ColonDB | ETIS-LaribPolypDB | in | out | **test mDice** | finished |
|---|---|---|---|---|---|---|---|---|---|---|---|
| linear_s0 | 43 (100) | 0.9343 | 0.9320 | 0.9218 | 0.8890 | 0.8030 | 0.7789 | 0.9269 | 0.8237 | **0.8649** | yes |
| linear_s1 | 69 (100) | 0.9323 | 0.9231 | 0.9187 | 0.8800 | 0.7961 | 0.7692 | 0.9209 | 0.8151 | **0.8574** | yes |
| linear_s2 | 83 (100) | 0.9336 | 0.9366 | 0.9205 | 0.8869 | 0.7879 | 0.7844 | 0.9285 | 0.8197 | **0.8633** | yes |
| proto_fb88_s0 | 93 (100) | 0.9380 | 0.9217 | 0.9201 | 0.8859 | 0.7969 | 0.7800 | 0.9209 | 0.8209 | **0.8609** | yes |
| proto_fb88_s1 | 25 (100) | 0.9340 | 0.9345 | 0.9194 | 0.8866 | 0.8132 | 0.8023 | 0.9269 | 0.8341 | **0.8712** | yes |
| proto_fb88_s2 | 38 (100) | 0.9362 | 0.9271 | 0.9151 | 0.8781 | 0.8044 | 0.7662 | 0.9211 | 0.8162 | **0.8582** | yes |
| pseudo_sp50 | 28 (30) | 0.9238 | 0.9071 | 0.9114 | 0.8908 | 0.7894 | 0.7362 | 0.9093 | 0.8055 | **0.8470** | yes |
| pseudo_sp800 | 29 (30) | 0.9227 | 0.9149 | 0.9018 | 0.8784 | 0.7531 | 0.7627 | 0.9083 | 0.7980 | **0.8422** | yes |
| v0_ppd_corrected | 70 (100) | 0.9296 | 0.8988 | 0.9102 | 0.8950 | 0.7937 | 0.7583 | 0.9045 | 0.8156 | **0.8512** | yes |
| v0_ppd_original | 70 (100) | 0.9281 | 0.9228 | 0.9087 | 0.8799 | 0.7700 | 0.7402 | 0.9157 | 0.7967 | **0.8443** | yes |

Groups aggregate finished runs only.

| group | n | val Dice | in-domain | out-of-domain | **test mDice** |
|---|---|---|---|---|---|
| linear | 3 | 0.9334 ± 0.0010 | 0.9254 ± 0.0040 | 0.8195 ± 0.0043 | **0.8619 ± 0.0039** |
| proto_fb88 | 3 | 0.9361 ± 0.0020 | 0.9230 ± 0.0034 | 0.8237 ± 0.0092 | **0.8634 ± 0.0069** |
| pseudo_sp50 | 1 | 0.9238 | 0.9093 | 0.8055 | **0.8470** |
| pseudo_sp800 | 1 | 0.9227 | 0.9083 | 0.7980 | **0.8422** |
| v0_ppd_corrected | 1 | 0.9296 | 0.9045 | 0.8156 | **0.8512** |
| v0_ppd_original | 1 | 0.9281 | 0.9157 | 0.7967 | **0.8443** |

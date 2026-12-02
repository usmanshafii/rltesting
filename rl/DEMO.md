# Demo simulator (M4-05)

Plays the same episode for several policies side by side, so the audience can see where each camera head looks,
how evidence builds up to the confirmation threshold, and which policy catches the drone. It needs only the project's
requirements (`rl/requirements-rl.txt`: numpy, matplotlib, Pillow; torch only to run trained checkpoints).

## One command

```
python -m rl.scripts.demo --story
```

opens a window with the default line-up (Bayes search, plain PPO, teacher-guided PPO) on a test episode where the
guided student confirms the drone and plain PPO misses it, although the deployed cameras had its signal. Keys: space
play/pause, left/right one step, up/down speed, r restart.

Before the demo, save backups that play on any laptop without Python:

```
python -m rl.scripts.demo --story -n 3 --out rl/runs/demo/story.html   # a self-contained player (browser)
python -m rl.scripts.demo --story -n 3 --out rl/runs/demo/story.gif    # for slides
python -m rl.scripts.demo --story --out rl/runs/demo/story.mp4         # needs ffmpeg
python -m rl.scripts.demo --story --out rl/runs/demo/story.png         # last frame, for a slide
```

and record once, replay anywhere (no torch needed to replay):

```
python -m rl.scripts.demo --story -n 3 --save-log rl/runs/demo/story.json --out rl/runs/demo/story.gif
python -m rl.scripts.demo --log rl/runs/demo/story.json
```

## Trained models

Copy the project's shared `models/` folder (one `<run tag>/model.pt` per run) to `rl/runs/ppo/` or `models/` at
the repo root, or point at it with `--models DIR` or `RL_MODELS=DIR`. Then name policies by run tag:

```
python -m rl.scripts.demo --policies bayes2 ppo:f_symmetric_s2 "Guided student=ppo:g_priv_s2" --episode 91223
python -m rl.scripts.demo --policies raster bayes2 ppo:f_symmetric_s2 ppo:f_gated_s2 --story --better f_gated
```

Policy names: `raster`, `bayes2`, `bayes4` (confirms on all four cameras: a non-deployable reference), `random`,
`ppo:<run tag>`, a path to a `model.pt`, `standin-guided`. `Label=name` sets the column title. A teacher checkpoint
(privileged inputs) is shown with a "training only" note: it is never a deployed result.

Missing checkpoints in the default line-up are replaced by stand-ins whose titles are red and start with
"STAND-IN", so the demo runs before training ends. `standin-guided` is Bayes search that also reads the training-only
maps: it is for rehearsing only, not a result.

## Story episodes

`--story` takes the test-set rows that training writes (`rl/results/ppo/<arm>_s<seed>_test.csv`), ranks the drone
episodes by how much more often `--better` (default `g_priv`) confirms than `--worse` (default `f_symmetric`) over the
run seeds, keeps only drones the deployed cameras could confirm (observability class `dwell` or `at_once`: their photons
reach RGB or uncooled LWIR; class `never` is left out), and then re-plays each candidate with the checkpoints on screen,
keeping those where the better one confirms and the worse one misses. `--list-story` prints the ranking.

## What is on screen

Per column (one policy, same episode, same clock):

- **Sky sector**, 60 x 15 deg in 12 x 3 cells, day or night, with cloud cells. Warm cells: the deployed evidence (RGB
  + uncooled LWIR CUSUM) as a share of the threshold A. Frames: uncooled LWIR solid cyan, RGB dashed white (day only),
  cooled LWIR and MWIR dotted (training-only cameras). Yellow dashed square: the cell the policy is heading for. Yellow
  triangle and trail: the drone (ground truth, for the audience). Green star: confirmation; red cross: false one.
- **Evidence maps**: deployed (what the policy sees) and the two training-only cameras (what the teacher and the
  privileged critic see in training). The yellow box marks the drone's cell.
- **Detection probability per frame** of the drone in each camera: the bar is this step (0 when the drone is outside
  that camera's frame), the tick is the best it would be with the head on the drone's cell at the best zoom. A tick
  above zero on RGB or LWIR means the deployed cameras have the drone's photons: a miss is then the policy's.
- **Evidence in the drone's cell over time** against A; green shading marks the steps where the deployed cameras could
  confirm the drone (the gate flag o, Filter 2).

The viewer runs the environment with the privileged cameras on to draw them. That cannot change the deployed cameras or
the confirmation (separate random streams), so every episode ends as in the evaluation runner
(`tests/rl/test_viewer.py`).

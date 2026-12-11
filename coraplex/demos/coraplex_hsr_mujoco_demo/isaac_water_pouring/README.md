# HSR pours water: CRAM plan in MuJoCo, water in Isaac Sim

The robot's plan runs with MuJoCo physics; Isaac Sim replays the recorded motion with a PhysX particle fluid in the cup and renders it.

1. **Record the run** (repository environment):
   `RECORD=r16.npz SQUEEZE=0.02 SPHERES=16 RADIUS=0.012 ./run.sh r16.json`
   For the slip failure: `WET_FINGERS=1 FRICTION=0.025 SQUEEZE=0.02 SPHERES=16 RADIUS=0.012`.
2. **Export the scene to USD**: `python export_usd.py r16.mjb scene_r16.usda`
3. **Replay in Isaac Sim 6.2** (its own Python 3.12 venv, clean environment):
   `env -u PYTHONPATH -u AMENT_PREFIX_PATH -u LD_LIBRARY_PATH ~/isaacsim_env/bin/python replay_isaac.py r16.npz scene_r16.usda frames_r16 [spacing] [render every]`
   Needs an RTX GPU; 10k particles use about 4.4 GB.
4. **Compose the video** (Isaac Sim venv, has imageio-ffmpeg):
   `FULL_HD=1 python compose_video.py frames_r16 r16.json r16.npz pour.mp4`
   A failed run gets an end card with the diagnosis and its causal graph (`graph.py`, Graphviz).

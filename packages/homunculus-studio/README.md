# homunculus-studio

Embodiment-agnostic 3D point-space & joint-space Oracle Studio for `homunculus`.

- Drives **any** `homunculus` embodiment (`panda`, `ur5e`, absorbed `so101` / `lite6`, custom `./my-rig`, `--backend my_motion.py:robots`, or a remote `--target http://...` service) directly through `homunculus.Runtime` as the sole motion authority.
- Composes any embodiment rig into any MuJoCo task `scene.xml` via `MjSpec.attach()` (`--scene`, `--mount`).
- Packs compiled `MjModel` meshes, textures, primitives, collision hulls, and deformables directly for Three.js without XML or OBJ parsing.
- Supports bit-exact `mjSTATE_INTEGRATION` checkpoint DAG rewinding & branching when hosted in authoring mode.
- Exports pure `homunculus` CLI oracle scripts (`oracle.sh`) and structured traces (`actions.jsonl`, plus contrastive datasets when `TaskHooks` perturbations are used).

## Usage

```bash
# Install into the homunculus plugin overlay (or `uv sync --package homunculus-studio` in a workspace checkout)
homunculus absorb studio

# Launch on any built-in or absorbed rig
homunculus studio panda
homunculus studio lite6

# Compose any embodiment into a specific task scene
homunculus studio lite6 --scene ./tasks/peg_insert/scene.xml --hooks ./tasks/peg_insert/hooks.py:PegHooks

# Use your own movement-abstraction backend file
homunculus studio --backend ./my_motion.py:robots

# Attach to an already-running homunculus service (including physical hardware)
homunculus studio --target http://127.0.0.1:8766
```

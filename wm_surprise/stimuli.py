from __future__ import annotations

import numpy as np
import torch

from .common import CONDITIONS, grouped_split, official_imports, write_json


def make_env():
    official_imports()
    from stable_worldmodel.envs.two_room.env import TwoRoomEnv
    return TwoRoomEnv(render_mode="rgb_array", render_target=False)


def valid_position(env, position):
    radius = float(env.variation_space["agent"]["radius"].value.item())
    low = env.BORDER_SIZE + radius + 1
    high = env.IMG_SIZE - low
    return bool(np.all(position >= low) and np.all(position <= high) and env._constrain_agent_not_in_wall(position))


def jump_position(env, rng, expected, previous, previous_observed, magnitude, block_bound):
    """Reject invalid states and trajectories where the jump could look normally reachable."""
    angles = rng.uniform(0, 2 * np.pi, 512)
    for angle in angles:
        candidate = expected + magnitude * np.array([np.cos(angle), np.sin(angle)])
        # Keep the object in the same room: no second type of anomaly (wall crossing).
        axis = 0 if env.wall_axis == 1 else 1
        same_room = (candidate[axis] < env.WALL_CENTER) == (expected[axis] < env.WALL_CENTER)
        if (same_room and valid_position(env, candidate)
                and np.linalg.norm(candidate - previous_observed) > block_bound + 1
                and np.linalg.norm(candidate - previous) > block_bound / 5 + 1):
            return candidate.astype(np.float32)
    raise RuntimeError("Could not sample a valid jump; resample the base trajectory")


def generate_pair(protocol, trajectory_seed):
    rng = np.random.default_rng(trajectory_seed)
    env = make_env()
    # Sample both rooms and a range of legal starting positions; all other geometry is fixed.
    for attempt in range(100):
        env.reset(seed=trajectory_seed + attempt)
        if valid_position(env, env.agent_position.numpy()):
            break
    else:
        raise RuntimeError("Cannot find legal initial state")
    initial = env.agent_position.numpy().copy()
    goal = env.target_position.numpy().copy()
    # Piecewise constant random velocity; store every micro action in chronological order.
    actions = np.repeat(rng.uniform(-1, 1, (protocol.frames - 1, 2)), protocol.frame_skip, axis=0).astype(np.float32)
    speed = float(env.variation_space["agent"]["speed"].value.item())
    micro_bound = np.sqrt(2) * speed
    block_bound = protocol.frame_skip * micro_bound
    base_states = [initial]
    base_pixels = [env.render()]
    for action in actions:
        env.step(action)
        base_states.append(env.agent_position.numpy().copy())
        base_pixels.append(env.render())
    base_states = np.stack(base_states)
    if np.any(np.linalg.norm(np.diff(base_states, axis=0), axis=1) > micro_bound + 1e-4):
        raise RuntimeError("Official environment produced a step exceeding its bound; resample")
    event = protocol.event_frame * protocol.frame_skip
    target = jump_position(env, rng, base_states[event], base_states[event - 1],
                           base_states[event - protocol.frame_skip], protocol.jump_pixels, block_bound)
    env._set_state(initial)
    env._set_goal_state(goal)
    anomalous_states = [initial]
    anomalous_pixels = [env.render()]
    for step, action in enumerate(actions, start=1):
        env.step(action)
        if step == event:
            env._set_state(target)
        anomalous_states.append(env.agent_position.numpy().copy())
        anomalous_pixels.append(env.render())
    env.close()
    anomalous_states = np.stack(anomalous_states)
    base_pixels = np.stack(base_pixels)[::protocol.frame_skip]
    anomalous_pixels = np.stack(anomalous_pixels)[::protocol.frame_skip]
    # A fixed RGB permutation applied to EVERY frame; no transient color event at the jump.
    perm = list(protocol.color_permutation)
    pixels = np.stack([base_pixels, anomalous_pixels, base_pixels[..., perm], anomalous_pixels[..., perm]])
    states = np.stack([base_states, anomalous_states, base_states, anomalous_states])
    block_actions = actions.reshape(protocol.frames - 1, protocol.frame_skip * 2)
    return {"pixels": pixels, "states": states, "actions": block_actions,
            "raw_actions": actions, "goal": goal,
            "jump_micro_displacement": float(np.linalg.norm(anomalous_states[event] - anomalous_states[event - 1])),
            "jump_block_displacement": float(np.linalg.norm(anomalous_states[event] - anomalous_states[event - protocol.frame_skip])),
            "micro_bound": float(micro_bound), "block_bound": float(block_bound)}


def generate_dataset(protocol, output, phase):
    from pathlib import Path
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Dataset already exists: {output}. Use a new output directory.")
    # Disjoint seed namespaces prevent pilot trajectories from entering formal test data.
    phase_offset = {"smoke": 1_000_000, "pilot": 2_000_000, "formal": 3_000_000}[phase]
    seeds = np.random.SeedSequence([protocol.seed, phase_offset]).generate_state(protocol.trajectories, dtype=np.uint32)
    ids = np.array([f"{phase}_{i:05d}" for i in range(protocol.trajectories)])
    splits = np.full(len(ids), "pilot", dtype="U10") if phase == "pilot" else grouped_split(ids, protocol)
    records = []
    for i, (tid, seed, split) in enumerate(zip(ids, seeds, splits)):
        for attempt in range(100):
            actual_seed = (int(seed) + attempt * 1000) % (2**32 - 1000)
            try:
                pair = generate_pair(protocol, actual_seed)
                break
            except RuntimeError:
                if attempt == 99:
                    raise
        filename = f"{tid}.npz"
        np.savez_compressed(output / filename, **pair)
        records.append({"trajectory_id": str(tid), "seed": actual_seed, "split": str(split), "file": filename,
                        "jump_micro_displacement": pair["jump_micro_displacement"],
                        "jump_block_displacement": pair["jump_block_displacement"]})
        if (i + 1) % 10 == 0 or i == 0:
            print(f"Generated {i + 1}/{len(ids)} paired trajectories", flush=True)
    manifest = {"phase": phase, "protocol": protocol.to_dict(), "conditions": CONDITIONS,
                "action_alignment": "actions[k] contains 5 micro actions leaving pixels[k] toward pixels[k+1]",
                "color_transform": "fixed RGB channel permutation applied to the entire clip",
                "records": records}
    write_json(manifest_path, manifest)
    return manifest

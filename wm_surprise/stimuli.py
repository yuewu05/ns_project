from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import grouped_split, official_imports, write_json


def make_env():
    official_imports()
    from stable_worldmodel.envs.two_room.env import TwoRoomEnv
    return TwoRoomEnv(render_mode="rgb_array", render_target=False)


def valid_position(env, position):
    radius = float(env.variation_space["agent"]["radius"].value.item())
    low = env.BORDER_SIZE + radius + 1
    high = env.IMG_SIZE - low
    return bool(np.all(position >= low) and np.all(position <= high) and env._constrain_agent_not_in_wall(position))


def jump_direction(env, rng, expected, magnitudes):
    """One direction per base trajectory, valid for every magnitude (same room, legal position)."""
    axis = 0 if env.wall_axis == 1 else 1
    for angle in rng.uniform(0, 2 * np.pi, 512):
        unit = np.array([np.cos(angle), np.sin(angle)])
        targets = [expected + m * unit for m in magnitudes if m > 0]
        # Same room: the anomaly is a jump, not a second anomaly type such as a wall crossing.
        if all(valid_position(env, t) and (t[axis] < env.WALL_CENTER) == (expected[axis] < env.WALL_CENTER)
               for t in targets):
            return float(angle)
    raise RuntimeError("Could not sample a jump direction valid for all magnitudes; resample the base trajectory")


def rollout(env, initial, goal, actions, frame_skip, event=None, target=None):
    """Replay the action sequence from the same state; optionally replace the state after micro step `event`."""
    env._set_state(initial)
    env._set_goal_state(goal)
    states, pixels = [initial.copy()], [env.render()]
    for step, action in enumerate(actions, start=1):
        env.step(action)
        if step == event:
            env._set_state(target)
        states.append(env.agent_position.numpy().copy())
        if step % frame_skip == 0:
            pixels.append(env.render())
    return np.stack(states), np.stack(pixels)


def generate_trajectory(protocol, trajectory_seed):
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
    # Piecewise constant random velocity; every micro action is stored in chronological order.
    actions = np.repeat(rng.uniform(-1, 1, (protocol.frames - 1, 2)), protocol.frame_skip, axis=0).astype(np.float32)
    speed = float(env.variation_space["agent"]["speed"].value.item())
    micro_bound = np.sqrt(2) * speed
    block_bound = protocol.frame_skip * micro_bound
    base_states, base_pixels = rollout(env, initial, goal, actions, protocol.frame_skip)
    if np.any(np.linalg.norm(np.diff(base_states, axis=0), axis=1) > micro_bound + 1e-4):
        raise RuntimeError("Official environment produced a step exceeding its bound; resample")
    event = protocol.event_frame * protocol.frame_skip
    expected = base_states[event]
    angle = jump_direction(env, rng, expected, protocol.magnitudes)
    unit = np.array([np.cos(angle), np.sin(angle)])
    states, pixels = [], []
    for magnitude in protocol.magnitudes:
        if magnitude == 0:
            s, p = base_states, base_pixels
        else:
            s, p = rollout(env, initial, goal, actions, protocol.frame_skip, event,
                           (expected + magnitude * unit).astype(np.float32))
        states.append(s)
        pixels.append(p)
    env.close()
    states, pixels = np.stack(states), np.stack(pixels)
    # A fixed RGB permutation applied to EVERY frame; no transient color event at the jump.
    perm = list(protocol.color_permutation)
    versions = protocol.versions()
    return {
        "pixels": np.concatenate([pixels, pixels[..., perm]]),
        "micro_states": np.concatenate([states, states]),
        "observed_states": np.concatenate([states, states])[:, ::protocol.frame_skip],
        "color": np.array([c for c, _ in versions], dtype=np.int8),
        "magnitude": np.array([m for _, m in versions], dtype=np.float32),
        "actions": actions.reshape(protocol.frames - 1, protocol.frame_skip * 2),
        "raw_actions": actions, "goal": goal, "jump_angle": np.float32(angle),
        "expected_event_position": expected.astype(np.float32),
        "jump_micro_displacement": np.linalg.norm(states[:, event] - states[:, event - 1], axis=1).astype(np.float32),
        "jump_block_displacement": np.linalg.norm(states[:, event] - states[:, event - protocol.frame_skip], axis=1).astype(np.float32),
        "micro_bound": np.float32(micro_bound), "block_bound": np.float32(block_bound),
    }


def generate_dataset(protocol, output, phase):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Dataset already exists: {output}. Use a new output directory.")
    # Disjoint seed namespaces keep pilot trajectories out of formal data.
    phase_offset = {"smoke": 1_000_000, "pilot": 2_000_000, "formal": 3_000_000}[phase]
    seeds = np.random.SeedSequence([protocol.seed, phase_offset]).generate_state(protocol.trajectories, dtype=np.uint32)
    ids = np.array([f"{phase}_{i:05d}" for i in range(protocol.trajectories)])
    splits = np.full(len(ids), "pilot", dtype="U10") if phase == "pilot" else grouped_split(ids, protocol)
    records = []
    for i, (tid, seed, split) in enumerate(zip(ids, seeds, splits)):
        for attempt in range(100):
            actual_seed = (int(seed) + attempt * 1000) % (2**32 - 1000)
            try:
                clip = generate_trajectory(protocol, actual_seed)
                break
            except RuntimeError:
                if attempt == 99:
                    raise
        filename = f"{tid}.npz"
        np.savez_compressed(output / filename, **clip)
        records.append({"trajectory_id": str(tid), "seed": actual_seed, "split": str(split), "file": filename,
                        "jump_angle": float(clip["jump_angle"]),
                        "jump_block_displacement": clip["jump_block_displacement"].tolist(),
                        "exceeds_block_bound": (clip["jump_block_displacement"] > clip["block_bound"]).tolist()})
        if (i + 1) % 10 == 0 or i == 0:
            print(f"Generated {i + 1}/{len(ids)} base trajectories", flush=True)
    manifest = {"phase": phase, "protocol": protocol.to_dict(),
                "versions": [{"color": c, "magnitude": m} for c, m in protocol.versions()],
                "action_alignment": "actions[k] contains 5 micro actions leaving pixels[k] toward pixels[k+1]",
                "jump": "state moved by `magnitude` pixels from the action-determined position after micro step event_frame*frame_skip",
                "color_transform": "fixed RGB channel permutation applied to the entire clip",
                "records": records}
    write_json(manifest_path, manifest)
    return manifest

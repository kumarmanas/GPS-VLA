"""Build the episode map (episodes.json) of a preprocessed RoboMME dataset: epis_idx -> raw H5 episode.

`scripts/build_dataset.py` writes meta/episodes.json itself. This script is for a preprocessed root that was
downloaded without one. Episodes are matched on the first execution frame (pixels, prompt and state), so the
result does not depend on the file order the preprocessor used.

    python scripts/build_episode_map.py --raw data/robomme_data_h5 --processed data/robomme_preprocessed_data \
        --output data/robomme_preprocessed_data/meta/episodes.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

import h5py
import numpy as np

TASKS = ('PickXtimes BinFill SwingXtimes StopCube VideoUnmask ButtonUnmask '
         'VideoUnmaskSwap ButtonUnmaskSwap PickHighlight VideoRepick VideoPlaceButton '
         'VideoPlaceOrder MoveCube InsertPeg PatternLock RouteStick').split()


def fingerprint(prompt, image):
    return prompt.lower(), hashlib.sha256(np.asarray(image).tobytes()).hexdigest()


def text(value):
    value = np.asarray(value).reshape(-1)[0]
    return value.decode() if isinstance(value, bytes) else str(value)


def index_episodes(raw, processed):
    catalog = {}
    for path in sorted(raw.glob('record_dataset_*.h5')):
        task = path.stem.removeprefix('record_dataset_')
        if task not in TASKS:
            raise ValueError(f'Unknown task {task}')
        with h5py.File(path, 'r') as f:
            for name in sorted(f, key=lambda n: int(n.removeprefix('episode_'))):
                ep = f[name]
                count = sum(k.startswith('timestep_') for k in ep)
                lo, hi = 0, count
                while lo < hi:
                    mid = (lo+hi)//2
                    if bool(ep[f'timestep_{mid}/info/is_video_demo'][()]):
                        lo = mid+1
                    else:
                        hi = mid
                start = lo
                if start == count:
                    raise ValueError(f'No execution: {path}:{name}')
                obs = ep[f'timestep_{start}/obs']
                prompt = text(ep['setup/task_goal'][()]).lower()
                state = np.concatenate([obs['joint_state'][()], obs['gripper_state'][()][:1]]).astype(np.float32)
                key = fingerprint(prompt, obs['front_rgb'][()])
                catalog.setdefault(key, []).append(dict(task=task, raw_path=str(path), raw_episode=name, prompt=prompt,
                                    exec_start=start, num_frames=count, first_state=state.tolist()))
        print(f'Indexed raw {task}', flush=True)
    total = json.loads((processed/'meta/stats.json').read_text())['execution_samples']
    episodes, sample, next_local = [], 0, {}
    while sample < total:
        with (processed/f'data/{sample}.pkl').open('rb') as f:
            datum = pickle.load(f)
        key = fingerprint(datum['prompt'], datum['image'])
        # The builder sorts local episode IDs within each task file. Identical
        # initial scenes (e.g. PatternLock) are disambiguated by that verified
        # within-file order, not the unspecified task-file iteration order.
        matches = [m for m in catalog[key] if int(m['raw_episode'].split('_')[1]) == next_local.get(m['task'], 0)]
        if len(matches) != 1:
            raise ValueError(f'Cannot unambiguously map processed sample {sample}')
        match = matches[0]
        catalog[key].remove(match)
        if not catalog[key]:
            del catalog[key]
        next_local[match['task']] = next_local.get(match['task'], 0)+1
        episode = int(datum['epis_idx'].item())
        assert episode == len(episodes), (episode, len(episodes))
        assert int(datum['step_idx'].item()) == int(datum['exec_start_idx'].item()) == match['exec_start']
        np.testing.assert_array_equal(datum['state'], np.asarray(match.pop('first_state'), np.float32))
        end = sample + match['num_frames'] - match['exec_start']
        with (processed/f'data/{end-1}.pkl').open('rb') as f:
            last = pickle.load(f)
        assert int(last['epis_idx'].item()) == episode
        assert int(last['step_idx'].item()) == match['num_frames']-1
        episodes.append(dict(**match, episode=episode, first_sample=sample, end_sample=end))
        sample = end
    assert sample == total and not catalog
    return episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True, help="directory with record_dataset_<Task>.h5")
    parser.add_argument("--processed", type=Path, required=True, help="preprocessed dataset root (data/, meta/)")
    parser.add_argument("--output", type=Path, required=True, help="episodes.json to write")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Preserve the existing map: {args.output}")
    episodes = index_episodes(args.raw, args.processed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(episodes, indent=2))
    print(f"Wrote {len(episodes)} episodes to {args.output}")


if __name__ == "__main__":
    main()

"""Export only cached physical costs and group metadata needed to replay ranking."""

import numpy as np

from icml27.reliability import DEST, panel


def main():
    for split, start in (("calibration", 73000), ("evaluation", 75000)):
        data = panel(start)
        path = DEST / f"{split}_labels.npz"
        fields = {
            "costs": np.stack([r[5] for r in data]),
            "resets": np.array([r[0] for r in data]),
            "scale": np.array([r[6] for r in data]),
            "tasks": np.array([r[1] for r in data]),
        }
        if path.exists():
            with np.load(path, allow_pickle=False) as f:
                for k, v in fields.items():
                    np.testing.assert_array_equal(f[k], v)
        else:
            np.savez_compressed(path, **fields)
        print(split, len(data), path)


if __name__ == "__main__":
    main()

# The frame groups to learn and score frame interpolation on, from the deblur scripts' runs
# of Tears of Steel (../blur-train/find_motion.py's runs.json: 32 frames each, every fifth
# shot held out for testing).
#
#   python groups.py
#
# Writes ROOT/interp/groups.json and ROOT/interp/pairs.txt (the frame pairs whose flow is
# wanted, both ways, for `sharpsight flow-test --pairs`).
#
# Two kinds of group, from the film's 24 fps frames:
#   three frames, a b c: the middle one predicted from a and c, at t = 1/2 (a gap of two
#   frames, 83 ms: twice what 24 fps on a 60 Hz screen asks, so scores read low);
#   four frames, a b c d: b and c predicted from a and d, at t = 1/3 and 2/3.
import json, os

ROOT = os.environ.get("BLUR_TRAIN_DIR", "blur-train-data")


def main():
    runs = json.load(open(os.path.join(ROOT, "runs.json")))
    out = os.path.join(ROOT, "interp")
    os.makedirs(out, exist_ok=True)
    groups, pairs = [], set()
    for first, n, *rest in runs:
        test = bool(rest[-1])
        # Threes every third frame, fours every fourth: overlapping little, so each frame's
        # predicted about once.
        for k in range(0, n - 2, 3):
            a, c = first + k, first + k + 2
            groups.append({"run": first, "test": test, "a": a, "b": c, "targets": [[a + 1, 0.5]]})
            pairs |= {(a, c), (c, a)}
        for k in range(1, n - 3, 4):
            a, d = first + k, first + k + 3
            groups.append({"run": first, "test": test, "a": a, "b": d, "targets": [[a + 1, 1 / 3], [a + 2, 2 / 3]]})
            pairs |= {(a, d), (d, a)}
    json.dump(groups, open(os.path.join(out, "groups.json"), "w"))
    with open(os.path.join(out, "pairs.txt"), "w") as f:
        for a, b in sorted(pairs):
            f.write(f"{a} {b}\n")
    tests = [g for g in groups if g["test"]]
    print(f"{len(groups)} groups ({len(tests)} held out), {sum(len(g['targets']) for g in groups)} frames to predict, "
          f"{len(pairs)} flow pairs")


if __name__ == "__main__":
    main()

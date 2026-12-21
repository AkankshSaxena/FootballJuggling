"""List and verify the loaded G1 articulation in simulation order."""
import argparse
from _runtime import inspect_robot

def check(bodies, joints):
    links = ["torso_link", "pelvis"]
    required = []
    for side in ("left", "right"):
        links.extend(f"{side}_{name}_link" for name in (
            "hip_pitch", "knee", "ankle_roll", "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow"))
        required.extend(f"{side}_{name}_joint" for name in (
            "hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"))
    missing = sorted((set(links) - set(bodies)) | (set(required) - set(joints)))
    if missing or len(joints) != 29:
        raise ValueError(f"Expected 29 joints, found {len(joints)}. Missing names: {missing}")

def show(args, robot, sim):
    for label, names in (("Bodies", robot.body_names), ("Joints", robot.joint_names)):
        print(f"\n{label} ({len(names)})")
        for i, name in enumerate(names):
            print(f"{i:3d}  {name}")
    check(robot.body_names, robot.joint_names)
    print("G1 task names and joint count passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    inspect_robot(parser.parse_args(), show)

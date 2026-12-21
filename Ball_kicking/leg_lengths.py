"""Measure link-origin distances on a fixed-base G1 in two poses."""
import argparse
import math
from _runtime import inspect_robot


def measure(args, robot, sim):
    import torch
    sides = ("left", "right") if args.side == "both" else (args.side,)
    knees = {s: robot.joint_names.index(f"{s}_knee_joint") for s in sides}
    d = robot.data
    for side, i in knees.items():
        lo, hi = d.joint_pos_limits[0, i].tolist()
        if not lo <= 0 <= hi:
            raise ValueError(f"{side} zero knee outside limits [{lo}, {hi}]")
        print(f"{side} knee limits [{lo:.4f}, {hi:.4f}] rad")
    print("side   pose       knee_deg  hip-knee  knee-ankle  hip-ankle  (m)")
    for pose in ("default", "zero_knee"):
        q = d.default_joint_pos.clone()
        if pose == "zero_knee":
            q[:, list(knees.values())] = 0
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        robot.set_joint_position_target(q)
        for _ in range(args.steps):
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(sim.get_physics_dt())
        for side, i in knees.items():
            ids = [robot.body_names.index(f"{side}_{name}_link") for name in ("hip_pitch", "knee", "ankle_roll")]
            hip, knee, ankle = d.body_pos_w[0, ids]
            lengths = torch.stack([(hip-knee).norm(), (knee-ankle).norm(), (hip-ankle).norm()]).tolist()
            angle = math.degrees(float(d.joint_pos[0, i]))
            if not all(math.isfinite(x) and x > 0 for x in lengths):
                raise ValueError(f"Invalid link distances {lengths}")
            print(f"{side:6} {pose:10} {angle:8.2f} " + " ".join(f"{v:10.4f}" for v in lengths))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--side", choices=["left", "right", "both"], default="both")
    parser.add_argument("--steps", type=int, default=60)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    inspect_robot(args, measure)

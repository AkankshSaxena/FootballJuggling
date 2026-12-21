# Football juggling on the Unitree G1

**Goal** · Keep a football airborne for 25 seconds using alternating feet, with no rail, artificial floor or scripted leg command at inference.

The earlier H1 policy could sustain a right-foot rally. The next challenge is to send the ball somewhere the *other* foot can reach while the kicking leg returns to support. This project trains a 29-DOF G1 with PPO in Isaac Lab. It first teaches the weight transfer, then rewards the strike, then removes the ball constraints.

**Current state** · Stage 1 is enabled. The new policy has no reported rollout result yet. The clips below come from the previous G1 training runs. Use them to compare behavior as you retrain.

[Stage-by-stage curriculum](docs/Curriculum.txt) · [Environment settings](Ball_kicking/kick_env_cfg.py) · [Reward code](Ball_kicking/kick_rewards.py) 

## What changed and why

| Design choice | H1 | Earlier G1 | Current G1 and intended benefit |
|---|---|---|---|
| Success criterion | Sustained free ball on one foot | Alternation bonus and commanded kicks | Track valid left/right contacts, then score alternation and the ball's position at apex. One strong leg alone cannot maximize both. |
| Swing | Hip-to-ankle arc | Track ankle XYZ, including lateral drift | Measure thigh and shin independently. The knee can lead the strike and briefly retract while the shin extends. |
| Timing | Stage-specific motion shaping | 1.2 s cycle, 0.8 s swing | 0.6 s per foot. The first assisted contact is timed for 0.4 s and the next for 1.0 s. |
| Ball cue | Stage 1 ball overhead | Overhead cue followed by scripted lateral shifts | A visible, non-colliding ball starts at kicking height. Continuous lateral travel makes the next side observable. |
| Balance | Stay upright during the rally | Any grounded foot earned support credit, including two | Reward exactly one supporting foot. Penalize crossed ankles and fast descents while allowing moderate torso lean. |
| Flight | Apex height band | Fixed height band and horizontal tracking | Smooth height reward plus a centre crossing when Y is free. The robot can reposition within kicking range. |

These are design hypotheses. A fair comparison uses the same episode length and free-ball conditions, then reports results across seeds. A rail-assisted sequence cannot establish free-ball success.

## One kick in 30 control steps

| Time | Robot | Ball |
|---|---|---|
| 0–0.25 s | Raise thigh toward 35°. Keep shin near vertical. | Starts 0.37 m forward and 0.085 m to either side. |
| 0.25–0.40 s | Extend shin. Thigh tracking relaxes, then returns to 35°. | With contact enabled and Y pinned, the ball is on the striking side at 0.40 s. |
| 0.40–0.60 s | Increase the default-pose reward gradually. Slow the descending foot near the ground. | From Stage 2, lateral transfer starts at 0.40 s. |
| 0.70–1.00 s | Opposite leg rises and extends. | Crosses the centre at 0.70 s and reaches the opposite side at 1.00 s. |

The Stage 1 cue waits until 0.50 s to move. The rail follows elapsed time even if a kick misses. Once the rail is removed, only the strike determines where the ball travels.

**Why a 0.66 m apex?** For equal contact heights and 0.60 s of ballistic flight, launch speed is about 2.94 m/s. From a 0.22 m centre height, the predicted apex is 0.22 + 2.94² / (2 × 9.81) ≈ 0.66 m. Drag, contact height and timing change the actual result.


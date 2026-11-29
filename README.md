# Analytical fastener policy

The entry point is `perception.policy:TrackedPolicy`. It uses the two side
camera views and joint positions to estimate the fixture and loose parts.
It tracks a grasped part from the measured palm pose until release.
The placement skills use gripper and height feedback to check grasps and
search for a seat when an insertion stops high.

## Submit in EngineExchange

| Field | Value |
| --- | --- |
| GitHub repository | `https://github.com/Ice-Citron/Reality-Check-Hackathon` |
| Git revision | `analytical-policy` or its commit SHA |
| Hugging Face model | `https://huggingface.co/RA-1-618/reality-check-perception-stage-a` |
| Model revision | `13631ecf6b2e85646c40c991c931914030c29078` |

The judge mounts the model at `/weights`. The policy loads the Stage A and
side-camera crop checkpoints from `/weights/perception`. All motion and pose
code runs offline in the contestant image. [Pinned model snapshot](https://huggingface.co/RA-1-618/reality-check-perception-stage-a/tree/13631ecf6b2e85646c40c991c931914030c29078)

## How the policy selects a skill

`synth/tasks/` holds the part identities, instruction phrases and ordered
goals for each supported task. Public task IDs select their task directly.
For a task with multiple variants or an unfamiliar ID, the policy matches
the instruction to a stored phrase. An unmatched instruction produces a
stationary, open-gripper action.

The implementation comes from the team's `perception/` and `synth/`
packages at commit `6b6aa958a089718976c073d8ce805d144504109f`. The two
public task configurations retain the instructions and goals published in
the contestant pack. The remaining configurations come from team practice
tasks. The robot model uses the published UR12e link and palm dimensions.

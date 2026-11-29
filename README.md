# Analytical fastener policy

The entry point is `perception.policy:TrackedPolicy`. It uses the two side
camera views and joint positions to estimate the fixture and loose parts.
It tracks a grasped part from the measured palm pose until release.
The placement skills use gripper and height feedback to check grasps and
search for a seat when an insertion stops high.

## Submit in EngineExchange

| Field | Value |
| --- | --- |
| GitHub repository | `https://github.com/Sahanave/Reality-Check-Hackathon` |
| Git revision | The commit SHA of this policy |
| Hugging Face model | `https://huggingface.co/Sahana16/rc-analytical-weights` |
| Model revision | `8b6f6850f31cbb4d3a9df3cec149ce4263255d0d` |

The judge mounts the model at `/weights`. The policy loads the Stage A and
side-camera crop checkpoints from `/weights/perception` and the optional text-only
GPT-OSS 20B text model from `/weights/lm`. It loads on CUDA and uses BF16
dequantization for A100. All inference runs offline in the contestant image.
[Pinned model snapshot](https://huggingface.co/Sahana16/rc-analytical-weights/tree/8b6f6850f31cbb4d3a9df3cec149ce4263255d0d)

## How the policy selects a skill

The rule parser translates instructions into a small JSON vocabulary of part
kinds, size or position selectors, seat types and execution order. The optional
text model is called only if the rules miss or more than one detected assignment
fits. Its output must be a valid goal-spec JSON object. It can narrow
ambiguous goals but cannot override constraints the rules
already identified. The existing `synth/tasks/` phrase lookup is the final fallback.
The policy resolves the goals against parts found during a clear-arm scan and
uses the matching parts' sizes to choose fixture seats. The text model neither
sees camera images nor emits robot actions. Without a supported instruction or
a detected target, the policy holds with the gripper open.

The implementation comes from the team's `perception/` and `synth/`
packages at commit `6b6aa958a089718976c073d8ce805d144504109f`. The two
public task configurations retain the instructions and goals published in
the contestant pack. The remaining configurations come from team practice
tasks. The robot model uses the published UR12e link and palm dimensions.

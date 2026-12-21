---
name: noca-voice-ingress
description: Local voice ingress on the operator host with microphone capture and speech-to-text transcription. Call voice_listen for spoken instructions or clarifications, and call voice_confirm for fail-closed spoken confirmation and human approval before sensitive, destructive, or irreversible actions.
---

# noca-voice-ingress

Use this skill to collect spoken input and fail-closed human approval from the operator through the host-placed `noca-voice-ingress` MCP relay.

## Privacy Boundary

- Raw audio capture and microphone access run **strictly on the operator host** via the host-placed MCP server.
- Never attempt to access audio devices, open microphones, install audio drivers, or record audio inside the sandbox or VM.
- Only transcribed text and structured confirmation decisions are returned to the agent over MCP.

## Tool Selection

This relay intentionally exposes only two tools:

- `voice_listen(prompt, timeout_seconds=15)` — Use to clarify ambiguous instructions, gather missing parameters, or collect free-form spoken operator input. Returns a `TranscriptResult` object with `text`, `duration_ms`, `inference_ms`, and `timed_out`.
- `voice_confirm(action_summary, timeout_seconds=15)` — Use before any irreversible, destructive, privileged, external-facing, or sensitive action (such as deleting files, pushing changes, deploying, overwriting configs, or modifying secrets). Returns a `ConfirmResult` object with `decision` and `raw_transcript`.

## Prompt Hygiene

- Keep every spoken prompt short, concrete, and unambiguous for spoken readback.
- For `voice_confirm`, state the exact action, target, and material parameters in one concise sentence.
- Avoid long logs, raw diffs, markdown tables, or multi-question bundles in a single spoken prompt.

## Fail-Closed Confirmation Handling

`voice_confirm` uses an exact single-word spoken grammar (`approve`, `confirm`, `yes` to approve; `deny`, `reject`, `no`, `cancel` to deny). Handle every returned `decision` strictly:

- `decision == "approve"` — Proceed with the exact summarized action.
- `decision == "deny"` — Abort immediately. Do not execute the action or substitute a workaround.
- `decision == "ambiguous"` — Allow **at most one** clearer re-prompt with `voice_confirm`. If the second call does not return `decision == "approve"`, abort immediately.
- `decision == "timeout"` — Abort immediately. Never treat silence or a timeout as approval.

Do not bypass `voice_confirm` using `voice_listen` for authorization, and do not reinterpret free-form phrases such as `"sure"`, `"maybe"`, or `"do not approve"` as approval.

## Verification

Before reporting completion of any voice-confirmed action, cite the recorded `voice_confirm` tool output showing `decision == "approve"`, including the exact `action_summary` that was confirmed and the returned `raw_transcript`. If no recorded `voice_confirm` output shows `decision == "approve"`, the action must not be executed and must be reported as unconfirmed or aborted.

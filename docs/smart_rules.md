# Smart Rule Capability and Limits

Smart Rules are deterministic filters over event candidates produced by the
installed vision pipeline. Natural language is used to draft a rule; it does
not teach a detector a new visual concept or create a new event detector.

## Event types currently emitted

The temporal engine currently emits candidates for:

- Restricted-zone entry (attributed to the triggering restricted zone)
- Possible item-to-bag or pocket movement
- Unattended bag, backpack, or box
- Possible fall
- Shelf interaction
- Zone dwell (requires contiguous stay inside a configured camera zone polygon)
- Hand raised / waving (pose upper-body wrist-above-shoulder keypoints or VideoMAE action label)
- Jumping (vertical leap-and-landing bounding-box arc or VideoMAE action label)
- Running / fast movement (sustained high horizontal speed or VideoMAE action label)
- Possible physical altercation (VideoMAE action predictions)
- Custom observable actions (`custom_action`, filtered by `watched_actions` / `keywords` against VideoMAE clip labels and temporal cues)

These candidates depend on supported detector classes, tracking, configured
camera zones, sampled frames, and loaded pose/action models (RTMPose ONNX for
hand-raise keypoints and VideoMAE for clip-level actions). Many action cues are
heuristics or experimental pretrained outputs; rule filters only trigger on
signals the active models actually observe. A rule can narrow events by camera,
zone, schedule, target class, watched object, watched action, and evidence keywords.

## Drafting and approval

Natural-language interpretation must resolve to a supported event and any
named camera (`Camera #N`, `CAM-...`) or configured zone (`zone_...`) must exist. Unclear or unresolved requests are rejected and not saved
as global rules. Rules start as drafts. Editing any rule configuration field (including schedule, zone, target class, or conditions) creates a new
version and returns it to draft so an administrator can review and activate
the changed behavior.

## Extending coverage

To support a new use case, add or fine-tune a model or temporal detector,
define the evidence and uncertainty it produces, map that output to an event
category, and only then expose the event type in the rule parser and schema.
Evaluate the behavior against representative camera footage, including
negative examples, before enabling it operationally. An LLM can help translate
user wording into supported predicates, but should not invent capabilities.

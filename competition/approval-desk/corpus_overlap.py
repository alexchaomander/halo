"""Local custody checks. No prompts, references or held identifiers leave this comparison."""

from difflib import SequenceMatcher

from evaluate_inkling import render_prompt
from rollout_compiler import build_turns


def normalize(value):
    return " ".join(value.casefold().split())


def fields(suite, tokenizer):
    requests, notes, prompts, registers = set(), set(), set(), set()
    for _, turn, _, messages, _ in build_turns(suite).values():
        requests.add(normalize(turn["request"]))
        notes.update(normalize(record["note"]) for record in turn["evidence"])
        registers.add(normalize(messages[-1]["content"]))
        prompts.add(normalize(render_prompt(tokenizer, messages)))
    return {"requests": requests, "notes": notes, "prompts": prompts, "register_prompts": registers}


def similar_pairs(training, protected):
    """A longest common subsequence bounds SequenceMatcher's disjoint matching blocks."""
    exact = len(training & protected)
    near = 0
    for right in protected:
        matcher = SequenceMatcher(None, "", right, autojunk=False)
        masks = {}
        for i, char in enumerate(right):
            masks[char] = masks.get(char, 0) | (1 << i)
        for left in training:
            if left == right:
                continue
            matcher.set_seq1(left)
            if matcher.real_quick_ratio() < 0.85 or matcher.quick_ratio() < 0.85:
                continue
            # Bit-parallel LCS length. Only prune when even an optimal alignment falls short.
            bits = 0
            for char in left:
                combined = bits | masks.get(char, 0)
                bits = combined & ~(combined - ((bits << 1) | 1))
            if 40 * bits.bit_count() >= 17 * (len(left) + len(right)) and matcher.ratio() >= 0.85:
                near += 1
    return {"exact": exact, "near": near}


def audit_overlap(training, protected, tokenizer):
    source = fields(training, tokenizer)
    result = {}
    for label, suite in protected.items():
        other = fields(suite, tokenizer)
        # Development and pilot share the training system policy verbatim. Compare
        # their rendered case text separately. Held also gets the full native prompt check.
        result[label] = {
            name: similar_pairs(values, other[name])
            for name, values in source.items()
            if label == "held" or name != "prompts"
        }
    return result

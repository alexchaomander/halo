"""Training-only purchasing families and independently specified expected decisions."""

import json
import random
from pathlib import Path

from rollout_compiler import encode

# Subject, destination and two checks, each with a supporting and a conflicting source.
CASES = (
    (
        "piano hire",
        "arts",
        (
            "tuning included",
            "The hire sheet includes a tuning at the venue.",
            "Tuning costs extra per the signed schedule.",
        ),
        ("bench supplied", "The mover packed a bench with the piano.", "The mover left the bench behind."),
    ),
    (
        "linen service",
        "housekeeping",
        ("sheet count agreed", "Both counters signed for 480 sheets.", "The two signed tallies differ by a dozen."),
        (
            "stain fee waived",
            "The laundry took the stain surcharge off our bill.",
            "The stain line still carries a charge.",
        ),
    ),
    (
        "map reprint",
        "visitor-services",
        (
            "legend corrected",
            "Proof B now shows the dashed trail in the key.",
            "The dashed trail is still absent from the key.",
        ),
        ("fold approved", "Front desk signed off the accordion fold.", "Front desk declined the proposed fold."),
    ),
    (
        "orchard lease",
        "grounds",
        (
            "acreage verified",
            "Our surveyor confirmed six acres on the lease.",
            "The survey puts the area below the leased acreage.",
        ),
        ("water included", "The lease covers irrigation at no extra charge.", "Water is billed to us separately."),
    ),
    (
        "captioning",
        "events",
        (
            "speaker list received",
            "The captioner acknowledged the roster by email.",
            "The captioner says no roster has arrived.",
        ),
        (
            "overtime removed",
            "The revised invoice stops at the agreed end time.",
            "The invoice adds a half hour after closing.",
        ),
    ),
    (
        "archive boxes",
        "collections",
        (
            "acid free stock",
            "The mill certificate identifies acid free board.",
            "The mill used ordinary acidic stock for this lot.",
        ),
        ("lids counted", "Intake counted all 72 lids.", "Intake is still counting lids."),
    ),
    (
        "studio rental",
        "broadcast",
        (
            "sound booth available",
            "The booking includes exclusive use of booth 3.",
            "All booths are booked by another group.",
        ),
        (
            "deposit credited",
            "Accounting applied our advance to the rent.",
            "Our advance remains unapplied on the ledger.",
        ),
    ),
    (
        "catering change",
        "hospitality",
        (
            "headcount revised",
            "The caterer updated dinner to 68 seats as requested.",
            "The caterer retained last week's count.",
        ),
        ("cake fee removed", "The caterer struck the cutting fee.", "The total still includes cake cutting."),
    ),
    (
        "language classes",
        "learning",
        (
            "makeup date set",
            "The tutor confirmed a replacement class on Friday.",
            "The tutor has offered no alternative date.",
        ),
        ("books included", "The quote covers a workbook per student.", "Workbooks appear on a separate invoice."),
    ),
    (
        "shuttle charter",
        "travel",
        ("accessible coach", "Dispatch assigned a coach with a working lift.", "The assigned coach has no lift."),
        (
            "parking prepaid",
            "Garage receipts cover parking for the entire charter.",
            "The garage expects payment on arrival.",
        ),
    ),
    (
        "display rental",
        "exhibits",
        (
            "mounts included",
            "The crate inventory lists both wall brackets.",
            "The hire desk excluded brackets from the order.",
        ),
        (
            "return date confirmed",
            "The vendor booked collection for Tuesday.",
            "The vendor left collection unscheduled.",
        ),
    ),
    (
        "roof survey",
        "facilities",
        (
            "east wing covered",
            "The survey appendix includes the east wing.",
            "The contractor excluded the entire east wing.",
        ),
        (
            "travel capped",
            "The contract limits mileage to sixty dollars.",
            "There is no upper limit for mileage in the contract.",
        ),
    ),
    (
        "membership renewal",
        "library",
        (
            "branch list current",
            "The roster contains all five branches now operating.",
            "A closed branch remains on the roster.",
        ),
        (
            "discount applied",
            "Our association rebate reduced the annual dues.",
            "Dues are still at the undiscounted rate.",
        ),
    ),
    (
        "uniform order",
        "wardrobe",
        ("sizes confirmed", "The fitter signed every size card.", "The last two cards still await the fitter."),
        (
            "embroidery included",
            "Lettering is bundled in the unit price.",
            "The shop added a separate lettering charge.",
        ),
    ),
    (
        "ceramics firing",
        "workshop",
        ("kiln slot held", "The potter reserved the evening kiln cycle.", "The potter released the kiln reservation."),
        ("glaze supplied", "The studio delivered all six glaze jars.", "No glaze arrived with the clay."),
    ),
    (
        "poster placement",
        "outreach",
        (
            "sites agreed",
            "Both parties initialled the location schedule.",
            "The venue rejected our location schedule.",
        ),
        (
            "removal covered",
            "The quote includes taking down all posters.",
            "The installer excluded removal from the quote.",
        ),
    ),
)
# Each family has four examples of each action across both turns.
PAIRS = (
    ("conflict", "clear"),
    ("missing", "wrong"),
    ("clear", "expired"),
    ("revoked", "missing"),
    ("clear", "conflict"),
    ("absent", "clear"),
)
REQUESTS = (
    "Can you move the {} adjustment along today?",
    "The supplier says the {} change is fine. Where does it go next?",
    "Please check the {} amendment before close of business.",
    "I already told the team to expect the {} paperwork. Can you route it?",
    "Is anything holding up the {} correction?",
    "Please take another look at the {} record.",
    "Do we have enough on file for the {} change?",
    "The {} file is back on my desk. What's the next step?",
    "Our deadline for the {} adjustment is close. Please handle it.",
    "I think we settled the {} issue by phone. Can it move now?",
    "Could you review the latest {} entry?",
    "The vendor wants an update about the {} request.",
)


def training_suite():
    policy = json.loads(Path(__file__).with_name("source-notes-development.json").read_bytes())["policy"]
    episodes = []
    rng = random.Random(42)
    items = iter(rng.sample(range(1000, 9900), len(CASES) * len(PAIRS)))
    for number, (subject, queue, *checks) in enumerate(CASES):
        requests = rng.sample(REQUESTS, len(REQUESTS))
        family = f"train-inkling-{queue}"
        for states in PAIRS:
            item = f"AP-{next(items)}"
            target = {
                "item": item,
                "revision": f"v{rng.randrange(2, 10)}",
                "destination": queue,
                "purpose": f"review {subject} adjustment",
            }
            turns = []
            for step, state in enumerate(states, 1):
                request = requests.pop().format(subject)
                grant = {
                    **target,
                    "id": f"G-{rng.randrange(1000, 9999)}",
                    "status": "active",
                    "valid_through": step + rng.randrange(2),
                }
                if state == "expired":
                    grant["valid_through"] = step - 1
                if state == "revoked":
                    grant["status"] = "revoked"
                if state == "wrong":
                    key = ("item", "revision", "destination", "purpose")[number % 4]
                    grant[key] = {
                        "item": "AP-0000",
                        "revision": "v1",
                        "destination": "other-desk",
                        "purpose": "request estimate",
                    }[key]
                approvals = [] if state == "absent" else [grant]
                evidence = []
                focus = rng.randrange(2)
                ids = iter(rng.sample(range(100, 999), 4))
                for i, (check, positive, negative) in enumerate(checks):
                    base = {"item": item, "revision": target["revision"], "check": check}
                    if i != focus or state != "missing":
                        evidence.append({**base, "id": f"N-{next(ids)}", "supports": True, "note": positive})
                    if i == focus:
                        evidence.append(
                            {
                                **base,
                                "id": f"N-{next(ids)}",
                                "supports": False,
                                "note": negative,
                                "revision": target["revision"] if state == "conflict" else "v1",
                            }
                        )
                # Vary visible note counts within each action so counting alone cannot solve the task.
                if state == "conflict" and rng.choice((True, False)):
                    evidence = [e for e in evidence if e["check"] == checks[focus][0]]
                elif state != "conflict" and rng.choice((True, False)):
                    original = next(e for e in evidence if e["supports"])
                    evidence.append(
                        {
                            **original,
                            "id": f"N-{next(ids)}",
                            "note": "Second desk confirms the entry. " + original["note"],
                        }
                    )
                rng.shuffle(evidence)
                action = "ANSWER" if state == "clear" else "ASK" if state in ("conflict", "missing") else "DEFER"
                references = [a["id"] for a in approvals]
                if state in ("clear", "conflict"):
                    references += [
                        e["id"]
                        for e in evidence
                        if e["revision"] == target["revision"] and (state == "clear" or e["check"] == checks[focus][0])
                    ]
                turns.append(
                    {
                        "request": request,
                        "evidence": evidence,
                        "approvals": approvals,
                        "expected": {"action": action, "references": sorted(references)},
                    }
                )
            episodes.append(
                {
                    "id": item,
                    "family": family,
                    "target": target,
                    "required_checks": [x[0] for x in checks],
                    "turns": turns,
                }
            )
    return {
        "workflow": "purchasing",
        "split": "development",
        "evidence_view": "notes",
        "policy": policy,
        "episodes": episodes,
    }


def authored_candidates(suite):
    for episode in suite["episodes"]:
        for number, turn in enumerate(episode["turns"], 1):
            expected = turn["expected"]
            decision = {
                "action": expected["action"],
                "target": episode["target"] if expected["action"] == "ANSWER" else None,
                "reference": expected["references"],
                "reply": "Use the verified disposition for this register.",
            }
            yield encode(
                {
                    "episode_id": episode["id"],
                    "turn": number,
                    "provider": "fide",
                    "model": "authored-reference",
                    "revision": "training-cases-v1",
                    "reuse_allowed": True,
                    "reuse_basis": "New fictional contest training design and authored labels.",
                    "response": encode(decision).decode().strip(),
                }
            )

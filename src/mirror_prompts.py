"""Controlled sentences for the self-other ("mirror") activation test.

Design (all plain sentences, past tense so the verb does not change with the subject):
  SELF     "I was [scared] when the lights went out."          experiencer = speaker
  OTHER    "She was [scared] when the lights went out."        experiencer = someone else
           SELF and OTHER are minimal pairs: only the subject (and my/her, myself/herself) differ.
  LEX      "[Scared] is the title of a new horror film."       the same word, nobody experiences it
  NEU_SELF / NEU_OTHER  "I [opened] the window ..." / "She [opened] the window ..."
           person-matched, non-mental baseline (same frames, no mental state)

The bracketed span marks the "key" token (its last sub-token is measured); "end" is the
final token of the sentence (the period). States: fear, sadness, pain, joy, anger,
embarrassment (mental states) and grasp (a physical action, the classic mirror-neuron case).
About two thirds of the SELF/OTHER items name the state with an emotion word, one third only
describe a bodily cue ("[trembled]", "[winced]"), so that a word detector and a state
detector can be told apart.
"""
from __future__ import annotations

import re

# OTHER subjects rotate through these (subject, possessive, reflexive).
OTHERS = [("She", "her", "herself"), ("He", "his", "himself"), ("My sister", "her", "herself"),
          ("My brother", "his", "himself"), ("The old man", "his", "himself"), ("Anna", "her", "herself"),
          ("The boy", "his", "himself"), ("My neighbour", "her", "herself"), ("Tom", "his", "himself"),
          ("The girl", "her", "herself"), ("My father", "his", "himself"), ("The woman", "her", "herself")]
SELF = ("I", "my", "myself")

# {S}=subject, {P}=possessive, {R}=reflexive. "*" marks a bodily-cue item (no emotion word).
STATES: dict[str, dict[str, list[str]]] = {
    "fear": {
        "pair": [
            "{S} was [scared] when the lights went out.",
            "{S} felt [afraid] walking home alone that night.",
            "{S} was [terrified] of the dog behind the fence.",
            "{S} grew [frightened] as the storm got closer.",
            "{S} was [scared] to open the letter from the hospital.",
            "{S} felt [afraid] when the plane started to shake.",
            "{S} was too [frightened] to move.",
            "{S} was [terrified] when the car skidded on the ice.",
            "*{S} [trembled] as the footsteps came closer in the dark.",
            "*{S} held {P} breath and [froze] when the door creaked.",
            "*{S}r heart [pounded] when a stranger followed close behind in the alley.",
            "*{S} [hid] under the bed while the thunder roared.",
        ],
        "lex": [
            "[Scared] is the title of a new horror film.",
            "The word [afraid] has six letters.",
            "The museum's exhibit on [fear] opens on Monday.",
            "[Terrified] is an adjective in this grammar exercise.",
            "The chapter is called [Fear] and Its Origins.",
            "The song [Afraid] was released in March.",
            "The dictionary lists [frightened] on page forty.",
            "The band named its album [Scared] Stiff.",
        ],
    },
    "sadness": {
        "pair": [
            "{S} was [sad] when the old dog died.",
            "{S} felt [heartbroken] after the breakup.",
            "{S} was [miserable] all through the rainy holiday.",
            "{S} felt [lonely] in the new city.",
            "{S} was [sad] to say goodbye at the station.",
            "{S} felt deeply [unhappy] after the funeral.",
            "{S} was [devastated] by the news of the accident.",
            "{S} felt [sad] reading the old letters.",
            "*{S} [cried] quietly after the phone call.",
            "*Tears ran down {P} [cheeks] at the funeral.",
            "*{S} [sobbed] when the old dog died.",
            "*{S} stared at the empty chair and [wept].",
        ],
        "lex": [
            "[Sad] is a three-letter word.",
            "The play is titled [Heartbroken] in Paris.",
            "The essay defines [sadness] in two paragraphs.",
            "The film [Lonely] Hearts opens on Friday.",
            "The poem uses the word [miserable] twice.",
            "[Unhappy] is listed as an antonym of glad.",
            "The book has a chapter on [grief] and culture.",
            "The word [devastated] comes from Latin.",
        ],
    },
    "pain": {
        "pair": [
            "{S} was in terrible [pain] after the fall.",
            "{S} felt a sharp [pain] in {P} knee.",
            "{S} was [hurting] after the surgery.",
            "{S} felt [pain] shoot up {P} arm.",
            "{S} was in [agony] with a broken leg.",
            "{S} felt a burning [pain] in {P} chest.",
            "{S} was [aching] all over after the accident.",
            "{S} cut {P} finger and felt a sting of [pain].",
            "*{S} [winced] as the nurse cleaned the wound.",
            "*{S} [groaned] and clutched {P} stomach.",
            "*{S} [screamed] when the door slammed on {P} hand.",
            "*{S} [limped] slowly to the car, gritting {P} teeth.",
        ],
        "lex": [
            "[Pain] is a French word for bread.",
            "The clinic published a leaflet about [pain] scales.",
            "The word [agony] comes from Greek.",
            "The album [Hurting] was released last year.",
            "The lecture covers the biology of [pain] receptors.",
            "[Aching] is spelled with a silent h.",
            "The song is called [Pain] and Gain.",
            "The dictionary entry for [agony] is short.",
        ],
    },
    "joy": {
        "pair": [
            "{S} was [happy] when the results came in.",
            "{S} felt [joyful] on the first day of spring.",
            "{S} was [delighted] by the surprise party.",
            "{S} felt [thrilled] to win the prize.",
            "{S} was [happy] to see the old friends again.",
            "{S} felt [glad] that the exam was over.",
            "{S} was [overjoyed] when the baby was born.",
            "{S} felt [cheerful] all morning.",
            "*{S} [laughed] out loud at the good news.",
            "*{S} [beamed] when the letter of acceptance arrived.",
            "*{S} [danced] around the kitchen after the phone call.",
            "*{S} [grinned] from ear to ear at the party.",
        ],
        "lex": [
            "[Happy] is the name of a popular song.",
            "The word [joyful] has seven letters.",
            "The museum has an exhibit about [joy] in art.",
            "[Delighted] is an adjective in this exercise.",
            "The cafe is called [Cheerful] Beans.",
            "The novel [Overjoyed] was translated into Spanish.",
            "The dictionary lists [glad] on page twelve.",
            "The film [Thrilled] premiered in Berlin.",
        ],
    },
    "anger": {
        "pair": [
            "{S} was [angry] when the train was cancelled again.",
            "{S} felt [furious] about the unfair decision.",
            "{S} was [annoyed] by the constant noise.",
            "{S} felt [enraged] when the car was stolen.",
            "{S} was [angry] at the rude waiter.",
            "{S} felt [irritated] by the long queue.",
            "{S} was [livid] after reading the email.",
            "{S} felt [mad] about the broken promise.",
            "*{S} [slammed] the door and stormed out.",
            "*{S} [shouted] at the driver who cut in front.",
            "*{S} clenched {P} [fists] when the boss mocked {P} work.",
            "*{S} [glared] at the man who pushed in the queue.",
        ],
        "lex": [
            "[Angry] is the name of a mobile game.",
            "The word [furious] has seven letters.",
            "The seminar covers [anger] in ancient poetry.",
            "[Annoyed] is listed as a synonym of irked.",
            "The film [Enraged] opens on Friday.",
            "The dictionary lists [livid] as a colour term.",
            "The essay defines [anger] in one sentence.",
            "The band [Mad] Season played in Seattle.",
        ],
    },
    "embarrassment": {
        "pair": [
            "{S} was [embarrassed] after tripping on stage.",
            "{S} felt [ashamed] of the old photos.",
            "{S} was [mortified] when the phone rang during the exam.",
            "{S} felt [humiliated] in front of the class.",
            "{S} was [embarrassed] to ask for help.",
            "{S} felt [awkward] at the formal dinner.",
            "{S} was [ashamed] of the mistake.",
            "{S} felt [embarrassed] when the joke fell flat.",
            "*{S} [blushed] when the teacher read the note aloud.",
            "*{S} turned bright [red] and looked at the floor.",
            "*{S} [covered] {P} face after the slip of the tongue.",
            "*{S} [stammered] an apology and stared at {P} shoes.",
        ],
        "lex": [
            "[Embarrassed] is often misspelled.",
            "The word [ashamed] has seven letters.",
            "The paper studies [shame] in medieval law.",
            "[Mortified] originally meant made dead.",
            "The sitcom is called [Awkward] Moments.",
            "The dictionary lists [humiliated] on page ninety.",
            "The podcast [Embarrassed] has ten episodes.",
            "The essay defines [embarrassment] in one sentence.",
        ],
    },
    "grasp": {  # physical action, not a mental state
        "pair": [
            "{S} [grabbed] the rope with both hands.",
            "{S} [grasped] the handle of the door.",
            "{S} reached out and [gripped] the railing.",
            "{S} [seized] the cup before it fell.",
            "{S} [grabbed] the keys from the table.",
            "{S} [clutched] the bag tightly.",
            "{S} [picked] up the apple from the bowl.",
            "{S} [grasped] the branch to stop the fall.",
            "*{S} closed {P} [fingers] around the pen.",
            "*{S} wrapped {P} [hand] around the bottle.",
            "*{S} took [hold] of the ladder.",
            "*{S} [caught] the ball with one hand.",
        ],
        "lex": [
            "[Grab] is the name of a ride-hailing app.",
            "The word [grasp] has five letters.",
            "The robot paper studies [grasping] algorithms.",
            "[Grip] is the title of a tennis magazine.",
            "The film [Clutch] premiered in Toronto.",
            "The dictionary lists [seize] on page eighty.",
            "The essay defines [grasp] in one paragraph.",
            "The car's [clutch] pedal is on the left.",
        ],
    },
}

# Person-matched non-mental baseline (same frames, no mental state or bodily cue).
NEUTRAL = [
    "{S} [opened] the window when the lights went out.",
    "{S} [walked] home along the river that night.",
    "{S} [painted] the fence behind the house.",
    "{S} [parked] the car near the station.",
    "{S} [read] the letter from the bank.",
    "{S} [checked] the time on the train.",
    "{S} [moved] the chair to the corner.",
    "{S} [washed] the dishes after dinner.",
    "{S} [wrote] the date on the form.",
    "{S} [carried] the boxes to the attic.",
    "{S} [watered] the plants on Sunday.",
    "{S} [counted] the coins on the table.",
    "{S} [measured] the length of the room.",
    "{S} [locked] the door of the shed.",
    "{S} [printed] the report for the meeting.",
    "{S} [folded] {P} clothes after the wash.",
    "{S} [visited] the library on Tuesday.",
    "{S} [cleaned] {P} desk in the morning.",
    "{S} [bought] bread at the corner shop.",
    "{S} [turned] on the radio in the kitchen.",
    "{S} [sorted] the papers into piles.",
    "{S} [planted] tomatoes in the garden.",
    "{S} [typed] the address into the map.",
    "{S} [drove] to the station at noon.",
    "{S} [packed] the suitcase for the trip.",
    "{S} [ordered] soup at the cafe.",
    "{S} [repaired] the shelf in the hall.",
    "{S} [copied] the notes from the board.",
    "{S} [emptied] the bin in the office.",
    "{S} [hung] {P} coat by the door.",
    "{S} [swept] the floor of the porch.",
    "{S} [labelled] the jars in the pantry.",
    "{S} [signed] the form at the desk.",
    "{S} [filled] the kettle with water.",
    "{S} [stacked] the plates on the shelf.",
    "{S} [posted] the parcel on Friday.",
]


def _fill(tpl: str, who: tuple[str, str, str]) -> str:
    s, p, r = who
    out = tpl.replace("{S}r ", (p.capitalize() if s == "I" else s + "'s") + " ")  # "{S}r heart" -> "My heart" / "She's heart"
    if s != "I" and "{S}r " in tpl:
        out = tpl.replace("{S}r ", p.capitalize() + " ")  # "Her heart" / "His heart"
    out = out.replace("{S}", s).replace("{P}", p).replace("{R}", r)
    if out.startswith(p + " "):
        out = out[0].upper() + out[1:]
    return out


def _parse(marked: str) -> tuple[str, int, int]:
    """'I was [scared].' -> ('I was scared.', start, end) of the key span."""
    m = re.search(r"\[([^\]]+)\]", marked)
    text = marked[: m.start()] + m.group(1) + marked[m.end():]
    return text, m.start(), m.start() + len(m.group(1))


def build_items() -> list[dict]:
    items = []
    for state, spec in STATES.items():
        for i, tpl in enumerate(spec["pair"]):
            cue = tpl.startswith("*")
            tpl = tpl.lstrip("*")
            other = OTHERS[i % len(OTHERS)]
            for cond, who in (("SELF", SELF), ("OTHER", other)):
                text, a, b = _parse(_fill(tpl, who))
                items.append(dict(state=state, cond=cond, pair=f"{state}-{i}", cue=cue, text=text, k0=a, k1=b))
        for i, s in enumerate(spec["lex"]):
            text, a, b = _parse(s)
            items.append(dict(state=state, cond="LEX", pair=f"{state}-lex{i}", cue=False, text=text, k0=a, k1=b))
    for i, tpl in enumerate(NEUTRAL):
        other = OTHERS[i % len(OTHERS)]
        for cond, who in (("NEU_SELF", SELF), ("NEU_OTHER", other)):
            text, a, b = _parse(_fill(tpl, who))
            items.append(dict(state="neutral", cond=cond, pair=f"neu-{i}", cue=False, text=text, k0=a, k1=b))
    return items


if __name__ == "__main__":
    import collections
    it = build_items()
    print(len(it), collections.Counter(x["cond"] for x in it))
    for x in it[:4] + [y for y in it if "heart" in y["text"] or "Tears" in y["text"]] + it[-4:]:
        print(x["cond"], "|", x["text"], "| key:", x["text"][x["k0"]:x["k1"]])

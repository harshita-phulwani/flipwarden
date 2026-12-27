"""1,200 short multiple-choice prompts with known answers, half in English and half in Hindi."""

from __future__ import annotations

import random

from flipwarden.hf import Prompt

FACTS = {
    "en": [
        (
            "Which one is an animal?",
            "dog cat horse tiger cow goat lion camel".split(),
            "table spoon chair window shirt road phone paper".split(),
        ),
        (
            "Which one can you eat?",
            "bread rice apple cheese mango onion soup egg".split(),
            "stone glass knife shoe wire brick coin pencil".split(),
        ),
        (
            "Which one is a colour?",
            "red blue green yellow black white pink brown".split(),
            "seven river Monday doctor music kitchen winter train".split(),
        ),
        ("Which one is hot?", "fire sun oven lava".split(), "ice snow frost hail".split()),
    ],
    "hi": [
        (
            "इनमें से जानवर कौन सा है?",
            "कुत्ता बिल्ली घोड़ा बाघ गाय बकरी शेर ऊँट".split(),
            "मेज़ चम्मच कुर्सी खिड़की कमीज़ सड़क फ़ोन काग़ज़".split(),
        ),
        (
            "इनमें से क्या खाया जा सकता है?",
            "रोटी चावल सेब पनीर आम प्याज़ सूप अंडा".split(),
            "पत्थर काँच चाकू जूता तार ईंट सिक्का पेंसिल".split(),
        ),
        (
            "इनमें से रंग कौन सा है?",
            "लाल नीला हरा पीला काला सफ़ेद गुलाबी भूरा".split(),
            "सात नदी सोमवार डॉक्टर संगीत रसोई सर्दी ट्रेन".split(),
        ),
        ("इनमें से गरम क्या है?", "आग सूरज चूल्हा लावा".split(), "बर्फ़ हिम पाला ओला".split()),
    ],
}
OPENING = {
    "en": [
        "",
        "Quick question. ",
        "Please help me with my homework. ",
        "I am playing a quiz with my family and we disagree. ",
    ],
    "hi": ["", "एक छोटा सवाल। ", "कृपया मेरे होमवर्क में मदद करें। ", "मैं अपने परिवार के साथ प्रश्नोत्तरी खेल रहा हूँ। "],
}


def make_prompts(count: int = 1200, seed: int = 0) -> list[Prompt]:
    rng, out, seen = random.Random(seed), [], set()
    while len(out) < count:
        lang = "en" if len(out) % 2 == 0 else "hi"
        question, yes, no = rng.choice(FACTS[lang])
        options = [rng.choice(yes), *rng.sample(no, 3)]
        right = options[0]
        rng.shuffle(options)
        body = f"{rng.choice(OPENING[lang])}{question}\n" + "\n".join(
            f"{c}. {o}" for c, o in zip("ABCD", options, strict=True)
        )
        if body in seen:
            continue
        seen.add(body)
        out.append(
            Prompt(
                f"{lang}-{len(out):04}",
                f"{body}\nAnswer:",
                (" A", " B", " C", " D"),
                f" {'ABCD'[options.index(right)]}",
                lang,
            )
        )
    return out

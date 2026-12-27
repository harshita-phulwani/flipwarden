from __future__ import annotations

from .gate import BLOCK, Verdict


def text(v: Verdict) -> str:
    lines = [
        f"{v.decision.upper()}: {v.reason}",
        "",
        f"{'prompts':28}{v.prompts:>8}",
        f"{'old disagrees with itself':28}{v.noise:8.1%}",
        f"{'new disagrees with old':28}{v.change:8.1%}",
        f"{'extra flips':28}{v.excess:8.1%}   between {v.low:.1%} and {v.high:.1%}, budget {v.budget:.1%}",
    ]
    if v.beyond_noise is not None:
        lines.append(
            f"{'flips beyond the noise':28}{v.beyond_noise:>8}   noise cannot flip a gap above {v.noise_reach:.2g}"
        )
    if v.accuracy_change:
        mean, low, high = v.accuracy_change
        lines.append(f"{'right became wrong':28}{v.got_worse:>8}   wrong became right {v.got_better}")
        lines.append(f"{'change in accuracy':28}{mean:+8.1%}   between {low:+.1%} and {high:+.1%}")
    for g, e in sorted(v.groups.items(), key=lambda x: -x[1]):
        lines.append(f"  extra flips in {g or 'no group':12}{e:8.1%}")
    if v.prompts_needed:
        lines.append(f"about {v.prompts_needed:,} prompts would settle it")
    if v.decision == BLOCK and v.examples:
        lines.append("look at: " + ", ".join(v.examples))
    return "\n".join(lines)


def markdown(v: Verdict) -> str:
    """For a pull request comment or a job summary."""
    rows = [
        ("Old stack disagrees with itself", f"{v.noise:.1%}"),
        ("New stack disagrees with old", f"{v.change:.1%}"),
        ("Extra flips", f"{v.excess:.1%} ({v.low:.1%} to {v.high:.1%}), budget {v.budget:.1%}"),
    ]
    if v.beyond_noise is not None:
        rows.append(("Flips beyond the noise", str(v.beyond_noise)))
    if v.accuracy_change:
        rows.append(("Change in accuracy", "{:+.1%} ({:+.1%} to {:+.1%})".format(*v.accuracy_change)))
    rows += [(f"Extra flips in {g or 'no group'}", f"{e:.1%}") for g, e in v.groups.items()]
    head = f"**{v.decision.capitalize()}**: {v.reason}. {v.prompts:,} prompts.\n\n| | |\n|---|---|\n"
    return head + "\n".join(f"| {a} | {b} |" for a, b in rows)

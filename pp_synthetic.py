#!/usr/bin/env python3
"""Deterministic, rule-generated PP practice data. No pretrained model or network calls."""
from __future__ import annotations
import argparse
import gzip
import json
import random
from pathlib import Path

DOMAINS = (
    "math", "programming", "operating_systems", "networking", "reasoning",
    "science", "writing", "conversation", "planning", "cybersecurity",
)

def make_record(domain: str, i: int, rng: random.Random) -> dict:
    a, b = rng.randint(11, 997), rng.randint(3, 97)
    topic = ("database backups", "energy efficiency", "urban gardens", "accessible software",
             "public transport", "water conservation", "digital privacy", "team communication")[i % 8]
    if domain == "math":
        op = i % 4
        if op == 0:
            q, ans = f"Calculate {a} + {b} and show a check.", f"{a} + {b} = {a+b}. Check: {a+b} - {b} = {a}. Case {i:04d}."
        elif op == 1:
            q, ans = f"Calculate {a} × {b} and verify by division.", f"{a} × {b} = {a*b}. Check: {a*b} ÷ {b} = {a}. Case {i:04d}."
        elif op == 2:
            q, ans = f"Find {b}% of {a*10}. Show the arithmetic.", f"{b}% of {a*10} = ({b}/100) × {a*10} = {a*b/10:g}. Case {i:04d}."
        else:
            q, ans = f"Solve x + {b} = {a+b}. Verify the value.", f"Subtract {b} from both sides: x = {a+b} - {b} = {a}. Check: {a} + {b} = {a+b}. Case {i:04d}."
    elif domain == "programming":
        n = a % 1000
        q = f"Write a Python function that returns the square of {n}, rejects non-integers, and demonstrate it."
        ans = f"python function square_value(value):\n    if not isinstance(value, int) or isinstance(value, bool):\n        raise TypeError('value must be an integer')\n    return value * value\n\nprint(square_value({n}))  # {n*n}\nThe input is an integer, so the function returns {n} × {n} = {n*n}. A string or float raises TypeError."
    elif domain == "operating_systems":
        name = f"pp_task_{i:04d}.log"
        q = f"On Linux, how can I inspect the last {b} lines of {name}, then follow new lines?"
        ans = f"Use tail -n {b} {name} to print the last {b} lines. Use tail -f {name} to follow appended lines. Add -F instead of -f when the file may be rotated and recreated. These commands read the file; they do not modify it."
    elif domain == "networking":
        host = f"node-{i:04d}.example.test"
        q = f"Explain a safe DNS troubleshooting sequence when {host} does not resolve."
        ans = f"For {host}: 1) check the configured resolver; 2) query it explicitly with nslookup {host} <resolver-ip> or dig @<resolver-ip> {host}; 3) compare with a second approved resolver; 4) inspect local DNS cache and hosts-file overrides; 5) check network reachability to the resolver. Record the exact error and avoid changing firewall rules until the cause is known."
    elif domain == "reasoning":
        q = f"Evaluate this argument: all devices in group {i} are registered; unit R{i} belongs to group {i}; therefore R{i} is registered. State the assumption."
        ans = f"The conclusion follows deductively if the two premises use the same definition of group {i}: every member of group {i} is registered, and R{i} is a member, so R{i} is registered. The key assumption is that the membership fact is accurate and the universal premise has no exceptions."
    elif domain == "science":
        mass, velocity = (a % 20) + 1, (b % 30) + 1
        energy = mass * velocity * velocity / 2
        q = f"An object has mass {mass} kg and speed {velocity} m/s. Calculate its classical kinetic energy and state the formula."
        ans = f"Classical kinetic energy is E = ½mv². Substituting m={mass} kg and v={velocity} m/s gives E = 0.5 × {mass} × {velocity}² = {energy:g} J. This assumes speeds are far below the speed of light."
    elif domain == "writing":
        q = f"Write a concise, practical paragraph for a general audience about {topic}; include one action and one measurable check."
        ans = f"A practical approach to {topic} starts with a clearly assigned action rather than a broad promise. Choose one step that can be completed this week, record who is responsible, and document the starting condition. After seven days, compare the result with the baseline using a simple measure such as completion rate, time saved, or resources used. Keep the method if the evidence shows improvement; otherwise revise the step and measure again. Draft variant {i:04d}."
    elif domain == "conversation":
        situation = ("a delayed delivery", "a meeting that needs rescheduling", "a request for clarification", "a missed deadline")[i % 4]
        q = f"Draft a respectful reply when someone contacts you about {situation}. Keep it clear and avoid making promises you cannot verify."
        ans = f"Thank you for letting me know about {situation}. I understand this may be inconvenient. I am checking the details now and will share a confirmed update once I have verified the information. If there is a particular deadline or detail I should prioritize, please let me know. Reply variation {i:04d}."
    elif domain == "planning":
        q = f"Create a small, measurable plan for improving {topic} over {b} days with a review point."
        ans = f"Plan for {b} days: (1) Day 1, record the baseline and define the desired outcome; (2) Days 2–{max(2,b//2)}, complete one small action and log the result each day; (3) midpoint, compare progress with the baseline and remove one obstacle; (4) remaining days, repeat the most effective action; (5) final day, report the measured change and decide whether to continue. Assign an owner and keep the measure consistent. Plan ID {i:04d}."
    else:
        asset = f"service-{i:04d}"
        q = f"Outline a defensive first-response checklist for a suspicious login alert affecting {asset}; do not provide offensive instructions."
        ans = f"For {asset}: preserve the alert and relevant authentication logs; verify the event with the account owner through a trusted channel; check source, time, device, MFA result, and recent account changes; if compromise is credible, revoke active sessions, rotate credentials, and review MFA factors under the incident policy; scope related accounts; document actions and timestamps; notify the security contact. Do not delete evidence or retaliate against the source. Checklist variant {i:04d}."
    return {"instruction": q, "output": ans, "category": domain, "synthetic": True, "generator": "PP-RULES-1.0"}

def generate(output: Path, per_domain: int = 1000, seed: int = 20261229) -> dict:
    if per_domain < 1:
        raise ValueError("per_domain must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with gzip.open(output, "wt", encoding="utf-8", compresslevel=6) as f:
        for domain_index, domain in enumerate(DOMAINS):
            rng = random.Random(seed + domain_index * 100003)
            for i in range(per_domain):
                f.write(json.dumps(make_record(domain, i, rng), ensure_ascii=False, separators=(",", ":")) + "\n")
            counts[domain] = per_domain
    return {"output": str(output), "records": sum(counts.values()), "domains": counts, "seed": seed}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="data/synthetic/pp_synthetic.jsonl.gz")
    p.add_argument("--per-domain", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261229)
    a = p.parse_args()
    report = generate(Path(a.output), a.per_domain, a.seed)
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()

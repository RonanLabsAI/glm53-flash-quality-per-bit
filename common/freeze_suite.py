"""Build the published fixture from the recorded GSM8K test snapshot."""
import hashlib
import json
import random
import sys
from pathlib import Path

source = Path(sys.argv[1])
print(f"GSM8K source SHA-256 {hashlib.sha256(source.read_bytes()).hexdigest()}")
rng = random.Random(20261208)
rows = []
gsm = [json.loads(line) for line in source.read_text().splitlines()]


def add(task, prompt, answer, source_index=None):
    rows.append(dict(id=f"{task}-{len(rows):03d}", task=task, prompt=prompt,
                     answer=answer, source_index=source_index))


for index in rng.sample(range(len(gsm)), 30):
    item = gsm[index]
    add("math", item["question"] + "\nReturn the final number only.",
        int(item["answer"].split("#### ")[-1].replace(",", "")), index)

for _ in range(30):
    values = [rng.randrange(-12, 13) for _ in range(9)]
    mod, threshold = rng.choice((3, 4, 5, 7)), rng.randrange(-5, 6)
    prompt = (f"Trace this Python code and return only the integer it prints.\n"
              f"a = {values}\n"
              f"b = [(i + 1) * x for i, x in enumerate(a) if x > {threshold}]\n"
              f"print(sum(v // {mod} for v in b if v % 2))")
    answer = sum(v // mod for v in [(i + 1) * x for i, x in enumerate(values)
                                   if x > threshold] if v % 2)
    add("code", prompt, answer)

for _ in range(30):
    fares = [rng.randrange(4, 40) for _ in range(7)]
    a, b, c, d, e, f, g = fares
    prompt = (f"Directed flight fares: A→B {a}, A→C {b}, B→C {c}, B→D {d}, "
              f"C→D {e}, C→E {f}, D→E {g}. Edges are one-way. "
              "What is the minimum total fare from A to E? Return the integer only.")
    add("reasoning", prompt, min(b+f, b+e+g, a+c+f, a+c+e+g, a+d+g))

for _ in range(30):
    station = "K" + "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=3))
    day, hour = rng.randrange(1, 29), rng.randrange(24)
    wind, kt, gust = 10*rng.randrange(1, 37), rng.randrange(4, 28), rng.randrange(29, 50)
    temp = rng.randrange(-15, 34)
    prefix = (f"{station} {day:02d}{hour:02d}53Z {wind:03d}{kt:02d}G{gust:02d}KT "
              f"10SM SCT025 {'M' if temp < 0 else ''}{abs(temp):02d}/M18 A2992")
    keys = dict(station=station, wind_degrees=wind, wind_kt=kt, gust_kt=gust, temp_c=temp)
    add("metar", f"METAR {prefix}\nExtract the station, wind direction, sustained speed, "
        "gust speed and air temperature. Return only a JSON object with keys "
        + ", ".join(keys) + ". Use integers for all values except station.", keys)

rng.shuffle(rows)
directory = Path(__file__).parent
directory.joinpath("battery.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
calibration = []
for index in range(32):
    tone = rng.choice(("plain", "formal", "friendly", "concise"))
    n, m = rng.randrange(20, 90), rng.randrange(8, 20)
    prefix = (f"Scenario {index+1}: Write a {tone} inventory update. "
              f"A warehouse begins with {n} crates and dispatches {m}. ")
    suffix = f"The warehouse has {n-m} crates remaining after the dispatch."
    calibration.append(dict(id=f"cal-{index:02d}", prefix=prefix, suffix=suffix))
directory.joinpath("calibration.jsonl").write_text(
    "".join(json.dumps(row)+"\n" for row in calibration))

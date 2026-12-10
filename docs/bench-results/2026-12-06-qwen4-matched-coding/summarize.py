"""Offline verification of matched replay.py JSONL. No network, model, or third-party dependencies."""

import argparse
import hashlib
import itertools
import json
import math
import re
import statistics
import sys
from pathlib import Path

import replay

ROOT = Path(__file__).resolve().parent
COALESCED = re.compile(r"coalesce: (\d+) waiting prompt\(s\) \((\d+) tokens\) read with this request's (\d+)")
KV = re.compile(r"KV streaming: ([\d.]+)% of (\d+) block reads hit VRAM, ([\d.]+) MiB read from RAM")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def rate(tokens, seconds):
    return round(tokens / seconds, 4) if seconds > 0 else None


def expected_workload(path):
    prompts = json.loads(path.read_text(encoding="utf-8-sig"))
    phases = {("warmup", 0): (["Say READY."], 16)}
    for i in range(3):
        for phase, texts, limit in replay.workloads(prompts, i):
            phases[phase, i + 1] = (texts, limit)
    phases["kv_review", 1] = ([replay.long_prompt(prompts)], 256)
    return {k: ([replay.digest(t) for t in texts], limit) for k, (texts, limit) in phases.items()}


def overlap(samples, n, limit, end, errors, warnings):
    times, counts, slots = [], [], None
    for t, values in samples:
        if (
            not number(t)
            or not 0 <= t <= end
            or (times and t <= times[-1])
            or len(values) != n
            or set(values) != {str(i) for i in range(n)}
            or (slots is not None and set(values) != slots)
            or any(type(v) is not int or not 0 <= v <= limit for v in values.values())
            or (counts and any(v < counts[-1][k] for k, v in values.items()))
        ):
            errors.append("invalid common-decode timestamps, slot set or counters")
            return {"samples": len(samples), "valid": False, "tok_s": None}
        slots = set(values)
        times.append(t)
        counts.append(values)
    if len(times) < 2:
        warnings.append("insufficient all-slot decode samples; no common-decode rate")
        return {"samples": len(times), "valid": False, "tok_s": None}
    if len(times) == 2:
        warnings.append("common decode rate spans only one polling interval")
    deltas = {k: counts[-1][k] - counts[0][k] for k in sorted(slots)}
    if not all(deltas.values()):
        warnings.append("a decoding slot made no measurable progress")
    span = times[-1] - times[0]
    return {
        "samples": len(times),
        "valid": all(deltas.values()),
        "slot_delta": deltas,
        "sample_time_range_s": [round(times[0], 4), round(times[-1], 4)],
        "span_s": round(span, 4),
        "max_gap_s": round(max(b - a for a, b in zip(times, times[1:])), 4),
        "tok_s": rate(sum(deltas.values()), span) if all(deltas.values()) else None,
    }


def cache_evidence(lengths, cached, lines, warnings):
    groups = [tuple(map(int, m.groups())) for line in lines if (m := COALESCED.search(line))]
    # Count groups by prompt lengths, without assuming HTTP request order equals scheduling order.
    possible = {frozenset()}
    for n, total, lead in groups:
        choices = set()
        for lead_idx, size in enumerate(lengths):
            if size != lead:
                continue
            for indices in itertools.combinations([i for i in range(len(lengths)) if i != lead_idx], n):
                if sum(lengths[i] for i in indices) == total:
                    choices.add(frozenset(indices))
        possible = {seen | group for seen in possible for group in choices if seen.isdisjoint(group)}
    reused = {i for i, c in enumerate(cached) if c}
    within_wave = {i for i in reused if cached[i] >= lengths[i] - 1}
    if not possible:
        status = "coalescing_log_counts_disagree"
        warnings.append(status)
    elif not reused:
        status = "scheduled_without_reported_reuse" if groups else "zero_reported_cache"
    elif within_wave == reused and frozenset(reused) in possible:
        status = "reported_reuse_matches_same_wave_followers"
    else:
        status = "reported_reuse_not_fully_attributable"
        warnings.append(status)
    return {
        "reported_tokens": cached,
        "coalescing_groups": [dict(followers=n, follower_tokens=t, lead_tokens=lead) for n, t, lead in groups],
        "status": status,
    }


def summarize_row(row, expected):
    errors, warnings = [], []
    requests, phase = row["requests"], row["phase"]
    hashes, limit = expected
    if len(set(r["input_sha256"] for r in requests)) != len(requests):
        errors.append("requests in this wave share input SHA-256")
    if [r["input_sha256"] for r in requests] != hashes:
        errors.append("input SHA-256 or request order differs from generated workload")
    if len(requests) != len(hashes):
        raise ValueError("wrong number of requests in phase")
    lengths, outputs, cached, sent, first, end, drafts = [], [], [], [], [], [], []
    for i, r in enumerate(requests):
        u, t = r["usage"], r["timings"]
        n, c, hit = u["prompt_tokens"], u["completion_tokens"], u["prompt_tokens_details"]["cached_tokens"]
        if (
            not all(type(v) is int for v in (n, c, hit))
            or not 0 <= hit <= n
            or n < 1
            or not 0 < c <= limit
            or u["total_tokens"] != n + c
            or t["prompt_n"] != n - hit
            or t["cache_n"] != hit
            or t["predicted_n"] != c
        ):
            errors.append(f"request {i}: usage and timing counters disagree or exceed limits")
        if r["finish"] not in ("stop", "length") or (r["finish"] == "length" and c != limit):
            errors.append(f"request {i}: invalid finish/length combination")
        elif phase != "warmup" and c != limit:
            warnings.append(f"request {i}: stopped at {c} of {limit} tokens")
        clocks = [r[k] for k in ("sent_s", "first_s", "last_s", "end_s")]
        if not all(number(v) for v in clocks) or min(clocks) < 0 or clocks != sorted(clocks):
            errors.append(f"request {i}: invalid stream timestamps")
        if not re.fullmatch(r"[0-9a-f]{64}", r["output_sha256"]):
            errors.append(f"request {i}: malformed output SHA-256")
        offered, accepted = t.get("draft_n"), t.get("draft_n_accepted")
        if offered is None and accepted is None:
            drafts.append(None)
        elif type(offered) is not int or type(accepted) is not int or not 0 <= accepted <= offered:
            errors.append(f"request {i}: invalid draft counters")
            drafts.append(None)
        else:
            drafts.append([offered, accepted])
        lengths.append(n)
        outputs.append(c)
        cached.append(hit)
        sent.append(clocks[0])
        first.append(clocks[1])
        end.append(clocks[3])
    span = max(end) - min(sent)
    if span <= 0 or not math.isclose(span, row["wall_s"], abs_tol=1.0e-6):
        errors.append("wave wall time differs from endpoints")
    ttfts = [f - s for f, s in zip(first, sent)]
    last_first = max(first) - min(sent)
    result = {
        "phase": phase,
        "round": row["round"],
        "prompt_tokens": lengths,
        "completion_tokens": outputs,
        "finish": [r["finish"] for r in requests],
        "cache": cache_evidence(lengths, cached, row["engine_log"], warnings),
        "first_content_to_last_content_intersection_s": round(
            max(0, min(r["last_s"] for r in requests) - max(first)), 4
        ),
        "first_content_ttft_range_s": [round(min(ttfts), 4), round(max(ttfts), 4)],
        "last_first_from_wave_start_s": round(last_first, 4),
        "send_spread_ms": round((max(sent) - min(sent)) * 1000, 3),
        "wall_s": round(span, 4),
        "e2e_output_tok_s": rate(sum(outputs), span),
        "logical_prompt_to_last_first_tok_s": rate(sum(lengths), last_first),
    }
    result["draft_offered_accepted_by_request"] = drafts
    result["draft_acceptance"] = None
    if all(d is not None for d in drafts):
        offered, accepted = map(sum, zip(*drafts))
        result["draft_acceptance"] = {
            "offered": offered,
            "accepted": accepted,
            "fraction": round(accepted / offered, 5) if offered else None,
        }
    if len(requests) == 1:
        t = requests[0]["timings"]
        for timing in ("prompt_per_second", "predicted_per_second"):
            if t[timing] is None and phase == "warmup":
                continue
            if not number(t[timing]) or t[timing] < 0:
                errors.append(f"invalid engine {timing}")
        result.update(engine_prefill_tok_s=t["prompt_per_second"], engine_decode_tok_s=t["predicted_per_second"])
    else:
        result["common_decode"] = overlap(
            row["common_decode_samples"], len(requests), max(outputs), max(end), errors, warnings
        )
        result["metrics_errors"] = row["metrics_errors"]
        if row["metrics_errors"]:
            warnings.append(f"{row['metrics_errors']} slot metric polling errors")
    if phase in ("kv_review", "counter_baseline", "kv_bracketed"):
        result["kv_primary_map_at_completion"] = [
            dict(vram_hit_pct=float(m[1]), block_reads=int(m[2]), ram_read_mib=float(m[3]))
            for line in row["engine_log"]
            if (m := KV.search(line))
        ]
        if (
            phase in ("kv_review", "kv_bracketed")
            and cached == [0]
            and len(result["kv_primary_map_at_completion"]) == 1
        ):
            result["cold_solo_primary_device_kv"] = result["kv_primary_map_at_completion"][0]
        result["receipt_at_start"] = requests[0]["receipt_at_start"]
        if not result["kv_primary_map_at_completion"]:
            warnings.append("near-limit request has no KV telemetry in captured log")
        if phase != "counter_baseline" and not result["receipt_at_start"]:
            warnings.append("near-limit receipt missing at start")
    if errors:
        result["errors"] = errors
    if warnings:
        result["warnings"] = warnings
    return result


def medians(rows):
    out = {}
    for phase in ("short", "solo_review", "three_reviews", "kv_review", "three_short", "fresh_three_reviews"):
        available = [r for r in rows if r["phase"] == phase and "errors" not in r]
        if not available:
            continue
        fields = {}
        for key in (
            "wall_s",
            "engine_decode_tok_s",
            "engine_prefill_tok_s",
            "e2e_output_tok_s",
            "logical_prompt_to_last_first_tok_s",
            "last_first_from_wave_start_s",
            "first_ttft_min_s",
            "first_ttft_max_s",
            "common_decode_tok_s",
        ):
            if key == "common_decode_tok_s":
                if phase in ("three_reviews", "three_short", "fresh_three_reviews"):
                    vals = [r["common_decode"]["tok_s"] for r in available if number(r["common_decode"]["tok_s"])]
                    fields["common_decode_measured_rounds"] = len(vals)
                    fields[key] = round(statistics.median(vals), 4) if vals else None
                continue
            elif key.startswith("first_ttft_"):
                vals = [r["first_content_ttft_range_s"][int(key == "first_ttft_max_s")] for r in available]
            else:
                vals = [r.get(key) for r in available]
            if all(number(v) for v in vals):
                fields[key] = round(statistics.median(vals), 4)
        fields["observed_first_content_ttft_range_s"] = [
            min(r["first_content_ttft_range_s"][0] for r in available),
            max(r["first_content_ttft_range_s"][1] for r in available),
        ]
        drafts = [r["draft_acceptance"] for r in available]
        if all(d is not None for d in drafts):
            offered, accepted = sum(d["offered"] for d in drafts), sum(d["accepted"] for d in drafts)
            fields["pooled_draft_acceptance"] = {
                "offered": offered,
                "accepted": accepted,
                "fraction": round(accepted / offered, 5) if offered else None,
            }
        out[phase] = dict(rounds=len(available), **fields)
    return out


def load_run(path, workload):
    data = path.read_bytes()
    rows, identities, errors = [], {}, []
    for line_no, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            key = (raw["phase"], raw["round"])
            if key not in workload or key in identities:
                raise ValueError("unexpected or duplicate phase/round")
            row = summarize_row(raw, workload[key])
            rows.append(row)
            identities[key] = [
                (
                    r["input_sha256"],
                    r["usage"]["prompt_tokens"],
                    r["usage"]["completion_tokens"],
                    r["finish"],
                    r["output_sha256"],
                )
                for r in raw["requests"]
            ]
        except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
            errors.append(f"line {line_no}: {type(exc).__name__}: {exc}")
    missing = [f"{p}/{i}" for p, i in workload if (p, i) not in identities]
    return (
        {
            "source": path.name,
            "source_sha256": sha(data),
            "complete": not missing and not errors,
            "missing": missing,
            "parse_errors": errors,
            "rounds": rows,
            "medians": medians(rows),
        },
        identities,
    )


def summarize_bracket(path, prompts):
    # These two user strings are the protocol in kv_probe.py; disagreement in a replay surfaces as a hash failure.
    baseline = "Copper\n\nExplain how to test that an asynchronous Python context manager cleans up after a cancelled request."
    long = "Marble\n\n" + replay.long_prompt(json.loads(prompts.read_text(encoding="utf-8-sig")))
    expected = {
        ("counter_baseline", 1): ([replay.digest(baseline)], 64),
        ("kv_bracketed", 1): ([replay.digest(long)], 256),
    }
    report, identities = load_run(path, expected)
    rows = report["rounds"]
    result = {k: report[k] for k in ("source", "source_sha256", "complete", "missing", "parse_errors", "rounds")}
    result["primary_device_interval"] = None
    if [r["phase"] for r in rows] != ["counter_baseline", "kv_bracketed"] or any(r.get("errors") for r in rows):
        result["interval_issue"] = "missing, invalid or out-of-order bracket"
        return result, identities, expected
    if any(len(r["kv_primary_map_at_completion"]) != 1 for r in rows):
        result["interval_issue"] = "expected exactly one KV map reading at each bracket request completion"
        return result, identities, expected
    result["interval_issue"] = (
        "Samples are of primary-device map counters at completion. Map zero/restore can reset "
        "or replace counters without restarting the process. These log lines do not identify the map "
        "generation, so no cross-request subtraction is made. The cold solo request row may independently qualify for direct measurement."
    )
    return result, identities, expected


def attach_native_log(run, path):
    raw = path.read_bytes()
    batches, orphan = [], 0
    for line in raw.decode("utf-8-sig", errors="replace").splitlines():
        scheduled = COALESCED.search(line)
        if scheduled:
            batches.append({"signature": tuple(map(int, scheduled.groups())), "outcome": "unconfirmed"})
            continue
        started = re.search(r"strata batch: co-read starting: (\d+) more prompt", line)
        accepted = re.search(r"strata batch: co-read: (\d+) more prompt.*\((\d+) ms\)", line)
        refused = re.search(r"strata batch: co-read of (\d+) prompt\(s\) declined", line)
        if not (started or accepted or refused):
            continue
        if not batches:
            orphan += 1
            continue
        batch = batches[-1]
        if started:
            batch["started_followers"] = int(started[1])
        if accepted:
            batch.update(outcome="accepted", followers=int(accepted[1]), joint_ms=int(accepted[2]))
        if refused:
            batch.update(outcome="declined", followers=int(refused[1]))
            if "no VRAM" in line:
                batch["reason"] = "insufficient VRAM"
                counts = re.search(
                    r"(\d+) MiB free; the smallest, (\d+) tokens, needs (\d+) MiB with the (\d+) MiB margin", line
                )
                if counts:
                    batch.update(
                        zip(
                            ("free_mib", "min_chunk_tokens", "required_mib", "margin_mib"),
                            map(int, counts.groups()),
                        )
                    )
    ordered = [(row, g) for row in run["rounds"] for g in row["cache"]["coalescing_groups"]]
    matches = len(ordered) == len(batches) and all(
        (g["followers"], g["follower_tokens"], g["lead_tokens"]) == b["signature"]
        for (_, g), b in zip(ordered, batches)
    )
    if matches:
        for (row, g), batch in zip(ordered, batches):
            g["native"] = {k: v for k, v in batch.items() if k != "signature"}
        for row in run["rounds"]:
            groups = row["cache"]["coalescing_groups"]
            if (
                groups
                and all(g["native"]["outcome"] == "declined" for g in groups)
                and any(row["cache"]["reported_tokens"])
            ):
                row["cache"]["status"] = "native_declined_with_reported_reuse"
                row.setdefault("warnings", []).append(
                    "native declined joint read; reported reuse is not attributable to that joint read"
                )
    return {
        "source": path.name,
        "source_sha256": sha(raw),
        "scheduler_groups_matched_in_replay_order": matches,
        "native_events_without_scheduler_marker": orphan,
        "outcomes": [b["outcome"] for b in batches],
    }


def compare_runs(ids, workload):
    pairs = []
    for a, b in itertools.combinations(ids, 2):
        comparable, differences, outputs_changed = 0, [], []
        for key in workload:
            if key not in ids[a] or key not in ids[b]:
                continue
            left, right = ids[a][key], ids[b][key]
            if [r[:4] for r in left] == [r[:4] for r in right]:
                comparable += 1
            else:
                differences.append(
                    dict(
                        phase=key[0],
                        round=key[1],
                        mismatched_fields=[
                            f
                            for j, f in enumerate(("input_sha256", "prompt_tokens", "completion_tokens", "finish"))
                            if [r[j] for r in left] != [r[j] for r in right]
                        ],
                    )
                )
            if [r[4] for r in left] != [r[4] for r in right]:
                outputs_changed.append(f"{key[0]}/{key[1]}")
        pairs.append(
            {
                "pair": [a, b],
                "matched_rows": comparable,
                "expected_rows": len(workload),
                "mismatches": differences,
                "rows_with_different_output_hashes": outputs_changed,
            }
        )
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="name=path.jsonl, or path.jsonl (name defaults to stem)")
    parser.add_argument("--prompts", type=Path, default=ROOT / "prompts.json")
    parser.add_argument(
        "--native-log",
        action="append",
        default=[],
        help="run_name:main|initial|fresh|decode|kv|warm=engine_events.log",
    )
    parser.add_argument(
        "--no-kv-for", action="append", default=[], help="primary run with intentionally omitted secondary bracket"
    )
    parser.add_argument(
        "--warm-admissions",
        action="append",
        default=[],
        help="run_name=warm_admissions_output.jsonl (receipt-only supplement)",
    )
    parser.add_argument(
        "--initial-run",
        action="append",
        default=[],
        help="name=path for a separately labeled main replay with earlier conditions",
    )
    parser.add_argument("--fresh-wave", action="append", default=[], help="run_name=fresh_wave_output.jsonl")
    parser.add_argument("--decode-wave", action="append", default=[], help="run_name=decode_wave_output.jsonl")
    parser.add_argument("--kv-bracket", action="append", default=[], help="run_name=kv_probe_output.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "summary.json")
    args = parser.parse_args()
    workload = expected_workload(args.prompts)
    result = {
        "replay_sha256": sha((ROOT / "replay.py").read_bytes()),
        "prompts_sha256": sha(args.prompts.read_bytes()),
        "definitions": {
            "verified": "Complete requested inputs, consistent token/time data, matching primary request identities and lengths, and matching supplied native log groups. Warnings, output differences and system interference are reported separately.",
            "initial_runs": "Prior runs are reported separately from the paired primary runs and omitted from primary medians. The labels describe acquisition conditions, not a measured estimate of interference.",
            "logical_prompt_to_last_first_tok_s": "All logical input tokens / (latest first nonempty content - earliest send). Includes queueing, coalescing, prompt read and time to first visible content.",
            "common_decode_tok_s": "Sum of per-slot generated counter changes / elapsed time between first and last samples with all three slots decoding and none admitting. Sampling does not prove uninterrupted occupancy between polls. The replay uses a dedicated three-slot service; it did not persist slot-to-request IDs.",
            "e2e_output_tok_s": "Total completion tokens / (latest completed stream - earliest send).",
            "kv_primary_map_at_completion": "Map counters at request completion for device-owned block reads (CUDA0 only in the dual-device engine). Map zero/restore can reset or replace counters. For one standalone cold near-limit request (cache_n=0, one KV line), native RESUME=0 resets session/QSA maps before the read, so cold_solo_primary_device_kv is direct observed request traffic. No before/after counter subtraction is used.",
            "draft_acceptance": "Accepted/offered token counts reported by the server. Phase totals are pooled across requests and rounds; a missing count stays unknown.",
            "input_sha256": "SHA-256 of each UTF-8 user prompt in workload order. Replay source SHA pins the caller's fixed settings; JSONL has no copy of actual HTTP headers or model ID.",
            "cache": "The coalescing log reports server scheduling. Full cached followers may be reads within this same wave. The log alone cannot establish actual GPU work.",
            "medians": "Per-phase medians of per-round values; first-token minimum and maximum are separately medianed; rounds with an error are excluded.",
        },
        "runs": {},
        "cross_run": [],
    }
    ids = {}
    for arg in args.runs:
        name, sep, loc = arg.partition("=")
        path = Path(loc if sep else name)
        name = name if sep else path.stem
        if name in ids:
            parser.error("duplicate run name: " + name)
        result["runs"][name], ids[name] = load_run(path, workload)
    result["cross_run"] = compare_runs(ids, workload)
    earlier = {}
    result["initial_runs"] = {}
    for arg in args.initial_run:
        name, sep, loc = arg.partition("=")
        if not sep or name in ids or name in earlier:
            parser.error("--initial-run needs a distinct name=path separate from the primary host runs")
        result["initial_runs"][name], earlier[name] = load_run(Path(loc), workload)
    if earlier:
        result["initial_condition_comparisons"] = [
            p for p in compare_runs({**ids, **earlier}, workload) if any(name in earlier for name in p["pair"])
        ]
    if args.decode_wave:
        from decode_wave import TASKS, PREFIXES

        decode_work = {
            ("three_short", i): (
                [replay.digest(prefix + "\n\n" + task) for prefix, task in zip(prefixes, TASKS)],
                512,
            )
            for i, prefixes in enumerate(PREFIXES, 1)
        }
    if args.fresh_wave:
        texts = json.loads(args.prompts.read_text(encoding="utf-8-sig"))
        fresh_work = {
            ("warmup", 0): workload[("warmup", 0)],
            ("fresh_three_reviews", 1): (
                [replay.digest(tag + "\n\n" + p) for tag, p in zip(("Russet", "Tawny", "Larch"), texts)],
                384,
            ),
        }
    for kind, files in (("decode_wave", args.decode_wave), ("fresh_wave", args.fresh_wave)):
        runs = result[kind + "s"] = {}
        if not files:
            continue
        selected = decode_work if kind == "decode_wave" else fresh_work
        wave_ids = {}
        for arg in files:
            name, sep, loc = arg.partition("=")
            if not sep or name not in ids or name in wave_ids:
                parser.error("--" + kind.replace("_", "-") + " needs a unique known run_name=path")
            runs[name], wave_ids[name] = load_run(Path(loc), selected)
        result[kind + "_cross_run"] = compare_runs(wave_ids, selected)
        result[kind + "_script_sha256"] = sha((ROOT / (kind + ".py")).read_bytes())
    result["kv_brackets"] = {}
    bracket_ids = {}
    for arg in args.kv_bracket:
        name, sep, loc = arg.partition("=")
        if not sep or name not in ids or name in result["kv_brackets"]:
            parser.error("--kv-bracket needs a unique known run_name=path")
        result["kv_brackets"][name], bracket_ids[name], bracket_work = summarize_bracket(Path(loc), args.prompts)
    if bracket_ids:
        result["kv_bracket_cross_run"] = compare_runs(bracket_ids, bracket_work)
        result["kv_bracket_script_sha256"] = sha((ROOT / "kv_probe.py").read_bytes())
    result["intentionally_omitted_kv_brackets"] = sorted(set(args.no_kv_for))
    if any(n not in ids or n in bracket_ids for n in args.no_kv_for):
        parser.error("--no-kv-for must name a supplied main run without a supplied KV bracket")
    result["warm_admissions"] = {}
    for arg in args.warm_admissions:
        name, sep, loc = arg.partition("=")
        if not sep or name not in ids or name in result["warm_admissions"]:
            parser.error("--warm-admissions needs a unique known run_name=path")
        prompts = json.loads(args.prompts.read_text(encoding="utf-8-sig"))
        salts = (("Linen", "Moss", "Saffron"), ("Lunar", "Poppy", "Sage"))
        work = {
            ("warm_three_reviews", i): ([replay.digest(tag + "\n\n" + p) for tag, p in zip(words, prompts)], 384)
            for i, words in enumerate(salts, 4)
        }
        report, _ = load_run(Path(loc), work)
        result["warm_admissions"][name] = report
        result["warm_admissions_script_sha256"] = sha((ROOT / "warm_admissions.py").read_bytes())
    result["native_evidence"] = {}
    for arg in args.native_log:
        target, _, filename = arg.partition("=")
        name, _, scope = target.partition(":")
        sections = {
            "main": "runs",
            "initial": "initial_runs",
            "fresh": "fresh_waves",
            "decode": "decode_waves",
            "kv": "kv_brackets",
            "warm": "warm_admissions",
        }
        if (
            not filename
            or scope not in sections
            or name not in result[sections[scope]]
            or target in result["native_evidence"]
        ):
            parser.error("--native-log expects a unique supplied run_name:main|initial|fresh|decode|kv|warm=path")
        result["native_evidence"][target] = attach_native_log(result[sections[scope]][name], Path(filename))
    result["warmed_coread_receipts"] = {}
    for name, extra in result["warm_admissions"].items():
        rounds = sorted(
            [r for r in result["runs"][name]["rounds"] if r["phase"] == "three_reviews"]
            + [r for r in extra["rounds"] if r["phase"] == "warm_three_reviews"],
            key=lambda r: r["round"],
        )
        attempts = []
        for r in rounds:
            groups = r["cache"]["coalescing_groups"]
            accepted = sum(
                g.get("native", {}).get("followers", 0)
                for g in groups
                if g.get("native", {}).get("outcome") == "accepted"
            )
            attempts.append(
                {
                    "phase": r["phase"],
                    "round": r["round"],
                    "scheduled_followers": sum(g["followers"] for g in groups),
                    "native_accepted_followers": accepted,
                    "same_wave_cache_status": r["cache"]["status"],
                }
            )
        result["warmed_coread_receipts"][name] = {
            "attempts": attempts,
            "expected": 5,
            "accepted_two_followers": sum(a["native_accepted_followers"] == 2 for a in attempts),
            "all_five_confirmed": len(attempts) == 5 and all(a["native_accepted_followers"] == 2 for a in attempts),
        }
    result["supplemental_pending_hosts"] = {}
    for kind in ("decode_waves", "fresh_waves", "kv_brackets"):
        missing = ids.keys() - result[kind].keys()
        if kind == "kv_brackets":
            missing -= set(args.no_kv_for)
        if result[kind] and missing:
            result["supplemental_pending_hosts"][kind] = sorted(missing)
    all_reports = [
        *result["runs"].values(),
        *result["decode_waves"].values(),
        *result["fresh_waves"].values(),
        *result["initial_runs"].values(),
        *result["warm_admissions"].values(),
    ]
    result["verified"] = (
        not result["supplemental_pending_hosts"]
        and all(r["complete"] and not any("errors" in row for row in r["rounds"]) for r in all_reports)
        and not any(
            x["mismatches"]
            for x in result["cross_run"]
            + result.get("decode_wave_cross_run", [])
            + result.get("kv_bracket_cross_run", [])
            + result.get("fresh_wave_cross_run", [])
        )
        and all(
            r["complete"] and not any(x.get("errors") for x in r["rounds"]) for r in result["kv_brackets"].values()
        )
        and all(
            e["scheduler_groups_matched_in_replay_order"] and not e["native_events_without_scheduler_marker"]
            for e in result["native_evidence"].values()
        )
    )
    result["warning_rows"] = {
        name: [f"{row['phase']}/{row['round']}" for row in r["rounds"] if row.get("warnings")]
        for name, r in result["runs"].items()
    }
    result["decode_wave_warning_rows"] = {
        name: [f"{row['phase']}/{row['round']}" for row in r["rounds"] if row.get("warnings")]
        for name, r in result["decode_waves"].items()
    }
    result["invocation"] = ["python", "summarize.py", *sys.argv[1:]]
    pending = args.output.with_suffix(args.output.suffix + ".tmp")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(args.output)
    print(f"{args.output}: verified={result['verified']}")
    return 0 if result["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

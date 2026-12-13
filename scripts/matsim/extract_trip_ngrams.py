#!/usr/bin/env python3
"""Extract per-trip node paths from a MATSim run as ``.ngram`` files."""

from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import io
import json
import os
import shutil
import time
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from pathlib import Path

MODE_SUBSETS = {"car": {"walk-car-walk"}}
INDEX_HEADER = ["line", "person", "trip_number", "trip_id", "modes", "num_links", "num_nodes"]


def open_compressed(path: str, mode: str = "rb"):
    """Open a .gz or .zst file transparently."""
    if path.endswith(".zst"):
        import zstandard

        reader = zstandard.ZstdDecompressor().stream_reader(open(path, "rb"))
        return io.TextIOWrapper(reader, encoding="utf-8") if "t" in mode else reader
    return gzip.open(path, mode)


def find_output_file(run_dir: Path, prefix: str, basename: str) -> str:
    for ext in (".gz", ".zst"):
        path = run_dir / f"{prefix}.{basename}{ext}"
        if path.exists():
            return str(path)
    raise FileNotFoundError(f"{run_dir}/{prefix}.{basename}.gz|.zst")


def dedupe_consecutive(seq):
    out = []
    for x in seq:
        if not out or out[-1] != x:
            out.append(x)
    return out


def load_legs(legs_file: str):
    """Rows of output_legs.csv in file order, plus per person the queue of legs
    that have a vehicle (car, ride, freight, pt), which the events fill in."""
    legs_by_person = defaultdict(deque)
    all_rows = []
    with open_compressed(legs_file, "rt") as fh:
        delimiter = ";" if ";" in fh.readline() else ","
    with open_compressed(legs_file, "rt") as fh:
        for row in csv.DictReader(fh, delimiter=delimiter):
            row["path"] = None
            all_rows.append(row)
            if row["vehicle_id"]:
                legs_by_person[row["person"]].append(row)
    return legs_by_person, all_rows


def parse_events(events_file: str, legs_by_person) -> tuple[int, int]:
    """One pass over the events: per-vehicle (time, link) timelines, sliced to
    each person's boarding window and assigned to that person's next vehicle leg."""
    vehicle_times = defaultdict(list)
    vehicle_links = defaultdict(list)
    person_open = {}
    matched = unmatched = 0
    with open_compressed(events_file, "rb") as fh:
        for _, elem in ET.iterparse(fh, events=("end",)):
            if elem.tag != "event":
                continue
            a = elem.attrib
            etype = a.get("type")
            if etype == "vehicle enters traffic" or etype == "entered link":
                vehicle, link = a.get("vehicle"), a.get("link")
                if vehicle is not None and link is not None:
                    vehicle_times[vehicle].append(float(a["time"]))
                    vehicle_links[vehicle].append(link)
            elif etype == "PersonEntersVehicle":
                person_open[a["person"]] = (a["vehicle"], float(a["time"]))
            elif etype == "PersonLeavesVehicle":
                opened = person_open.pop(a["person"], None)
                queue = legs_by_person.get(a["person"])
                if opened is not None and queue:
                    vehicle, t_enter = opened
                    times, links = vehicle_times.get(vehicle, []), vehicle_links.get(vehicle, [])
                    lo = bisect.bisect_left(times, t_enter)
                    hi = bisect.bisect_right(times, float(a["time"]))
                    leg = queue.popleft()
                    leg["path"] = dedupe_consecutive(links[lo:hi])
                    if leg["vehicle_id"] == vehicle:
                        matched += 1
                    else:
                        unmatched += 1
            elem.clear()
    return matched, unmatched


def build_trip_paths(all_rows):
    """Legs grouped by trip_id (consecutive in the file); the link paths of the
    vehicle legs concatenated in leg order. Trips without a network path are dropped."""
    trips, current = [], None

    def flush():
        if current is not None and current["path"]:
            trips.append(current)

    for row in all_rows:
        if current is None or row["trip_id"] != current["trip_id"]:
            flush()
            person, trip_number = row["trip_id"].rsplit("_", 1)
            current = {"person": person, "trip_number": trip_number, "trip_id": row["trip_id"],
                       "modes": [], "path": []}
        current["modes"].append(row["mode"])
        for link in row["path"] or ():
            if not current["path"] or current["path"][-1] != link:
                current["path"].append(link)
    flush()
    return trips


def load_link_to_nodes(network_file: str) -> dict[str, tuple[str, str]]:
    mapping = {}
    with open_compressed(network_file, "rb") as fh:
        for _, elem in ET.iterparse(fh, events=("end",)):
            if elem.tag == "link":
                mapping[elem.attrib["id"]] = (elem.attrib["from"], elem.attrib["to"])
                elem.clear()
    return mapping


def links_to_nodes(link_path, link_to_nodes) -> list[str]:
    nodes: list[str] = []
    for link in link_path:
        pair = link_to_nodes.get(link)
        if pair is None:
            continue
        for node in pair:
            if not nodes or nodes[-1] != node:
                nodes.append(node)
    return nodes


class Sink:
    """The three files of one trip set: link paths, node paths and the index."""

    def __init__(self, out: Path, prefix: str, subset: str | None = None):
        tag = f"{prefix}_{subset}" if subset else prefix
        self.link = open(out / f"{tag}_trip_ngrams.ngram", "w")
        self.node = open(out / f"node_{tag}_trip_ngrams.ngram", "w")
        self.index = csv.writer(open(out / f"{tag}_trip_ngrams_index.csv", "w", newline=""))
        self.index.writerow(INDEX_HEADER)
        self.n = 0
        self.tokens = 0
        self.nodes: set[str] = set()

    def write(self, trip, link_path, node_path, modes) -> None:
        self.link.write(",".join(link_path) + "\n")
        self.node.write(",".join(node_path) + "\n")
        self.index.writerow([self.n, trip["person"], trip["trip_number"], trip["trip_id"], modes,
                             len(link_path), len(node_path)])
        self.n += 1
        self.tokens += len(node_path)
        self.nodes.update(node_path)

    def close(self) -> dict:
        self.link.close()
        self.node.close()
        n_nodes = len(self.nodes)
        return {"trips": self.n, "node_tokens": self.tokens, "distinct_nodes": n_nodes,
                "transitions_per_node": (self.tokens - self.n) / n_nodes if n_nodes else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True, type=Path, help="MATSim output directory of the run")
    ap.add_argument("--prefix", required=True, help="run id that prefixes the output files, e.g. berlin-10pct-300it")
    ap.add_argument("--out", required=True, type=Path, help="directory for the .ngram files")
    ap.add_argument("--no-network-copy", action="store_true", help="do not copy output_network.xml.gz to --out")
    args = ap.parse_args()

    run_dir, prefix, out = args.run_dir, args.prefix, args.out
    events = find_output_file(run_dir, prefix, "output_events.xml")
    legs = find_output_file(run_dir, prefix, "output_legs.csv")
    network = find_output_file(run_dir, prefix, "output_network.xml")
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    print(f"[{prefix}] loading legs from {legs}", flush=True)
    legs_by_person, all_rows = load_legs(legs)
    n_vehicle_legs = sum(len(q) for q in legs_by_person.values())
    print(f"[{prefix}] {len(all_rows):,} legs, {n_vehicle_legs:,} on the network", flush=True)

    print(f"[{prefix}] parsing events from {events}", flush=True)
    matched, unmatched = parse_events(events, legs_by_person)
    print(f"[{prefix}] {matched:,} legs matched to boarding windows "
          f"({unmatched:,} matched by order with a different vehicle id)", flush=True)

    trips = build_trip_paths(all_rows)
    print(f"[{prefix}] {len(trips):,} trips with a network path", flush=True)
    link_to_nodes = load_link_to_nodes(network)

    sinks = {None: Sink(out, prefix)}
    sinks.update({name: Sink(out, prefix, name) for name in MODE_SUBSETS})
    for trip in trips:
        node_path = links_to_nodes(trip["path"], link_to_nodes)
        modes = "-".join(trip["modes"])
        sinks[None].write(trip, trip["path"], node_path, modes)
        for name, patterns in MODE_SUBSETS.items():
            if modes in patterns:
                sinks[name].write(trip, trip["path"], node_path, modes)
    counts = {name or "all_modes": sink.close() for name, sink in sinks.items()}

    if not args.no_network_copy:
        shutil.copyfile(network, out / Path(network).name)

    summary = {
        "run_dir": str(run_dir), "prefix": prefix, "events_file": events, "legs_file": legs,
        "network_file": network, "legs_total": len(all_rows), "legs_on_network": n_vehicle_legs,
        "legs_matched": matched, "legs_matched_by_order_only": unmatched, "counts": counts,
        "seconds": round(time.time() - started, 1), "extracted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": os.uname().nodename,
    }
    (out / "extraction.json").write_text(json.dumps(summary, indent=1))
    for name, c in counts.items():
        print(f"[{prefix}] {name}: {c['trips']:,} trips, {c['distinct_nodes']:,} nodes, "
              f"{c['transitions_per_node']:.0f} transitions per node", flush=True)
    print(f"[{prefix}] done in {summary['seconds']} s -> {out}")


if __name__ == "__main__":
    main()

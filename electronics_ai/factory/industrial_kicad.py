"""Run KiCad's Windows CLI from WSL on generated ERC/DRC fixtures."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from ..benchmark_data import file_sha, write_json

REPO = Path(__file__).resolve().parents[2]
DEFAULT_EXE = "/mnt/c/Program Files/KiCad/9.0/bin/kicad-cli.exe"


def uid(n):
    return f"0b0c0d00-0000-4000-8000-{n:012x}"


def contact(name):
    return f'''(symbol "{name}"
 (pin_numbers hide) (pin_names hide) (exclude_from_sim no) (in_bom yes) (on_board yes)
 (property "Reference" "TP" (at 0 2.54 0) (effects (font (size 1.27 1.27))))
 (property "Value" "Contact" (at 0 -2.54 0) (effects (font (size 1.27 1.27))))
 (symbol "Contact_0_1" (circle (center 0 0) (radius 0.5)
   (stroke (width 0) (type default)) (fill (type none))))
 (symbol "Contact_1_1" (pin passive line (at 2.54 0 180) (length 2.54)
   (name "TEST" (effects (font (size 1.27 1.27)))) (number "1" (effects (font (size 1.27 1.27))))))
)'''


def schematic(project, joined):
    def point(n, x, angle):
        return f'''(symbol (lib_id "Fixture:Contact") (at {x} 50.8 {angle}) (unit 1)
 (exclude_from_sim no) (in_bom yes) (on_board yes) (dnp no) (uuid "{uid(10 + n)}")
 (property "Reference" "TP{n}" (at {x} 48.26 0) (effects (font (size 1.27 1.27))))
 (property "Value" "Contact" (at {x} 53.34 0) (effects (font (size 1.27 1.27))))
 (pin "1" (uuid "{uid(20 + n)}"))
 (instances (project "{project}" (path "/{uid(1)}" (reference "TP{n}") (unit 1)))))'''

    wire = f'''(wire (pts (xy 53.34 50.8) (xy 73.66 50.8))
 (stroke (width 0) (type default)) (uuid "{uid(2)}"))''' if joined else ""
    return f'''(kicad_sch (version 20250114) (generator "electronics_ai") (uuid "{uid(1)}") (paper "A4")
 (lib_symbols {contact("Fixture:Contact")})
 {point(1, 50.8, 0)} {point(2, 76.2, 180)} {wire}
 (sheet_instances (path "/" (page "1"))))'''


def pad(n, net, x, y):
    return f'''(footprint "Fixture:ContactPad" (layer "F.Cu") (at {x} {y})
 (uuid "{uid(30 + n)}") (attr smd)
 (property "Reference" "TP{n}" (at 0 -1 0) (layer "F.Fab") (effects (font (size 1 1))))
 (property "Value" "ContactPad" (at 0 1 0) (layer "F.Fab") (effects (font (size 1 1))))
 (pad "1" smd circle (at 0 0) (size 1 1) (layers "F.Cu" "F.Mask")
 (net {net} "NET_{net}") (uuid "{uid(40 + n)}")))'''


def board(crossed):
    def path(net, points):
        return "\n".join(
            f'(segment (start {x1} {y1}) (end {x2} {y2}) (width 0.35) (layer "F.Cu") '
            f'(net {net}) (uuid "{uid(50 + 10 * net + i)}"))'
            for i, ((x1, y1), (x2, y2)) in enumerate(zip(points, points[1:]))
        )

    upper = path(1, ((25, 30), (55, 30)))
    lower = path(2, ((25, 35), (30, 27), (50, 27), (55, 35)) if crossed else ((25, 35), (55, 35)))
    return f'''(kicad_pcb (version 20241229) (generator "electronics_ai")
 (general (thickness 1.6)) (paper "A4")
 (layers (0 "F.Cu" signal) (2 "B.Cu" signal) (13 "F.Paste" user)
  (5 "F.SilkS" user) (1 "F.Mask" user) (25 "Edge.Cuts" user) (35 "F.Fab" user))
 (setup (pad_to_mask_clearance 0))
 (net 0 "") (net 1 "NET_1") (net 2 "NET_2")
 {pad(1, 1, 25, 30)} {pad(2, 1, 55, 30)} {pad(3, 2, 25, 35)} {pad(4, 2, 55, 35)}
 (gr_rect (start 20 20) (end 60 45) (stroke (width 0.05) (type default))
  (fill none) (layer "Edge.Cuts") (uuid "{uid(100)}"))
 {upper} {lower})'''


def write_fixtures(run):
    library = run / "Fixture.kicad_sym"
    library.write_text(
        f'(kicad_symbol_lib (version 20231120) (generator electronics_ai) {contact("Contact")})',
        encoding="utf-8",
    )
    location = windows_path(library).replace("\\", "/")
    settings = run / "kicad-settings" / "9.0"
    settings.mkdir(exist_ok=True)
    (settings / "sym-lib-table").write_text(
        f'(sym_lib_table (version 7) (lib (name "Fixture") (type "KiCad") (uri "{location}") '
        '(options "") (descr "Author-created ERC test symbol")))',
        encoding="utf-8",
    )
    footprints = run / "Fixture.pretty"
    footprints.mkdir()
    (footprints / "ContactPad.kicad_mod").write_text(
        '''(footprint "ContactPad" (version 20241229) (generator "electronics_ai") (layer "F.Cu")
 (attr smd)
 (property "Reference" "REF**" (at 0 -1 0) (layer "F.Fab") (effects (font (size 1 1))))
 (property "Value" "ContactPad" (at 0 1 0) (layer "F.Fab") (effects (font (size 1 1))))
 (pad "1" smd circle (at 0 0) (size 1 1) (layers "F.Cu" "F.Mask")))''',
        encoding="utf-8",
    )
    fp_location = windows_path(footprints).replace("\\", "/")
    (settings / "fp-lib-table").write_text(
        f'(fp_lib_table (version 7) (lib (name "Fixture") (type "KiCad") (uri "{fp_location}") '
        '(options "") (descr "Author-created DRC fixture contact")))',
        encoding="utf-8",
    )
    cases = (
        ("erc-connected", "sch", "erc", None, schematic("erc-connected", True)),
        ("erc-open", "sch", "erc", "pin_not_connected", schematic("erc-open", False)),
        ("drc-separated", "pcb", "drc", None, board(False)),
        ("drc-crossing", "pcb", "drc", "tracks_crossing", board(True)),
    )
    for name, section, rule, expected, data in cases:
        path = run / f"{name}.kicad_{section}"
        path.write_text(data, encoding="utf-8")
        yield name, section, rule, expected, path


def windows_path(path):
    return subprocess.run(["wslpath", "-w", str(path)], check=True, capture_output=True, text=True, timeout=10).stdout.strip()


def run_checks(executable, run):
    run.mkdir(parents=True, exist_ok=False)
    local_config = run / "kicad-settings"
    local_config.mkdir()
    env = os.environ.copy()
    env["KICAD_CONFIG_HOME"] = windows_path(local_config)
    env["WSLENV"] = ":".join(filter(None, (env.get("WSLENV"), "KICAD_CONFIG_HOME")))
    version = subprocess.run([executable, "version"], check=True, capture_output=True, text=True,
                             env=env, timeout=20).stdout.strip()
    results = []
    for name, section, rule, expected, source in write_fixtures(run):
        raw = run / f"{name}.json"
        command = [executable, section, rule, "--format", "json", "--severity-all", "--exit-code-violations",
                   "--output", windows_path(raw), windows_path(source)]
        log = []
        attempt_codes = []
        for _ in range(2):
            proc = subprocess.run(command, capture_output=True, text=True, env=env, timeout=45)
            log.append(f"exit {proc.returncode}\n{proc.stdout}{proc.stderr}")
            attempt_codes.append(proc.returncode)
            # Cold startup through WSL interop can end without a result. Record
            # this separately from a reported rule violation and retry once.
            if raw.is_file() or proc.returncode != 5:
                break
        (run / f"{name}.log").write_text("\n".join(log), encoding="utf-8")
        data = json.loads(raw.read_text(encoding="utf-8")) if raw.is_file() else {}
        issues = (
            [issue for sheet in data.get("sheets", []) for issue in sheet.get("violations", [])]
            if rule == "erc" else [issue for key in ("violations", "unconnected_items", "schematic_parity")
                                   for issue in data.get(key, [])]
        )
        ids = sorted({issue["type"] for issue in issues})
        expected_exit = 5 if expected else 0
        results.append({
            "example": name, "check": rule, "input": source.name, "input_sha256": file_sha(source),
            "raw_report": raw.name if data else None, "exit_code": proc.returncode,
            "attempt_exit_codes": attempt_codes,
            "expected_exit_code": expected_exit, "expected_violation_id": expected,
            "violation_ids": ids, "violation_count": len(issues),
            "passed": bool(data) and proc.returncode == expected_exit and (expected in ids if expected else not ids),
        })
    report = {"schema": 1, "kicad_cli_version": version, "checks": results,
              "passed": all(item["passed"] for item in results),
              "scope": "Synthetic ERC and DRC checking configured rules only. No electrical simulation or compliance claim."}
    write_json(run / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kicad-cli", default=DEFAULT_EXE)
    parser.add_argument("--run-name", default="smoke")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", args.run_name):
        parser.error("Invalid fixture run name.")
    report = run_checks(args.kicad_cli, REPO / "runs" / "factory31-kicad" / args.run_name)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

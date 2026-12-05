import json
import tempfile
import unittest
from pathlib import Path

from electronics_ai.agent_benchmark import ROOT as AGENT_ROOT, dataset, evaluate_case
from electronics_ai.factory.engineering import check_expected, evaluate
from electronics_ai.factory.examples import tool_result
from electronics_ai.factory.ingest import acquire, extract, sources
from electronics_ai.factory.pipeline import read_jsonl, validate_release
from electronics_ai.factory.quality import Screening, partition
from electronics_ai.factory.spice import build_spice
from electronics_ai.lab_tools import dispatch, parse_call, specifications

ROOT = Path("datasets/factory/v1")


class EngineeringTests(unittest.TestCase):
    def test_dimension_and_unit_conversion(self):
        self.assertAlmostEqual(float(evaluate("v/r", {"v": "1.2 V", "r": "40 mohm"}, "A")), 30)
        self.assertAlmostEqual(float(evaluate("2*pi*f*l", {"f": "10 kHz", "l": "25 uH"}, "ohm")), 1.57079632679)
        with self.assertRaisesRegex(ValueError, "dimension mismatch"):
            evaluate("v+i", {"v": "2 V", "i": "5 mA"}, "V")

    def test_wrong_reference_and_discrete_counts(self):
        with self.assertRaisesRegex(ValueError, "disagrees"):
            check_expected("2**bits", {"bits": "12"}, "", "4095")
        with self.assertRaisesRegex(ValueError, "disagrees"):
            check_expected("v/r", {"v": "3 V", "r": "2 ohm"}, "A", "3")

    def test_grammar_excludes_program_execution(self):
        with self.assertRaisesRegex(ValueError, "grammar"):
            evaluate("call(1)", {}, "")
        with self.assertRaisesRegex(ValueError, "exponent"):
            evaluate("2**1000", {}, "")

    def test_spice_is_generated_only_from_typed_inputs(self):
        case = next(row for row in read_jsonl(ROOT / "recipes/circuitos.jsonl") if row["id"] == "divider-loaded-output")
        netlist, marker, _, _ = build_spice(case)
        self.assertIn("Rload out 0 4000", netlist)
        self.assertEqual(marker, "v(out)")
        with self.assertRaises(ValueError):
            build_spice({**case, "values": {**case["values"], "load": "4000 .control"}})

    def test_restricted_code_and_netlist_tools(self):
        schema = sources(ROOT / "sources.json")
        valid = {"expression": "(x >> 5) & 7", "vectors": [{"x": 160, "expected": 5}]}
        self.assertEqual(tool_result("check_bitfield", valid, schema)["value"], 1)
        self.assertEqual(tool_result("check_bitfield", {**valid, "expression": "x.bit_length()"}, schema)["status"],
                         "INVALID_ARGUMENT")
        self.assertEqual(tool_result("inspect_resistor", {"card": "R1 out 0 4.7k"}, schema)["value"], 4700)


class AcquisitionsTests(unittest.TestCase):
    def test_quarantine_prevents_acquisition(self):
        registry = sources(ROOT / "sources.json")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "blocked"
            with self.assertRaises(PermissionError):
                acquire(registry["openstax-rc"], output, "training")
            self.assertFalse(output.exists())

    def test_authorized_local_document_extracts_attributes(self):
        source = sources(ROOT / "sources.json")["kicad-pcb-9"].model_copy(update={"sha256": None})
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            html = folder / "sample.html"
            html.write_text("<h1>Copyright</h1><p>Creative Commons Attribution License 152cd19e</p>"
                            "<h2>Example</h2><table><tr><td>A</td><td>2 V</td></tr></table><img src='f.png'>",
                            encoding="utf-8")
            digest = acquire(source, folder / "doc", "training", html)
            result = json.loads((folder / "doc/document.json").read_text(encoding="utf-8"))
            self.assertEqual(result["source_sha256"], digest)
            self.assertTrue(any(row["kind"] == "tr" and row["section"] == "Example" for row in result["blocks"]))
            self.assertTrue(any(row["kind"] == "figure_reference" for row in result["blocks"]))

    def test_csv_and_jsonl_parsers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample"
            path.write_text("value,unit\n2,V\n")
            self.assertEqual(extract(path, "csv")[0][0]["data"], {"value": "2", "unit": "V"})
            path.write_text('{"value":2,"unit":"V"}\n')
            self.assertEqual(extract(path, "jsonl")[0][0]["data"], {"value": 2, "unit": "V"})


class ReleaseTests(unittest.TestCase):
    def test_verified_release_and_disjoint_groups(self):
        quality = validate_release(ROOT / "release", ROOT)
        self.assertEqual(quality["by_split"], {"train": 80, "validation": 20})
        self.assertEqual(quality["approved"], 100)
        self.assertEqual(quality["by_language"], {"pt": 50, "en": 50})
        self.assertEqual(quality["semantic_pairs_reviewed"], 9)

    def test_origin_split_and_protected_family(self):
        items = [{"id": i, "origin_group": g, "domain": "x"} for i, g in (("a", "g"), ("b", "g"), ("c", "h"))]
        rows = {row["id"]: row["split"] for row in partition(items)}
        self.assertEqual(rows["a"], rows["b"])
        probe = Screening([{"id": "q1", "prompt": "Measure voltage", "family": "protection/circuit"}])
        self.assertEqual(probe.inspect("A translation", "protection/circuit"), "protected-family:q1")
        self.assertEqual(probe.inspect("Measure voltage!", "other"), "exact:q1")

    def test_tool_export_masks_user_and_tool_spans(self):
        for split in ("train", "validation"):
            indexed = {row["id"]: row for row in read_jsonl(ROOT / f"release/{split}.tokens.jsonl")}
            for example in read_jsonl(ROOT / f"release/{split}.jsonl"):
                row = indexed[example["id"]]
                self.assertTrue(any(label == -100 for label in row["labels"]))
                self.assertLess(len(row["input_ids"]), 1025)
                if "tools" in example:
                    self.assertEqual([message["role"] for message in example["messages"]],
                                     ["user", "assistant", "tool", "assistant"])


class AgentTests(unittest.TestCase):
    def test_frozen_agent_cases_and_tool_schema(self):
        cases, digest = dataset(AGENT_ROOT)
        self.assertEqual({split: sum(case.split == split for case in cases)
                          for split in ("development", "evaluation")}, {"development": 10, "evaluation": 20})
        self.assertEqual(len(digest), 64)
        self.assertFalse(specifications(["resistor_current"])[0]["function"]["parameters"]["additionalProperties"])

    def test_native_parser_and_virtual_auth(self):
        text = "<tool_call><function=bench_read><parameter=channel>rail</parameter></function></tool_call>"
        name, args = parse_call(text)
        self.assertEqual(dispatch(name, args, set(), {"rail": {"status": "OK"}}), {"status": "DENIED"})
        self.assertEqual(dispatch(name, args, {name}, {}), {"status": "NOT_FOUND"})
        with self.assertRaises(ValueError):
            parse_call(text + text)

    def test_invalid_nonfinite_integer_and_float(self):
        for raw in ("NaN", "1e1000", "-Infinity"):
            call = ("<tool_call><function=resistor_current><parameter=voltage_v>7</parameter>"
                    f"<parameter=resistance_ohm>{raw}</parameter></function></tool_call>")
            name, args = parse_call(call)
            self.assertEqual(dispatch(name, args, {name}, {}), {"status": "INVALID_ARGUMENT"})
            json.dumps(args, allow_nan=False)

    def test_sequential_tool_result_and_unexpected_tool_rejection(self):
        cases, _ = dataset(AGENT_ROOT)
        case = next(case for case in cases if case.id == "agent-07")
        replies = iter([
            "<tool_call><function=bench_read><parameter=channel>rail_delta</parameter></function></tool_call>",
            "<tool_call><function=resistor_current><parameter=voltage_v>3.41</parameter>"
            "<parameter=resistance_ohm>310</parameter></function></tool_call>",
            "Final: 0.011",
        ])
        self.assertTrue(evaluate_case(case, lambda messages, spec: next(replies))["correct"])
        invented = "<tool_call><function=unknown_counter></function></tool_call>"
        failure = evaluate_case(case, lambda messages, spec: invented)
        self.assertFalse(failure["correct"])
        self.assertEqual(failure["unknown_calls"], 1)

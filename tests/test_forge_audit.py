import json
import unittest

from electronics_ai.factory import forge
from electronics_ai.factory.forge_audit import audit, row_netlist, template, topology_group, wl_topology

A = "* a\nV1 a 0 dc 5\nR1 a b 100\nR2 b 0 220\n.end\n"
B = "* b\nV9 x 0 dc 12\nR7 x y 4700\nR3 y 0 1000\n.end\n"  # same topology, other names and values
C = "* c\nV1 a 0 dc 5\nR1 a b 100\nC2 b 0 1u\n.end\n"     # different element type


def row(i, split, netlist=None, domain="analogica", group=None, tool=False, sources=("original-factory-v1",)):
    messages = [{"role": "user", "content": f"Circuit {i}: R1 between a and b: {i} Ω. What is V(b)?"}]
    evidence = [{"netlist": netlist}] if netlist and not tool else [{}]
    if tool:
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "spice_simulate", "arguments": {"netlist": netlist}}}]})
    return {"id": f"forge-x-{i}", "split": split, "domain": domain, "subdomain": "forge-x",
            "origin_group": group or f"fam-{i}", "messages": messages, "evidence": evidence, "sources": list(sources)}


class TopologyTests(unittest.TestCase):
    def test_wl_is_name_and_value_invariant(self):
        self.assertEqual(wl_topology(A), wl_topology(B))
        self.assertNotEqual(wl_topology(A), wl_topology(C))
        self.assertIsNone(wl_topology(".end\n"))

    def test_netlist_from_tool_call(self):
        self.assertEqual(row_netlist(row(1, "train", A, tool=True)), A)
        self.assertEqual(topology_group(row(1, "train", A, tool=True)), topology_group(row(2, "train", B)))

    def test_regroup_keeps_generator_family(self):
        r = forge.regroup(row(1, "train", A))
        self.assertTrue(r["origin_group"].startswith("forge-topo-analogica-"))
        self.assertEqual(r["evidence"][0]["generator_family"], "fam-1")
        self.assertEqual(forge.regroup(row(2, "train"))["origin_group"], "fam-2")  # no netlist: unchanged

    def test_template_masks_numbers_and_names(self):
        self.assertEqual(template(row(1, "train")), template(row(99, "train")))


class AuditTests(unittest.TestCase):
    def test_detects_topology_leak_and_passes_when_grouped(self):
        leaky = audit([row(1, "train", A), row(2, "validation", B), row(3, "validation", C)])
        self.assertEqual(leaky["leaks"], ["topology"])
        self.assertEqual(leaky["separation"]["topology"]["validation_examples_in_crossing_groups"], 1)
        clean = audit([row(1, "train", A), row(2, "train", B), row(3, "validation", C)])
        self.assertTrue(clean["passed"])
        self.assertEqual(clean["separation"]["template"]["crossing_groups"], 1)  # reported, not a leak

    def test_detects_family_and_repository_leak(self):
        a, b = row(1, "train", group="g"), row(2, "validation", group="g")
        for r, sheet in ((a, "x.kicad_sch"), (b, "y.kicad_sch")):
            r["sources"], r["evidence"] = ["oshw-r"], [{"schematic": sheet}]
        report = audit([a, b])
        self.assertIn("family", report["leaks"])
        self.assertIn("repository", report["leaks"])
        self.assertNotIn("project", report["leaks"])


if __name__ == "__main__":
    unittest.main()

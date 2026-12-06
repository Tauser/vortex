"""Author-generated electrical examples with measured ngspice receipts."""

import json
import math
from pathlib import Path

from .examples import ORIGINAL, kickoff
from .industrial_spice import divider, rl, rlc
from ..benchmark_data import file_sha

RECEIPTS = Path("datasets/factory/industrial/spice_receipts.json")

QUESTIONS = {
    "v(out)": ("What voltage is observed at the output?", "Qual tensão aparece na saída?"),
    "input_current": ("What current is drawn from the input source?", "Qual corrente é fornecida pela entrada?"),
    "out_real": ("What is the real component of the complex output ratio?", "Qual é a parte real da relação complexa de saída?"),
    "out_imag": ("What is the imaginary component of the complex output ratio?", "Qual é a parte imaginária da relação complexa de saída?"),
    "t_half": ("When does branch current reach half its steady value?", "Quando a corrente do ramo atinge metade do valor em regime?"),
    "i_sample": ("What is the branch current at the stated sample time?", "Qual é a corrente do ramo no instante de amostragem?"),
}
TOPOLOGIES = {
    "DC_OP": ("resistive source and loaded divider", "A source drives a series upper resistor; lower resistor and load shunt the output node.",
              "Uma fonte alimenta um resistor superior em série; o resistor inferior e a carga são dois ramos ao terra."),
    "AC": ("loaded RLC filter with capacitor ESR", "A unity AC source drives series source resistance and inductance; the load is parallel with the ESR-capacitor series branch.",
           "Uma fonte AC unitária alimenta resistência e indutância em série; a carga fica em paralelo com o ramo ESR-capacitor em série."),
    "TRAN": ("transient series RL with finite DCR", "A voltage step drives the coil inductance, its DCR and the external series resistance.",
             "Um degrau de tensão excita uma indutância e as resistências do enrolamento e de série."),
}


def validated_fixtures():
    import hashlib

    document = json.loads(RECEIPTS.read_text(encoding="utf-8"))
    fixtures = {fixture.id: fixture for fixture in (*divider(), *rlc(), *rl())}
    for item in document["fixtures"]:
        fixture = fixtures[item["id"]]
        if item["parameters"] != fixture.parameters or len(item["metrics"]) != len(fixture.checks) or item["analysis"] != fixture.analysis:
            raise ValueError("ngspice receipt parameters or coverage differ from the reference fixture")
        if hashlib.sha256(fixture.netlist.encode("ascii")).hexdigest() != item["netlist_sha256"]:
            raise ValueError("ngspice netlist changed since measurements")
        for metric, check in zip(item["metrics"], fixture.checks, strict=True):
            if metric["metric"] != check.marker or not metric["passed"] or not math.isclose(
                metric["simulated"], check.expected, abs_tol=check.abs_tol, rel_tol=check.rel_tol,
            ):
                raise ValueError(f"Fixture did not independently pass {fixture.id}: {check.marker}")
        yield fixture, item, document


def candidates(tier):
    receipt_sha = file_sha(RECEIPTS)
    for number, (fixture, item, document) in enumerate(validated_fixtures()):
        topology, en, pt = TOPOLOGIES[fixture.analysis]
        parameters = "; ".join(f"{name}={value:.9g}" for name, value in item["parameters"].items())
        for index, metric in enumerate(item["metrics"]):
            lang = "pt" if (number + index) % 2 else "en"
            if lang == "pt":
                prompt = (f"Analise a bancada de simulação ideal em {fixture.analysis}. {pt} "
                          f"Cenário {fixture.scenario}; parâmetros em SI: {parameters}. {QUESTIONS[metric['metric']][1]}")
                answer = (f"O ngspice mediu {metric['simulated']:.8g} {metric['unit']}. "
                          f"A referência analítica independente é {metric['analytical']:.8g} {metric['unit']}.")
            else:
                prompt = (f"Analyze the ideal {fixture.analysis} fixture. {en} "
                          f"Scenario {fixture.scenario}; SI parameters: {parameters}. {QUESTIONS[metric['metric']][0]}")
                answer = (f"ngspice measured {metric['simulated']:.8g} {metric['unit']}. "
                          f"The independent analytical reference is {metric['analytical']:.8g} {metric['unit']}.")
            row = kickoff(f"spice-{fixture.id}-{index+1}", "circuitos", lang, "advanced", "calculation",
                          prompt, answer, [ORIGINAL], f"spice:{fixture.analysis}")
            yield dict(row, assumptions=[item["assumptions"]], license="Autoral; uso interno",
                       validation_method="ngspice-measured-with-independent-analytical-reference",
                       evidence=[{"fixture": fixture.id, "topology": topology, "simulator": document["ngspice"],
                                  "report_sha256": document["source_report_sha256"], "receipt_sha256": receipt_sha,
                                  "netlist_sha256": item["netlist_sha256"], "measurement": metric}],
                       industrial_signature=["ngspice", fixture.analysis, fixture.scenario, metric["metric"]])

"""Deterministic fault isolation in authored, bounded bench models."""

from itertools import combinations

from .examples import ORIGINAL, kickoff

# Each observation model is conditioned on the stated isolated setup. Scripts do
# not turn the simulated signatures into claims about uncontrolled real devices.
CASES = (
    ("fused-aux-rail", "low voltage auxiliary rail with current-limited bench supply",
     ("input header energized", "voltage across fuse is high", "downstream current limit active", "rail comes up without load"),
     ("healthy", "open fuse", "downstream short", "missing input"), ("1001", "1100", "1011", "0000")),
    ("ldo-bias", "linear regulator with measured output and enable",
     ("upstream voltage present", "enable is asserted", "output recovers unloaded", "overload flag asserted"),
     ("healthy", "enable held low", "load short", "upstream disconnected"), ("1110", "1000", "1111", "0100")),
    ("brownout-sequence", "reset supervisor capture with time-correlated evidence",
     ("supply crosses reset threshold", "reset pin driven low", "watchdog record present", "reset occurs without load changes"),
     ("brownout", "manual reset", "watchdog", "capture missed reset"), ("1100", "0101", "0011", "0000")),
    ("logic-interface", "unidirectional logic connection on a current-limited fixture",
     ("source output changes", "receiver pad changes", "receiver decode flag changes", "continuity across conductor"),
     ("healthy", "open trace", "receiver disabled", "driver stuck"), ("1111", "1000", "1101", "0001")),
    ("repeated-uart", "UART loopback diagnostic with independent receive capture",
     ("transmit edge observed", "receive edge observed", "framing error", "loopback continuity"),
     ("healthy", "line open", "baud mismatch", "transmitter disabled"), ("1101", "1000", "1111", "0001")),
    ("buck-feedback", "isolated regulator model with UVLO and feedback observations",
     ("input above UVLO", "enable asserted", "switch node pulses", "output reading high"),
     ("regulation", "input below UVLO", "disabled", "feedback open causing high output"), ("1110", "0100", "1000", "1111")),
    ("fan-thermal", "thermal dummy-load assembly with fan command and instrumentation",
     ("fan drive present", "tachometer pulses", "heatsink rise high", "junction estimate far above heatsink"),
     ("healthy", "fan stalled", "thermal interface resistance high", "fan drive disabled"), ("1100", "1010", "1101", "0010")),
    ("filter-ringing", "low-voltage output with separate short-ground probe capture",
     ("ringing on original probe", "ringing on short-ground probe", "ringing follows load step", "supply mode changes"),
     ("stable", "probe-loop artifact", "true load transient", "mode transition"), ("0000", "1000", "1110", "1101")),
    ("adc-reference", "bench ADC with a stable external voltage source",
     ("reference shifted", "offset at zero", "gain changed", "codes frozen"),
     ("healthy", "reference drift", "input offset", "ADC conversion stopped"), ("0000", "1010", "0100", "0001")),
    ("connector-assembly", "continuity fixture across a two-channel cable",
     ("net A reaches pad A", "net B reaches pad B", "net A reaches pad B", "net B reaches pad A"),
     ("healthy", "A open", "connectors swapped", "A and B bridged"), ("1100", "0100", "0011", "1111")),
    ("shared-ground", "two powered modules with a shared-ground measurement",
     ("local rail correct", "ground offset under current", "signal valid at source", "signal valid at destination"),
     ("healthy", "ground resistance increased", "driver stuck", "local supply fault"), ("1011", "1110", "1000", "0000")),
    ("spi-select", "SPI bench with host-side and peripheral-side captures",
     ("SCLK present at peripheral", "chip-select asserted at peripheral", "MISO active at peripheral", "MISO visible at host"),
     ("healthy", "clock route open", "chip-select open", "MISO trace open"), ("1111", "0100", "1000", "1110")),
    ("relay-contact", "relay fixture with isolated continuity meter across contact",
     ("driver command asserted", "coil current detected", "load contact closed", "contact conducts with coil off"),
     ("healthy actuation", "open coil", "driver absent", "welded contact"), ("1110", "1000", "0000", "1111")),
    ("rc-node-step", "RC step experiment on an isolated dummy board",
     ("resistor current at first sample", "capacitor voltage rises", "steady capacitor voltage high", "source hits current limit"),
     ("healthy", "resistor open", "capacitor open with unloaded node", "capacitor short"), ("1110", "0000", "0010", "1001")),
    ("pullup-bank", "passive upstream signal pulled low and then released",
     ("node reaches low when driven", "node rises when released", "pull-up current during low", "node follows an unrelated net"),
     ("healthy", "pull-up open", "line stuck low", "adjacent-net bridge"), ("1110", "1000", "1010", "0001")),
    ("fault-latched", "timed protection flag and upstream measurement",
     ("input present", "fault latched", "output recovers after clearing", "fault recurs with load connected"),
     ("healthy", "persistent overload", "old transient latch", "missing source"), ("1010", "1101", "1110", "0000")),
    ("clock-divider-fault", "counter output and clock capture in an isolated digital fixture",
     ("input clock present", "enable active", "output transitions", "reset remains asserted"),
     ("healthy", "input clock lost", "counter disabled", "reset stuck"), ("1110", "0100", "1000", "1101")),
    ("stepper-single-phase-test", "unpowered continuity and low-energy excitation fixture",
     ("winding A continuous", "winding B continuous", "cross-winding continuity", "phase-A current observed"),
     ("healthy", "A open", "B open", "windings bridged"), ("1101", "0100", "1001", "1111")),
)


def matches(patterns, evidence):
    return [i for i, pattern in enumerate(patterns) if all(pattern[j] == value for j, value in evidence.items())]


def mask_matches(patterns, evidence):
    indices = {j for j in evidence}
    mask = sum(1 << (3 - j) for j in indices)
    observed = sum(int(value) << (3 - j) for j, value in evidence.items())
    return [i for i, pattern in enumerate(patterns) if int(pattern, 2) & mask == observed]


def candidates(tier):
    end = 18 if tier == 2 else 12
    for i, (family, setup, observations, faults, patterns) in enumerate(CASES[:end]):
        table = " | ".join(f"{fault}: {', '.join('yes' if bit == '1' else 'no' for bit in bits)}"
                           for fault, bits in zip(faults, patterns, strict=True))
        channels = ", ".join(observations)
        cases = []
        for fault_index, pattern in enumerate(patterns):
            cases.append((f"identify-{fault_index}", {j: bit for j, bit in enumerate(pattern)}, False))
        for j, k in combinations(range(4), 2):
            restricted = {j: patterns[0][j], k: patterns[0][k]}
            if len(matches(patterns, restricted)) == 2:
                cases.append((f"next-{j}-{k}", restricted, True))
        for index, (code, evidence, next_measurement) in enumerate(cases):
            labels = matches(patterns, evidence)
            if labels != mask_matches(patterns, evidence) or not labels:
                raise ValueError(f"Fault diagnosis disagrees between elimination methods: {family}")
            lang = "pt" if (i + index) % 2 else "en"
            observed = "; ".join(f"{observations[j]}={'yes' if value == '1' else 'no'}" for j, value in evidence.items())
            if next_measurement:
                left, right = labels
                distinguishing = [observations[j] for j in range(len(observations))
                                  if j not in evidence and patterns[left][j] != patterns[right][j]]
                if not distinguishing:
                    continue
                response = f"{faults[left]} / {faults[right]}. Next discriminating observation: {distinguishing[0]}."
                request = ("Informe as hipóteses ainda compatíveis e a primeira observação adicional que as distingue."
                           if lang == "pt" else "Give the remaining hypotheses and the first additional observation that distinguishes them.")
            else:
                response = f"{faults[labels[0]]}. Only its signature matches all observed states."
                request = ("Selecione a única hipótese compatível com os estados informados."
                           if lang == "pt" else "Select the only hypothesis consistent with the observed states.")
            if lang == "pt":
                prompt = (f"Bancada virtual isolada: {setup}. Ordem das observações: {channels}. "
                          f"Assinaturas calibradas, em inglês: {table}. Evidência disponível: {observed}. {request}")
                if next_measurement:
                    response = f"Hipóteses compatíveis: {faults[labels[0]]} e {faults[labels[1]]}. A primeira medição que as distingue é: {distinguishing[0]}."
                else:
                    response = f"Hipótese compatível: {faults[labels[0]]}. Sua assinatura coincide com todos os estados observados."
            else:
                prompt = (f"Isolated virtual fixture: {setup}. Observation order: {channels}. "
                          f"Calibrated signatures: {table}. Available evidence: {observed}. {request}")
            row = kickoff(f"diagnostic-{family}-{code}", "diagnostico", lang, "advanced", "calculation",
                          prompt, response, [ORIGINAL], f"diagnostic:{family}")
            yield dict(row, assumptions=["Single fault under a declared isolation and calibration model"],
                       license="Autoral; uso interno", validation_method="fault-table-and-independent-bitmask",
                       evidence=[{"hypotheses": faults, "observable_signatures": patterns, "observed": evidence,
                                  "compatible_indices": labels, "mode": code}],
                       industrial_signature=["fault", family, code])

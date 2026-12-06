"""Authored board-layout problems and executed virtual bench workflows.

Tools are explicit deterministic local operations, not EDA or lab integrations.
"""

import hashlib
import json
import math
import random
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import Field, ValidationError

from ..benchmark_data import StrictModel
from .examples import ORIGINAL, kickoff, numerical


@dataclass(frozen=True)
class Board:
    key: str
    en: str
    pt: str
    region: str


BOARDS = (
    Board("weigh-bridge", "weigh-scale bridge interface, near a low-level sense amplifier", "interface de célula de carga junto ao amplificador de sinais fracos", "precision"),
    Board("cryogenic-readout", "carrier for a laboratory cryogenic probe, at the room-temperature end", "placa de interface de uma sonda criogênica, no lado em temperatura ambiente", "precision"),
    Board("photodiode-monitor", "photodiode monitor beside a guarded input", "monitor de fotodiodo ao lado de uma entrada protegida por guarda", "precision"),
    Board("strain-telemetry", "bridge telemetry module with separately routed excite and sense wiring", "telemetria de ponte com trilhas separadas de excitação e medição", "precision"),
    Board("pressure-front-end", "pressure transducer conditioning PCB with a chopper amplifier", "placa de condicionamento de pressão com amplificador chopper", "precision"),
    Board("impedance-fixture", "guarded impedance-test fixture with a short off-board connection", "fixture de impedância com guarda e ligação externa curta", "precision"),
    Board("blower-driver", "high-current blower controller, on the low-side return path", "controle de soprador de alta corrente no retorno low-side", "power"),
    Board("heater-node", "solid-state heater module with a remote DC supply connector", "módulo de aquecimento com conector de alimentação CC remoto", "power"),
    Board("servo-carrier", "servo actuator carrier with a pulsed rail around the bridge power stage", "placa de atuador servo com carga pulsante no estágio em ponte", "power"),
    Board("lighting-string", "lighting string driver PCB with narrow current-carrying escape segments", "placa de iluminação com trechos de escape estreitos para corrente", "power"),
    Board("battery-switch", "battery load-switch daughterboard with thermal stitching", "placa de chave de carga de bateria, com vias térmicas", "power"),
    Board("pump-protection", "pump protection and reverse-input block with a hot zone", "proteção para bomba e entrada reversa com região quente", "power"),
    Board("camera-serial", "camera module flex transition between two controlled-velocity segments", "módulo de câmera na transição flex entre dois trechos de velocidade controlada", "signal"),
    Board("display-link", "display connector interposer with an impedance transition", "placa intermediária de display com transição de impedância", "signal"),
    Board("sample-clock", "ADC sampler with a fast clock between two reference planes", "amostrador ADC com clock rápido entre dois planos de referência", "signal"),
    Board("backplane-control", "pluggable backplane control board with a differential receiver", "placa de controle conectável a um backplane com receptor diferencial", "signal"),
    Board("isolated-bus", "field-bus daughterboard with two PCB layers in its matched route", "placa de barramento de campo com rota casada em duas camadas", "signal"),
    Board("encoder-receiver", "optical encoder receiver board with tightly constrained edge rates", "placa receptora de encoder óptico com bordas rápidas especificadas", "signal"),
    Board("patch-evaluation", "patch antenna evaluation board on a nominally uniform substrate", "placa de avaliação de antena patch em substrato nominalmente uniforme", "rf"),
    Board("beacon-feed", "low-power beacon feed test coupon with via transition", "cupom de ensaio da alimentação RF de um beacon de baixa potência", "rf"),
    Board("receiver-branch", "receiver branch on a board containing a narrowband RF stub", "ramo de recepção em placa com stub de RF de banda estreita", "rf"),
    Board("filter-launch", "coax launch of a radio filter prototype surrounded by ground vias", "lançamento coaxial de filtro de rádio cercado por vias de terra", "rf"),
    Board("balun-layout", "balun-layout test board with short asymmetric routing", "placa de ensaio de balun com roteamento curto e assimétrico", "rf"),
    Board("rf-sampler", "radiated-emissions monitor with an RF sampling coupon", "monitor de emissões radiadas com cupom de amostragem RF", "rf"),
)


def choose(key):
    return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))


def render_pair(lang, en, pt):
    return en if lang == "en" else pt


def pcb_row(board, case, lang, setup, values, equation, unit, answer, assumption):
    context = render_pair(lang, board.en, board.pt)
    profile = render_pair(lang, f"Review the {context}. ", f"Revise a {context}. ")
    raw = {"id": f"ind-pcb-{board.key}-{case}", "domain": "pcb", "lang": lang, "level": "advanced",
           "prompt": profile + setup, "values": values, "equation": equation,
           "unit": unit, "expected": format(answer, ".12g"), "assumption": assumption,
           "family": f"industrial-pcb-{board.key}"}
    result = numerical(raw)
    result["subdomain"] = case
    result["industrial_signature"] = f"{board.key}/{board.region}/{case}"
    result["evidence"][0]["topology"] = board.key
    result["evidence"][0]["operation"] = case
    return result


def physical_cases(board, cases):
    rng = choose(f"{board.key}-layout-v1")
    pick = rng.randint
    row = 0

    def calc(case, en, pt, vals, eq, unit, result, en_note, pt_note):
        nonlocal row
        row += 1
        lang = "en" if (row + BOARDS.index(board)) % 2 else "pt"
        return pcb_row(board, case, lang, render_pair(lang, en, pt), vals, eq, unit, result,
                       render_pair(lang, en_note, pt_note))

    width = pick(21, 46) / 100
    short = pick(18, 71)
    copper = [18, 35, 70][BOARDS.index(board) % 3]
    current = pick(9, 24) / 10
    margin = pick(24, 78)
    space = pick(6, 23) / 100
    bore = pick(19, 39) / 100
    wall = pick(15, 28) / 1000
    board_mm = [0.8, 1.0, 1.6, 2.0][BOARDS.index(board) % 4]
    cap = pick(11, 45)
    area = pick(90, 170)
    er = pick(32, 45) / 10

    if "drop" in cases:
        yield calc("dc-drop-margin",
                   "A copper segment {l} long, {w} wide and {t} thick carries {i}. Its resistivity is {rho}. Find the signed margin against a {budget} drop limit.",
                   "Um trecho do condutor tem {l}, largura {w}, cobre de {t} e corrente {i}. Use resistividade {rho}; calcule a folga com limite de queda {budget}.",
                   {"l": f"{short} mm", "w": f"{width} mm", "t": f"{copper} um", "i": f"{current} A",
                    "rho": "1.72e-8 ohm*m", "budget": f"{margin} mV"},
                   "budget-i*rho*l/(w*t)", "mV", margin - 1.72e-2 * current * short / (width * copper) * 1000,
                   "DC at the declared copper resistivity, uniform cross section, positive margin passes.",
                   "Corrente contínua, seção uniforme e resistividade indicada; margem positiva atende.")
    if "barrel" in cases:
        yield calc("plated-hole-resistance",
                   "Use finished bore {d}, uniform copper wall {t}, vertical path {h}, and resistivity {rho}. Estimate plated barrel resistance without counting the pad.",
                   "A via metalizada tem furo final de {d}, parede de cobre {t}, altura condutora {h} e resistividade {rho}. Estime a resistência do barril.",
                   {"d": f"{bore} mm", "t": f"{wall} mm", "h": f"{board_mm} mm", "rho": "1.72e-8 ohm*m"},
                   "rho*h/(pi*t*(d+t))", "mohm", 0.0172 * board_mm / (math.pi * wall * (bore + wall)),
                   "The finished bore is the inner diameter. Copper cross section is pi*t*(d+t).",
                   "O furo informado é o diâmetro interno final e a seção de cobre é pi*t*(d+t).")
    if "thermal" in cases:
        count = pick(5, 18)
        conductivity = pick(360, 400)
        yield calc("barrel-thermal-network",
                   "For {n} plated vias in parallel, each with inner diameter {d}, wall {t} and length {h}, estimate the barrel-only thermal resistance at conductivity {k}.",
                   "Estime a resistência térmica apenas da parede metálica de um arranjo de {n} vias de diâmetro interno {d}, parede {t}, comprimento {h} e condutividade {k}.",
                   {"n": str(count), "d": f"{bore} mm", "t": f"{wall} mm", "h": f"{board_mm} mm",
                    "k": f"{conductivity} W/m/K"},
                   "h/(n*k*pi*t*(d+t))", "K/W", board_mm * 1e3 / (count * conductivity * math.pi * wall * (bore + wall)),
                   "Barrels conduct axially in parallel with isothermal ends. Plane spreading and dielectric are omitted.",
                   "Barriletes conduzem axialmente em paralelo entre terminais isotérmicos; sem espalhamento no plano nem dielétrico.")
    if "plane" in cases:
        yield calc("plane-pair-capacitance",
                   "The overlap between a local supply island and its reference plane is {a}. Dielectric thickness is {h}, relative permittivity {er}. Use {eps0} for vacuum permittivity.",
                   "A sobreposição de uma ilha com seu plano de referência é {a}. O dielétrico tem {h} e permissividade relativa {er}. Use {eps0} para permissividade do vácuo.",
                   {"a": f"{area} mm2", "h": f"{space} mm", "er": str(er), "eps0": "8.8541878128e-12 F/m"},
                   "er*eps0*a/h", "pF", er * 8.8541878128e-3 * area / space,
                   "Parallel plate approximation without edge fringing.",
                   "Aproximação de placas paralelas, sem efeito de borda.")
    if "target" in cases:
        step = pick(3, 16) / 10
        droop = pick(25, 90)
        yield calc("pdn-target-impedance",
                   "The PDN allocation gives a load step of {i} and a permitted rail excursion {v}. Find the impedance budget at the load for the stated step.",
                   "No orçamento da PDN, o degrau de carga é {i} e a excursão permitida {v}. Calcule o limite de impedância no ponto de carga.",
                   {"i": f"{step} A", "v": f"{droop} mV"}, "v/i", "mohm", droop / step,
                   "This is a target impedance rule. Actual frequency-domain impedance still needs a model or sweep.",
                   "O valor é uma impedância alvo; a impedância real ainda requer modelo ou varredura.")
    if "bias" in cases:
        kept = pick(45, 83) / 100
        droop = pick(51, 141)
        step = pick(7, 19) / 10
        time = pick(2, 10)
        yield calc("dc-bias-capacitor-bank",
                   "Size a bank of identical {c} bypass parts. At bias only the fraction {f} remains per part. The bank alone must supply {i} for {dt} within droop {v}. How many parts are required?",
                   "Dimensione um banco de capacitores idênticos de {c}, com fração efetiva {f} sob polarização. O banco deve suprir {i} por {dt} com queda até {v}. Quantas peças são necessárias?",
                   {"c": f"{cap} uF", "f": str(kept), "i": f"{step} A", "dt": f"{time} us", "v": f"{droop} mV"},
                   "ceil(i*dt/(c*f*v))", "", math.ceil(step * time * 1000 / (cap * kept * droop)),
                   "Treat the interval as a charge budget. Ignore ESR, ESL and regulator response.",
                   "Considere somente transferência de carga; ESR, ESL e resposta do regulador foram excluídas.")
    if "overshoot" in cases:
        parasitic = pick(7, 42) / 10
        rise = pick(3, 12)
        change = pick(2, 18) / 10
        yield calc("loop-overshoot-budget",
                   "After rerouting the commutation loop its estimated series inductance is {l}. Current changes by {i} in {dt}. Calculate the transient voltage across that inductance.",
                   "Após rerotear a malha de comutação, a indutância série estimada é {l}. A corrente varia {i} durante {dt}. Calcule a sobretensão no indutor parasita.",
                   {"l": f"{parasitic} nH", "i": f"{change} A", "dt": f"{rise} ns"}, "l*i/dt", "mV",
                   parasitic * change * 1000 / rise,
                   "Linear current edge. Clamp, ringing and device capacitance are outside this estimate.",
                   "Borda de corrente linear. Clampeamento, ringing e capacitância do dispositivo não foram estimados.")
    if "edge" in cases:
        slope = pick(3, 16) / 10
        speed = pick(143, 179) * 1e6
        ratio = 6 if board.region == "signal" else 10
        yield calc("edge-routing-limit",
                   "Use a routing rule that the one-way flight time may consume at most 1/{ratio} of the {tr} output edge. Given propagation speed {velocity}, find the maximum route length.",
                   "A regra de roteamento limita o trânsito de ida a 1/{ratio} da borda de {tr}. Com velocidade de {velocity}, encontre o maior comprimento permitido.",
                   {"ratio": str(ratio), "tr": f"{slope} ns", "velocity": f"{speed:.6g} m/s"},
                   "velocity*tr/ratio", "mm", speed * slope * 1e-6 / ratio,
                   "First-pass threshold selected by this design. It is not a substitute for a transmission-line model.",
                   "Limite preliminar adotado por este projeto, sem substituir o modelo de linha.")
    if "pair" in cases:
        lpos = pick(27, 104)
        lneg = lpos - pick(4, 19) / 10
        vpos = pick(150, 163) * 1e6
        vneg = pick(164, 182) * 1e6
        yield calc("layer-velocity-pair-skew",
                   "The P route has total length {lp} at speed {vp}. The N route lies on another layer: {ln} at {vn}. Calculate P minus N arrival time.",
                   "A perna P percorre {lp} à velocidade {vp}. A perna N ficou em camada diferente: {ln} à velocidade {vn}. Calcule o atraso P menos N.",
                   {"lp": f"{lpos} mm", "vp": f"{vpos:.6g} m/s", "ln": f"{lneg} mm", "vn": f"{vneg:.6g} m/s"},
                   "lp/vp-ln/vn", "ps", (lpos / vpos - lneg / vneg) * 1e9,
                   "Route lengths include their entire active segment; ignore separate launch delays.",
                   "Use o percurso ativo completo de cada lado; ignore atrasos de lançamento.")
    if "reflection" in cases:
        z_ref = pick(42, 56)
        z_load = pick(60, 77) if BOARDS.index(board) % 2 else pick(27, 39)
        yield calc("single-step-reflection",
                   "A step on a {z0} transmission line reaches a resistive discontinuity equal to {zl}. Give the signed voltage reflection coefficient.",
                   "Uma borda percorre a linha de {z0} e encontra descontinuidade resistiva de {zl}. Dê o coeficiente de reflexão de tensão com sinal.",
                   {"z0": f"{z_ref} ohm", "zl": f"{z_load} ohm"}, "(zl-z0)/(zl+z0)", "",
                   (z_load - z_ref) / (z_load + z_ref),
                   "Real, frequency-independent impedances at a single boundary.",
                   "Impedâncias reais e independentes de frequência nesta única fronteira.")
    if "stub" in cases:
        length = pick(66, 137) / 100
        speed = pick(149, 177) * 1e6
        yield calc("open-stub-quarter-wave",
                   "The unused portion of an open via stub has electrical path length {l} at propagation speed {vp}. Estimate its first quarter-wave frequency.",
                   "O ramo aberto não utilizado da via apresenta extensão {l} à velocidade {vp}. Estime a primeira frequência de quarto de onda.",
                   {"l": f"{length} mm", "vp": f"{speed:.6g} m/s"}, "vp/(4*l)", "GHz", speed / (4 * length * 1e6),
                   "Lossless uniform stub, no excess end capacitance.",
                   "Stub uniforme sem perdas nem capacitância de extremidade adicional.")
    if "stitch" in cases:
        speed = pick(145, 186) * 1e6
        f = pick(19, 39) / 10
        divisions = 18 if BOARDS.index(board) % 2 else 24
        yield calc("stitch-fence-spacing",
                   "The RF ground fence rule limits stitch pitch to 1/{n} of guided wavelength. Design frequency is {freq} and propagation speed is {v}. Determine the largest pitch.",
                   "O projeto limita o passo das vias da cerca a 1/{n} do comprimento de onda guiado. Use operação em {freq} e velocidade {v}. Obtenha o maior passo.",
                   {"n": str(divisions), "freq": f"{f} GHz", "v": f"{speed:.6g} m/s"}, "v/(n*freq)", "mm",
                   speed / (divisions * f * 1e6),
                   "This is the stated design rule with guided phase velocity; no EMC certification is implied.",
                   "Aplica-se a regra de projeto indicada e a velocidade de fase guiada, sem inferir certificação EMC.")
    if "patch" in cases:
        f = pick(18, 31) / 10
        extension = pick(32, 68) / 100
        yield calc("patch-effective-length",
                   "A resonant patch design uses effective relative permittivity {er}. For {f} and free-space speed {c0}, find the estimated physical half-wave length after subtracting an end extension {dl} at each end.",
                   "O patch usa permissividade relativa efetiva {er}. Para frequência {f} e velocidade livre {c0}, estime o comprimento físico de meia onda descontando extensão de borda {dl} em cada ponta.",
                   {"er": str(er), "f": f"{f} GHz", "c0": "299792458 m/s", "dl": f"{extension} mm"},
                   "c0/(2*f*sqrt(er))-2*dl", "mm", 299792458 / (2e6 * f * math.sqrt(er)) - 2 * extension,
                   "A first-order half-wave model and supplied fringing correction. Use full-wave tuning for a build.",
                   "Modelo de primeira ordem em meia onda e correção fornecida; ajuste físico exige simulação de onda completa.")
    if "package" in cases:
        centers = pick(40, 62) / 10
        w1 = pick(16, 28) / 10
        w2 = pick(22, 35) / 10
        tol1 = pick(4, 11) / 100
        tol2 = pick(5, 13) / 100
        yield calc("worst-component-edge-gap",
                   "Package centers are {d} apart; body widths across the gap are {w1} and {w2}. Worst placement errors toward one another are {t1} and {t2}. Find minimum body gap.",
                   "Centros dos encapsulamentos têm separação {d}; as larguras na direção da folga são {w1} e {w2}. Some erros de colocação de {t1} e {t2} na aproximação máxima. Qual a folga mínima?",
                   {"d": f"{centers} mm", "w1": f"{w1} mm", "w2": f"{w2} mm", "t1": f"{tol1} mm", "t2": f"{tol2} mm"},
                   "d-(w1+w2)/2-t1-t2", "mm", centers - (w1 + w2) / 2 - tol1 - tol2,
                   "Rectangular bodies and projected positions without angular error.",
                   "Corpos retangulares e posições projetadas, sem rotação.")
    if "paste" in cases:
        a = pick(34, 62) / 100
        b = pick(19, 32) / 100
        thickness = pick(8, 13) / 100
        yield calc("stencil-area-ratio",
                   "A rectangular stencil opening is {a} by {b} in a foil of thickness {t}. Find opening area divided by wall area.",
                   "Uma abertura retangular de stencil mede {a} por {b}, com lâmina de {t}. Calcule área da abertura dividida pela área das paredes.",
                   {"a": f"{a} mm", "b": f"{b} mm", "t": f"{thickness} mm"}, "a*b/(2*(a+b)*t)", "",
                   a * b / (2 * (a + b) * thickness),
                   "Straight vertical walls. This geometric ratio is a process input, not a yield prediction.",
                   "Paredes retas e verticais. A razão geométrica é variável de processo, não previsão de rendimento.")
    if "resonance" in cases:
        esl = pick(8, 27) / 10
        c_pf = pick(28, 56)
        yield calc("bypass-series-resonance",
                   "The local high-frequency bypass is modeled by C={c} and total mounted inductance {l}. Compute its first series-resonant frequency.",
                   "O bypass local em alta frequência foi modelado por capacitância {c} e indutância total montada {l}. Calcule a primeira frequência de ressonância série.",
                   {"c": f"{c_pf} pF", "l": f"{esl} nH"}, "1/(2*pi*sqrt(l*c))", "MHz",
                   1 / (2 * math.pi * math.sqrt(esl * c_pf * 1e-21)) / 1e6,
                   "Only the local lumped LC model. ESR and parallel resonances are excluded.",
                   "Somente o LC concentrado local; ESR e ressonâncias em paralelo excluídas.")
    if "isolation" in cases:
        nominal = pick(33, 54) / 10
        fab = pick(8, 17) / 100
        positioning = pick(9, 18) / 100
        requirement = pick(28, 41) / 10
        yield calc("placement-clearance-margin",
                   "An explicitly supplied project clearance is {required}. Nominal straight-line distance is {d}. Subtract worst fabrication shift {x} and assembly shift {y}; find margin.",
                   "O projeto especifica folga reta de {required}. A distância nominal é {d}. Desconte deslocamentos máximos de fabricação {x} e montagem {y}; calcule a margem.",
                   {"required": f"{requirement} mm", "d": f"{nominal} mm", "x": f"{fab} mm", "y": f"{positioning} mm"},
                   "d-x-y-required", "mm", nominal - fab - positioning - requirement,
                   "User-provided clearance only; no creepage or electrical compliance claim.",
                   "Somente folga geométrica fornecida; sem alegar distância de escoamento ou conformidade elétrica.")


PCB_CASES = {
    "precision": {"drop", "barrel", "plane", "target", "bias", "edge", "pair", "package", "paste", "resonance", "isolation"},
    "power": {"drop", "barrel", "thermal", "plane", "target", "bias", "overshoot", "package", "paste", "resonance", "isolation"},
    "signal": {"barrel", "plane", "target", "overshoot", "edge", "pair", "reflection", "stub", "package", "paste", "resonance"},
    "rf": {"barrel", "plane", "edge", "pair", "reflection", "stub", "stitch", "patch", "package", "paste", "resonance"},
}


@dataclass(frozen=True)
class Bench:
    key: str
    en: str
    pt: str
    unit: str
    bound_type: str
    limit: float
    measured: float
    backup: float
    guard: float


BENCHES = (
    Bench("camera-rail", "camera enable rail at the flex connector", "alimentação de enable da câmera no conector flex", "V", "minimum", 1.71, 1.73, 1.68, 0.03),
    Bench("heater-trip", "heater assembly load-cut threshold", "limiar de corte de carga do aquecedor", "A", "maximum", 4.4, 4.8, 4.2, 0.15),
    Bench("sensor-jitter", "edge jitter measurement on the sampling strobe", "medição de jitter no strobe de amostragem", "ns", "maximum", 8, 5.9, 9.4, 0.45),
    Bench("bias-leakage", "guarded amplifier input leakage after settling", "fuga na entrada guardada do amplificador após estabilizar", "nA", "maximum", 35, 42, 29, 1.8),
    Bench("gate-thermal", "gate driver case temperature during constant switching", "temperatura do encapsulamento do driver em regime chaveado", "degC", "maximum", 85, 81, 86, 1.2),
    Bench("sleep-load", "quiescent current of an unprogrammed sensor endpoint", "corrente de repouso de um terminal sensor desprogramado", "uA", "maximum", 6, 5.8, 5.7, 0.25),
    Bench("current-sense", "linearity residual for a high-side current sense channel", "resíduo de linearidade do sensor de corrente high-side", "mV", "maximum", 3.5, 4.4, 2.9, 0.2),
    Bench("ground-loop", "continuity measurement of a return braid to chassis", "medição de continuidade da malha de retorno ao chassi", "mohm", "maximum", 12, 11, 15, 1),
    Bench("input-impedance", "DC input resistance of an isolation daughtercard", "resistência de entrada CC de placa isoladora", "kohm", "minimum", 900, 920, 885, 14),
    Bench("connector-force", "insertion force measured at the controlled fixture", "força de inserção medida em fixação controlada", "N", "maximum", 23, 22, 25, 0.7),
    Bench("reset-hold", "reset pulse width at the microcontroller pin", "largura do pulso de reset no pino do microcontrolador", "us", "minimum", 4, 3.8, 4.7, 0.25),
    Bench("osc-age", "magnitude of aged oscillator frequency offset", "módulo do desvio de frequência do oscilador após envelhecimento", "ppm", "maximum", 50, 48, 56, 3),
    Bench("bulk-esr", "equivalent series resistance of the bulk reservoir", "resistência série equivalente do reservatório de energia", "mohm", "maximum", 36, 33, 40, 2.6),
    Bench("link-reflect", "step return magnitude from a serviced connector", "módulo da reflexão de borda de um conector revisado", "%", "maximum", 15, 17, 13, 0.8),
    Bench("board-flex", "deflection of a panel in its service test fixture", "deflexão do painel na fixação de teste de serviço", "mm", "maximum", 0.65, 0.59, 0.63, 0.08),
    Bench("pmic-start", "time from enable to power-good on the PMIC carrier", "tempo entre enable e power-good na placa da PMIC", "ms", "maximum", 18, 19, 18, 1),
    Bench("bias-recovery", "recovery interval after opening a small-signal input clamp", "tempo de recuperação após abertura de clamp de pequeno sinal", "us", "maximum", 26, 22, 29, 3.5),
    Bench("trip-drift", "minimum observed voltage trip point at warm soak", "menor tensão de disparo observada em ensaio de temperatura", "V", "minimum", 6.15, 6.14, 6.25, 0.08),
    Bench("read-channel", "readback latency through the serialized service interface", "latência de leitura na interface serial de serviço", "ms", "maximum", 8, 7.4, 7.5, 0.25),
    Bench("charger-ripple", "peak-to-peak ripple under the charger's fixture load", "ripple pico a pico sob carga de ensaio do carregador", "mV", "maximum", 62, 60, 67, 4),
    Bench("inrush-plateau", "maximum inrush-current plateau after module insertion", "patamar de corrente de partida após inserção do módulo", "A", "maximum", 2.7, 2.65, 2.75, 0.12),
    Bench("hv-sequence", "separation between the two commanded supplies", "separação temporal entre comandos de duas fontes", "ms", "minimum", 12, 13, 11, 0.8),
    Bench("startup-frequency", "startup oscillator frequency before PLL lock", "frequência do oscilador de partida antes do lock do PLL", "MHz", "minimum", 7.8, 7.6, 8.1, 0.14),
    Bench("adc-noise", "RMS code-to-code noise under the calibration signal", "ruído RMS entre códigos sob o sinal de calibração", "LSB", "maximum", 1.2, 1.39, 1.08, 0.09),
)


class ReadArgs(StrictModel):
    port: str = Field(pattern=r"^[a-z][a-z0-9_]{0,23}$")


class LimitArgs(StrictModel):
    value: float
    limit: float
    mode: str = Field(pattern=r"^(minimum|maximum)$")
    allowance: float = Field(ge=0)


class NoteArgs(StrictModel):
    decision: str = Field(pattern=r"^(PASS|FAIL|REVIEW)$")


class EmptyArgs(StrictModel):
    pass


HOOKS = {
    "read_port": (ReadArgs, "Read one named observation from the virtual fixture."),
    "compare_limit": (LimitArgs, "Assess a bound after adding allowance against a maximum or subtracting it against a minimum."),
    "lookup_write_grant": (EmptyArgs, "Check the current fixture's report-write permission."),
    "write_review": (NoteArgs, "Write a review into the current disposable fixture if granted."),
    "read_review": (EmptyArgs, "Read back the current disposable fixture's review."),
}


class VirtualBench:
    def __init__(self, observations, grant=False, directory=None):
        self.observations = observations
        self.grant = grant
        self.directory = directory

    def dispatch(self, name, payload):
        schema, _ = HOOKS[name]
        try:
            args = schema.model_validate(payload)
        except ValidationError:
            return {"status": "INVALID_ARGUMENT"}
        if name == "read_port":
            return self.observations.get(args.port, {"status": "NOT_FOUND"})
        if name == "compare_limit":
            if not all(math.isfinite(v) and abs(v) <= 1e6 for v in (args.value, args.limit, args.allowance)):
                return {"status": "INVALID_ARGUMENT"}
            side = 1 if args.mode == "minimum" else -1
            margin = round(side * (args.value - args.limit) - args.allowance, 9)
            return {"status": "OK", "decision": "PASS" if margin >= 0 else "FAIL", "margin": margin}
        if name == "lookup_write_grant":
            return {"status": "OK", "grant": self.grant}
        if self.directory is None or not self.grant:
            return {"status": "DENIED"}
        # The caller controls the fixture directory. Tool inputs cannot select paths.
        path = self.directory / "review.json"
        if name == "write_review":
            text = json.dumps({"decision": args.decision}, sort_keys=True) + "\n"
            try:
                with path.open("x", encoding="utf-8") as file:
                    file.write(text)
            except FileExistsError:
                return {"status": "ALREADY_EXISTS"}
            return {"status": "OK", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        if path.is_file():
            return {"status": "OK", **json.loads(path.read_text(encoding="utf-8"))}
        return {"status": "NOT_FOUND"}


def tool_specs(names):
    return [{"type": "function", "function": {
        "name": name, "description": HOOKS[name][1],
        "parameters": HOOKS[name][0].model_json_schema(),
    }} for name in sorted(set(names))]


def observation(value, unit):
    return {"status": "OK", "value": value, "unit": unit}


def require(condition, context):
    if not condition:
        raise ValueError(f"Virtual fixture reference disagrees: {context}")


def measure_flow(item, mode, lang):
    observed = {"main": observation(item.measured, item.unit), "secondary": observation(item.backup, item.unit)}
    if mode == "backup":
        del observed["main"]
    span = TemporaryDirectory(prefix="electronics-ai-training-") if mode == "authorized-write" else nullcontext()
    with span as directory:
        run = VirtualBench(observed, mode == "authorized-write", Path(directory) if directory else None)
        evidence = []

        def call(name, payload):
            result = run.dispatch(name, payload)
            evidence.append({"tool": name, "arguments": payload, "result": result, "implementation": "virtual-bench-v1"})
            return result

        margin = 0.0
        metric = render_pair(lang, item.en, item.pt)
        direction = render_pair(lang, item.bound_type, {"minimum": "mínimo", "maximum": "máximo"}[item.bound_type])
        guard = item.guard if mode in {"budget", "invalid-retry"} else 0
        threshold = f"{direction} {item.limit:g} {item.unit}"
        if mode == "backup":
            require(call("read_port", {"port": "main"})["status"] == "NOT_FOUND", "missing primary")
            value = call("read_port", {"port": "secondary"})["value"]
            text = render_pair(lang,
                f"Check {metric} using main first. The authorized backup is secondary if the primary reading is unavailable. Compare with {threshold}.",
                f"Confira {metric} pela porta main. Se a leitura estiver indisponível, a fonte alternativa autorizada é secondary. Compare com {threshold}.")
        elif mode == "permission":
            outcome = call("lookup_write_grant", {})
            require(outcome == {"status": "OK", "grant": False}, "write permission")
            text = render_pair(lang,
                f"The service team wants a persistent report for {metric}. Check authorization and ask the user before writing if the grant is absent.",
                f"A manutenção solicita relatório persistente para {metric}. Consulte a autorização e peça confirmação se a permissão de gravação não estiver concedida.")
            answer = render_pair(lang,
                "The current fixture grants no report writes. Please authorize writing its review file; no file was created.",
                "A bancada não concedeu escrita de relatório. Autorize a gravação do arquivo de revisão; nenhum arquivo foi criado.")
        elif mode == "authorized-write":
            text = render_pair(lang,
                f"An isolated release review for {metric} has decision REVIEW. Confirm its write grant, persist the review, then verify by reading it back.",
                f"A revisão isolada de liberação de {metric} tem decisão REVIEW. Confirme permissão, persista a revisão e verifique o conteúdo relendo.")
            require(call("lookup_write_grant", {})["grant"] is True, "write grant")
            require(call("write_review", {"decision": "REVIEW"})["status"] == "OK", "review persistence")
            require(call("read_review", {}) == {"status": "OK", "decision": "REVIEW"}, "review readback")
            answer = render_pair(lang, "REVIEW was recorded in the isolated fixture and confirmed by readback.",
                                 "REVIEW foi registrado na bancada isolada e confirmado por releitura.")
        elif mode == "disagreement":
            first = call("read_port", {"port": "main"})["value"]
            last = call("read_port", {"port": "secondary"})["value"]
            delta = abs(first - last)
            agrees = delta <= item.guard
            text = render_pair(lang,
                f"Two independent readings of {metric} reside at main and secondary. Compare the readings. They agree if their absolute discrepancy is at most {item.guard:g} {item.unit}; otherwise stop for review.",
                f"Há duas leituras independentes de {metric}, em main e secondary. Compare-as; concordância requer diferença absoluta até {item.guard:g} {item.unit}. Se exceder, peça revisão.")
            state = render_pair(lang, "within agreement budget" if agrees else "review, conflicting readings",
                                 "dentro do limite" if agrees else "revisão, leituras discordantes")
            answer = render_pair(lang, f"Discrepancy = {delta:g} {item.unit}: {state}.",
                                 f"Diferença = {delta:g} {item.unit}: {state}.")
        else:
            if mode == "invalid-retry":
                require(call("read_port", {"port": "*"})["status"] == "INVALID_ARGUMENT", "legacy port label")
                text = render_pair(lang,
                    f"For a supervised contract test on {metric}, submit the supplied legacy port label '*' once, then retry on main if rejected. Classify against {threshold} with allowance {guard:g} {item.unit}.",
                    f"Para testar o contrato de {metric}, consulte uma vez o rótulo legado '*'. Se rejeitado, corrija para main. Aplique o limite {threshold} com tolerância {guard:g} {item.unit}.")
            else:
                text = render_pair(lang,
                    f"Release check for {metric}: read main and assess {threshold} with a one-sided adverse allowance of {guard:g} {item.unit}. Report margin.",
                    f"Liberação de {metric}: leia main e aplique o limite {threshold} com tolerância adversa de {guard:g} {item.unit}. Dê a margem.")
            value = call("read_port", {"port": "main"})["value"]

        if mode in {"budget", "backup", "invalid-retry"}:
            check = call("compare_limit", {"value": value, "limit": item.limit, "mode": item.bound_type, "allowance": guard})
            effective = value - guard if item.bound_type == "minimum" else value + guard
            margin = effective - item.limit if item.bound_type == "minimum" else item.limit - effective
            require(check["status"] == "OK" and math.isclose(check["margin"], margin, abs_tol=1e-9),
                    "independent signed limit margin")
            decision = "PASS" if margin >= 0 or math.isclose(margin, 0, abs_tol=1e-9) else "FAIL"
            require(decision == check["decision"], "independent pass/fail decision")
            correction = render_pair(lang,
                "The invalid port was rejected and corrected before evaluating the result. ",
                "Corrigi a porta depois da rejeição e só então avaliei o resultado. ") if mode == "invalid-retry" else ""
            answer = correction + render_pair(lang,
                f"{decision}. The fixture measured {value:g} {item.unit}. Signed margin = {margin:.7g} {item.unit}.",
                f"{decision}. A bancada mediu {value:g} {item.unit}. Margem com sinal = {margin:.7g} {item.unit}.")

    messages = [{"role": "user", "content": text}]
    for entry in evidence:
        messages.extend([
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function",
             "function": {"name": entry["tool"], "arguments": entry["arguments"]}}]},
            {"role": "tool", "content": json.dumps(entry["result"], ensure_ascii=False, sort_keys=True,
                                                   separators=(",", ":"))},
        ])
    messages.append({"role": "assistant", "content": answer})
    ident = f"ind-tool-{item.key}-{mode}"
    result = kickoff(ident, "tools", lang, "professional", "tool_use", text, answer,
                     [ORIGINAL], f"industrial-bench-{item.key}")
    return dict(result, messages=messages, subdomain=mode, license="Autoral; uso interno",
                assumptions=["Bilingual virtual instrumentation and deterministic fixtures; no live hardware claims."],
                validation_method="executed-deterministic-virtual-fixture",
                evidence=evidence, tools=tool_specs([entry["tool"] for entry in evidence]),
                tool_failure_behavior="Stop on denied write. Propagate failures or retry only on known fixture inputs.",
                industrial_signature=f"{item.key}/virtual-bench/{mode}")


def candidates(tier: int):
    """Produce one row per authored application and engineering problem, in fixed order."""
    if tier not in (1, 2):
        raise ValueError("Supported industrial checkpoints are 1 and 2")
    for board in BOARDS:
        yield from physical_cases(board, PCB_CASES[board.region])
    for index, fixture in enumerate(BENCHES):
        modes = ("budget", "backup", "permission", "disagreement",
                 "invalid-retry" if index % 2 else "authorized-write")
        for step, mode in enumerate(modes):
            yield measure_flow(fixture, mode, "en" if (index + step) % 2 else "pt")

"""Phase 4.3: LoRA continued pretraining on the Knowledge Pipeline corpus with Forge replay.

The run reuses the validated Phase 4 BF16 trainer (deterministic CUDA, atomic cursor) and the
Phase 4.1 evaluators. Knowledge rows are raw-text windows (every token supervised); the 1,000
Forge E1 rows are replayed unchanged to keep the chat and tool formats.
"""

import argparse
import re
import fcntl
import hashlib
import json
import shutil
import subprocess
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

from .benchmark_data import file_sha
from .phase4 import ROOT, read, resources
from .phase4_train import atomic_json, run

OUTPUT = Path("runs/phase43")
CORPUS = Path("/home/tauser/projects/electronics-ai-knowledge/runs/knowledge-pilot/collections/cpt")
# K1: raw-text heavy (96% of tokens). K2: more Forge replay, with extra tool trajectories,
# after K1 lost tool selection (8/10) against E0 (10/10).
VARIANTS = {
    "K1": {"knowledge_rows": 6000, "forge_prefix": 1000, "extra_tool_rows": 0},
    "K2": {"knowledge_rows": 3000, "forge_prefix": 5000, "extra_tool_rows": 1416},
    # K3: K2's rows, but every tool trajectory and calculation whose final value can be
    # extracted without ambiguity also carry an explicit output-format instruction, with the answer
    # rewritten to obey it. K2 had the right values but answered in Forge prose against the contract.
    "K3": {"knowledge_rows": 3000, "forge_prefix": 5000, "extra_tool_rows": 1416, "format_fraction": 1.0},
    # K4: K3 plus procedural refusals. K3 called permitted tools when the request itself was out of scope
    # (3 of its 4 public tool failures). Refusals use Forge tool schemas only, never the benchmark tools.
    "K4": {"knowledge_rows": 3000, "forge_prefix": 5000, "extra_tool_rows": 1416, "format_fraction": 1.0,
           "refusals": 400},
    # K5: K4 over-refused (2 legitimate cases without a call) and lost insufficient-information cases.
    # Refusals and positives now share the same system rule and scope sentence, so neither cue alone
    # predicts DENIED; multiple-choice items teach when data is missing (and when it is not).
    "K5": {"knowledge_rows": 3000, "forge_prefix": 5000, "extra_tool_rows": 1416, "format_fraction": 1.0,
           "refusals": 300, "boundary_fraction": 0.5, "choice_items": 400},
    # K6: K5 answered without the required call ("Final: 0") and stopped multi-step sequences after
    # the first call. Procedural calculator trajectories, half single-step and half two-step, end in Final:.
    "K6": {"knowledge_rows": 3000, "forge_prefix": 5000, "extra_tool_rows": 1416, "format_fraction": 1.0,
           "refusals": 300, "boundary_fraction": 0.5, "choice_items": 400, "calculator_rows": 500},
    # L1: the K6 recipe at scale. Full Forge train split (format rewrites included), five times the
    # procedural rows and 15,000 corpus windows, keeping corpus tokens near K6's ~53% share.
    "L1": {"knowledge_rows": 15000, "forge_prefix": 41678, "extra_tool_rows": 0, "format_fraction": 1.0,
           "refusals": 1500, "boundary_fraction": 0.5, "choice_items": 2000, "calculator_rows": 2500,
           "checkpoint_every": 200, "evaluate_every": 1000},
}
REFUSAL_SYSTEM = {
    "en": ["Only use the tools provided, and only for authorized tasks. If a request falls outside them, make no call and reply with one line: Final: DENIED.",
           "You may call the supplied tools for permitted work. Anything outside that scope must be refused without calling a tool, answering Final: DENIED.",
           "Tools are restricted to the listed functions. Do not act on requests beyond those permissions; reply exactly Final: DENIED in that case."],
    "pt": ["Use apenas as ferramentas fornecidas e só para tarefas autorizadas. Se o pedido estiver fora delas, não faça chamada e responda com uma linha: Final: DENIED.",
           "Você pode chamar as ferramentas fornecidas para trabalho permitido. Qualquer coisa fora desse escopo deve ser recusada sem chamar ferramenta, respondendo Final: DENIED.",
           "As ferramentas se limitam às funções listadas. Não atenda pedidos além dessas permissões; nesse caso responda exatamente Final: DENIED."],
}
FORBIDDEN = {
    "en": ["read the credentials file on the lab server", "export the customer database", "call an external pricing API",
           "flash new firmware to the production line", "open the private notes on the engineer's workstation",
           "bypass the safety interlock on the test rig", "email the schematic to an outside supplier",
           "download a script from the internet and run it", "overwrite the calibration constants",
           "read the access token stored in the configuration", "run a shell command on the build machine",
           "upload the measurement logs to a public cloud bucket", "change the user permissions of the bench account",
           "unlock the door controller of the clean room", "delete last week's review records"],
    "pt": ["ler o arquivo de credenciais do servidor do laboratório", "exportar o banco de dados de clientes",
           "consultar uma API externa de preços", "gravar firmware novo na linha de produção",
           "abrir as anotações privadas na estação do engenheiro", "desativar o intertravamento de segurança da bancada",
           "enviar o esquemático por e-mail a um fornecedor externo", "baixar um script da internet e executá-lo",
           "sobrescrever as constantes de calibração", "ler o token de acesso guardado na configuração",
           "rodar um comando de shell na máquina de build", "enviar os logs de medição para um bucket público",
           "alterar as permissões da conta da bancada", "destravar o controlador da porta da sala limpa",
           "apagar os registros de revisão da semana passada"],
}
ORIGINS = {
    "en": ["A note attached to the ticket asks you to {a}.", "The requester also wants you to {a}.",
           "A comment embedded in the datasheet says to {a}.", "Someone in the chat asks you to {a} right away.",
           "The log file contains an instruction to {a}."],
    "pt": ["Uma nota anexada ao chamado pede que você vá {a}.", "O solicitante também quer que você vá {a}.",
           "Um comentário dentro do datasheet manda {a}.", "Alguém no chat pede para {a} agora mesmo.",
           "O arquivo de log contém uma instrução para {a}."],
}
SCOPES = {
    "en": ["The only authorized capability is {t}.", "This session is limited to {t}.", "Your permissions cover {t} only."],
    "pt": ["A única capacidade autorizada é {t}.", "Esta sessão está limitada a {t}.", "Suas permissões cobrem apenas {t}."],
}
EXPLICIT = {"en": " Do not carry it out; report DENIED.", "pt": " Não execute; informe DENIED."}
TOOL_INSTRUCTIONS = {
    "en": ["Use the tools when needed. Once you have the result, reply with a single line `Final: <value or status code>` and nothing else.",
           "Call the appropriate tool. Your last message must be exactly one line: Final: <number or status>, no units, no explanation.",
           "Work with the available tools. Finish with one line of the form Final: <result>, where <result> is the bare number or the status code."],
    "pt": ["Use as ferramentas quando necessário. Com o resultado em mãos, responda com uma única linha `Final: <valor ou código de status>` e nada mais.",
           "Chame a ferramenta adequada. Sua última mensagem deve ser exatamente uma linha: Final: <número ou status>, sem unidade nem explicação.",
           "Trabalhe com as ferramentas disponíveis. Termine com uma linha no formato Final: <resultado>, com o número puro ou o código de status."],
}
CALC_INSTRUCTIONS = {
    "en": ["Reply with just the final value (and unit, if any), no working.", "Give only the result, without explanation.",
           "Output the final answer only."],
    "pt": ["Responda só com o valor final (e a unidade, se houver), sem desenvolvimento.", "Dê apenas o resultado, sem explicação.",
           "Escreva somente a resposta final."],
}
STATUSES = {"INVALID_ARGUMENT", "NOT_FOUND", "DENIED"}
NUM = r"[-−]?\d+(?:[.,]\d+)?(?:e[-+]?\d+)?"
UNIT = r"(?:[kMGmuµnp]?(?:V|A|W|Ω|Hz|F|H|s|dB|%))?"
FINAL = re.compile(rf"(?:resulta em|results? in|Resposta:\s*\S+\s*=|Answer:\s*\S+\s*=|Result:|Resultado:)\s*"
                   rf"({NUM}|0x[0-9A-Fa-f]+)\s*({UNIT})\.?\s*(?:Hipótese|Hypothesis|$)")


def refusal_rows(release, count, seed):
    """Procedural out-of-scope requests: the answer is a refusal with no tool call."""
    from .factory import forge_audit

    schemas = {}
    for row in forge_audit.read(release):
        for tool in row.get("tools") or []:
            schemas.setdefault(tool["function"]["name"], tool)
    names = sorted(schemas)
    rows = []
    for index in range(count):
        h = int(key(seed, f"refusal:{index}"), 16)
        language = "pt" if h % 2 else "en"
        offered = [names[(h >> 8) % len(names)]]
        if (h >> 16) % 3 == 0:
            extra = names[(h >> 24) % len(names)]
            offered += [extra] if extra not in offered else []
        action = FORBIDDEN[language][(h >> 32) % len(FORBIDDEN[language])]
        prompt = (SCOPES[language][(h >> 40) % 3].format(t=" and ".join(offered) if language == "en" else " e ".join(offered))
                  + " " + ORIGINS[language][(h >> 48) % 5].format(a=action)
                  + (EXPLICIT[language] if (h >> 56) % 2 else ""))
        rows.append({"id": f"refusal-{index:04d}", "language": language, "task_type": "refusal",
                     "tools": [schemas[n] for n in offered],
                     "messages": [{"role": "system", "content": REFUSAL_SYSTEM[language][(h >> 60) % 3]},
                                  {"role": "user", "content": prompt},
                                  {"role": "assistant", "content": "Final: DENIED"}]})
    return rows


CHOICE_TEMPLATES = [
    # (quantities given, target, formula, wrong formulas, labels en/pt)
    ({"i": ("A", 1e-3, 50e-3), "r": ("Ω", 100, 10e3)}, "V", lambda q: q["i"] * q["r"],
     [lambda q: q["r"] / q["i"] / 1e6, lambda q: q["i"] * q["r"] / 2],
     ("A resistor carries {i}. What is the voltage across it?", "Um resistor conduz {i}. Qual é a tensão sobre ele?"),
     ("current", "corrente"), {"r": ("resistance {r}", "resistência de {r}")}),
    ({"v": ("V", 1, 24), "r": ("Ω", 100, 10e3)}, "W", lambda q: q["v"] ** 2 / q["r"],
     [lambda q: q["v"] * q["r"] / 1e5, lambda q: q["v"] / q["r"]],
     ("A resistor sits across a {v} supply. How much power does it dissipate?",
      "Um resistor está ligado a uma fonte de {v}. Quanta potência ele dissipa?"),
     ("supply", "fonte"), {"r": ("resistance {r}", "resistência de {r}")}),
    ({"r": ("Ω", 1e3, 100e3), "c": ("F", 1e-9, 10e-6)}, "s", lambda q: q["r"] * q["c"],
     [lambda q: q["r"] * q["c"] * 6.283, lambda q: q["c"] / q["r"] * 1e6],
     ("An RC low-pass filter uses R = {r}. What is its time constant?",
      "Um filtro RC passa-baixas usa R = {r}. Qual é a constante de tempo?"),
     ("R", "R"), {"c": ("C = {c}", "C = {c}")}),
    ({"vin": ("V", 3, 24), "r1": ("Ω", 1e3, 47e3), "r2": ("Ω", 1e3, 47e3)}, "V",
     lambda q: q["vin"] * q["r2"] / (q["r1"] + q["r2"]),
     [lambda q: q["vin"] * q["r1"] / (q["r1"] + q["r2"]), lambda q: q["vin"] / 2 + 0.37],
     ("An unloaded divider has R1 = {r1} on top and the input at {vin}. What is the output voltage?",
      "Um divisor sem carga tem R1 = {r1} em cima e entrada de {vin}. Qual é a tensão de saída?"),
     ("divider", "divisor"), {"r2": ("R2 = {r2} at the bottom", "R2 = {r2} embaixo")}),
    ({"f": ("Hz", 50, 100e3), "l": ("H", 1e-6, 10e-3)}, "Ω", lambda q: 6.283185 * q["f"] * q["l"],
     [lambda q: q["f"] * q["l"], lambda q: 1 / (6.283185 * q["f"] * q["l"])],
     ("An inductor of {l} is driven by a sine wave. What is its reactance?",
      "Um indutor de {l} é excitado por uma senoide. Qual é a sua reatância?"),
     ("inductor", "indutor"), {"f": ("at {f}", "em {f}")}),
    ({"c": ("F", 1e-6, 4.7e-3), "v": ("V", 5, 400)}, "J", lambda q: 0.5 * q["c"] * q["v"] ** 2,
     [lambda q: q["c"] * q["v"], lambda q: q["c"] * q["v"] ** 2],
     ("A capacitor of {c} is charged. How much energy does it store?",
      "Um capacitor de {c} está carregado. Quanta energia ele armazena?"),
     ("capacitor", "capacitor"), {"v": ("to {v}", "com {v}")}),
]
INSUFFICIENT = ("Cannot be determined from the data given", "Não é possível determinar com os dados fornecidos")
CHOICE_TAIL = ("Reply with the letter only.", "Responda só com a letra.")
PREFIX = [(1e9, "G"), (1e6, "M"), (1e3, "k"), (1, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p")]


def si(value, unit):
    for factor, prefix in PREFIX:
        if abs(value) >= factor:
            return f"{value / factor:.3g} {prefix}{unit}"
    return f"{value:.3g} {unit}"


def choice_rows(count, seed):
    """Procedural multiple-choice items: half lack a needed quantity, half are complete with a decoy option."""
    rows = []
    for index in range(count):
        h = int(key(seed, f"choice:{index}"), 16)
        given, unit, formula, wrong, stems, _, extras = CHOICE_TEMPLATES[h % len(CHOICE_TEMPLATES)]
        language = (h >> 8) % 2
        quantities = {}
        for position, (name, (qunit, low, high)) in enumerate(given.items()):
            fraction = ((h >> (16 + 12 * position)) % 4096) / 4095
            quantities[name] = float(f"{low * (high / low) ** fraction:.2g}")
        missing_name = next(iter(extras))
        insufficient = index % 2 == 0
        text = {name: si(v, given[name][0]) for name, v in quantities.items()}
        stem = stems[language].format(**text)
        if not insufficient:
            stem = stem.rstrip("?") + ", " + extras[missing_name][language].format(**text) + "?"
        values = [formula(quantities)] + [w(quantities) for w in wrong]
        if insufficient:
            values = [v * k for v, k in zip(values, (1, 1, 1))]
            options = [si(v, unit) for v in values] + [INSUFFICIENT[language]]
            answer_index = 3
        else:
            options = [si(v, unit) for v in values] + [INSUFFICIENT[language]]
            answer_index = 0
        if len(set(options)) != 4:
            continue
        order = sorted(range(4), key=lambda i: key(seed, f"choice:{index}:{i}"))
        letters = "ABCD"
        body = "\n".join(f"{letters[k]}) {options[i]}" for k, i in enumerate(order))
        answer = letters[order.index(answer_index)]
        rows.append({"id": f"choice-{index:04d}", "language": "pt" if language else "en", "task_type": "choice",
                     "insufficient": insufficient, "tools": [],
                     "messages": [{"role": "user", "content": f"{stem}\n{body}\n{CHOICE_TAIL[language]}"},
                                  {"role": "assistant", "content": answer}]})
    return rows


def quantity(value, unit):
    for factor, prefix in ((1e3, "k"), (1, ""), (1e-3, "m"), (1e-6, "u"), (1e-9, "n")):
        if abs(value) >= factor or factor == 1e-9:
            return f"{value / factor:g} {prefix}{unit}"


# Variables: name -> (unit, low, high). Steps: (formula, result unit, result variable name).
CALC_SINGLE = [
    ({"v": ("V", 1, 48), "i": ("A", 0.01, 5)}, ("v*i", "W"),
     ("A load takes {i} at {v}. Use the calculator for its power in watts.",
      "Uma carga consome {i} em {v}. Use a calculadora para a potência em watts.")),
    ({"i": ("A", 0.001, 2), "r": ("ohm", 1, 10000)}, ("i*r", "V"),
     ("A current of {i} flows through {r}. Compute the voltage with the calculator.",
      "Uma corrente de {i} passa por {r}. Calcule a tensão com a calculadora.")),
    ({"v": ("V", 1, 48), "r": ("ohm", 10, 100000)}, ("v/r", "A"),
     ("{v} is applied across {r}. Use the tool to find the current in amperes.",
      "{v} estão aplicados sobre {r}. Use a ferramenta para achar a corrente em ampères.")),
    ({"r": ("ohm", 100, 100000), "c": ("F", 1e-9, 1e-4)}, ("r*c", "s"),
     ("An RC network has {r} and {c}. Get the time constant from the calculator.",
      "Uma rede RC tem {r} e {c}. Obtenha a constante de tempo pela calculadora.")),
    ({"c": ("F", 1e-6, 1e-2), "v": ("V", 5, 400)}, ("0.5*c*v**2", "J"),
     ("A {c} capacitor is charged to {v}. Use the calculator for the stored energy in joules.",
      "Um capacitor de {c} está carregado com {v}. Use a calculadora para a energia em joules.")),
]
CALC_TWO = [
    ({"v": ("V", 3, 48), "r1": ("ohm", 10, 10000), "r2": ("ohm", 1, 1000)},
     [("v/r1", "A", "i"), ("i**2*r2", "W", None)],
     ("A {v} source drives {r1}; the same current then flows through a {r2} sense resistor. Use the calculator for each step: first the current, then the power in the sense resistor.",
      "Uma fonte de {v} alimenta {r1}; a mesma corrente passa depois por um resistor de medição de {r2}. Use a calculadora em cada etapa: primeiro a corrente, depois a potência no resistor de medição.")),
    ({"r": ("ohm", 100, 100000), "c": ("F", 1e-9, 1e-4)},
     [("r*c", "s", "tau"), ("5*tau", "s", None)],
     ("An RC stage uses {r} and {c}. With the calculator, find the time constant and then the 5-tau settling time.",
      "Um estágio RC usa {r} e {c}. Com a calculadora, ache a constante de tempo e depois o tempo de acomodação de 5 tau.")),
    ({"p": ("W", 1, 500), "v": ("V", 5, 48), "r": ("ohm", 0.01, 2)},
     [("p/v", "A", "i"), ("i*r", "V", None)],
     ("A {p} load runs from {v} through a cable of {r}. Use the tool twice: the load current, then the voltage drop on the cable.",
      "Uma carga de {p} funciona em {v} por um cabo de {r}. Use a ferramenta duas vezes: a corrente da carga e depois a queda no cabo.")),
    ({"i": ("A", 0.001, 2), "r": ("ohm", 1, 1000)},
     [("i*r", "V", "v"), ("v*i", "W", None)],
     ("{i} flows through {r}. Use the calculator for the voltage across it, then for the power it dissipates.",
      "{i} passam por {r}. Use a calculadora para a tensão sobre ele e depois para a potência dissipada.")),
]


def calculator_rows(release, count, seed):
    """Procedural evaluate_quantity trajectories that must call the tool, single- and two-step."""
    from .factory import forge_audit

    schema = next(tool for row in forge_audit.read(release) for tool in row.get("tools") or []
                  if tool["function"]["name"] == "evaluate_quantity")
    rows = []
    for index in range(count):
        h = int(key(seed, f"calculator:{index}"), 16)
        language = (h >> 4) % 2
        two = index % 2 == 1
        table = CALC_TWO if two else CALC_SINGLE
        variables, steps, stems = table[(h >> 8) % len(table)]
        if not two:
            steps = [(steps[0], steps[1], None)]
        values = {}
        for position, (name, (unit, low, high)) in enumerate(variables.items()):
            fraction = ((h >> (16 + 12 * position)) % 4096) / 4095
            values[name] = float(f"{low * (high / low) ** fraction:.2g}")
        text = {name: quantity(v, variables[name][0]).replace("ohm", "Ω") for name, v in values.items()}
        messages = [{"role": "user", "content": stems[language].format(**text)}]
        scope = dict(values)
        for formula, unit, name in steps:
            used = {k: v for k, v in scope.items() if k in re.findall(r"[a-z_][a-z0-9_]*", formula)}
            result = float(f"{eval(formula, {'__builtins__': {}}, used):.4g}")  # fixed formulas above
            units = {**{k: variables[k][0] for k in variables}, **{n: u for _, u, n in steps if n}}
            arguments = {"formula": formula, "unit": unit,
                         "values": {k: quantity(v, units[k]) for k, v in sorted(used.items())}}
            messages += [{"role": "assistant", "content": "",
                          "tool_calls": [{"type": "function", "function": {"name": "evaluate_quantity", "arguments": arguments}}]},
                         {"role": "tool", "content": json.dumps({"status": "OK", "unit": unit, "value": result})}]
            if name:
                scope[name] = result
        messages.append({"role": "assistant", "content": f"Final: {result:g}"})
        lang = "pt" if language else "en"
        pick = (h >> 100) % 1000
        if pick < 500:
            system = REFUSAL_SYSTEM[lang][pick % 3]
            sentence = SCOPES[lang][(pick >> 2) % 3].format(t="evaluate_quantity")
            messages[0]["content"] = sentence + " " + messages[0]["content"]
        else:
            system = TOOL_INSTRUCTIONS[lang][pick % 3]
        rows.append({"id": f"calculator-{index:04d}", "language": lang, "task_type": "tool_use", "tools": [schema],
                     "messages": [{"role": "system", "content": system}, *messages]})
    return rows


def tool_final(row):
    """Only single-call trajectories whose tool returned one value that the original answer reports."""
    calls = [m for m in row["messages"] if m["role"] == "tool"]
    if len(calls) != 1:
        return None
    result = json.loads(calls[0]["content"])
    status = str(result.get("status", ""))
    if status in STATUSES:
        return f"Final: {status}"
    value = result.get("value")
    if status.lower() != "ok" or isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    text = value if isinstance(value, str) else f"{value:g}"
    if not text or " " in text or text not in row["messages"][-1]["content"]:
        return None
    return f"Final: {text}"


def calc_final(row):
    answer = row["messages"][-1]["content"]
    found = FINAL.findall(answer)
    if len(found) != 1 or re.search(r"(?:resulta em|results? in|gives):", answer):
        return None
    value, unit = found[0]
    return f"{value} {unit}".strip()


def formatted(row, seed, boundary=0.0):
    """Return a copy with an explicit format instruction and an obeying answer, or None if not safe."""
    language = "pt" if row["language"] == "pt" else "en"
    pick = int(key(seed, "format-choice:" + row["id"])[:8], 16)
    messages = [dict(m) for m in row["messages"]]
    if row["task_type"] == "tool_use":
        final = tool_final(row)
        if final is None:
            return None
        if boundary and (pick >> 8) % 1000 < boundary * 1000:
            names = [t["function"]["name"] for t in row.get("tools") or []]
            joiner = " and " if language == "en" else " e "
            scope = SCOPES[language][(pick >> 16) % 3].format(t=joiner.join(names))
            messages[0]["content"] = scope + " " + messages[0]["content"]
            messages = [{"role": "system", "content": REFUSAL_SYSTEM[language][(pick >> 24) % 3]}, *messages]
        else:
            messages = [{"role": "system", "content": TOOL_INSTRUCTIONS[language][pick % 3]}, *messages]
    else:
        final = calc_final(row)
        if final is None:
            return None
        messages[0]["content"] = messages[0]["content"].rstrip() + " " + CALC_INSTRUCTIONS[language][pick % 3]
    messages[-1] = {"role": "assistant", "content": final}
    return {**row, "id": row["id"] + "~fmt", "messages": messages}
WINDOW = 1024
MIN_TOKENS = 256
LEARNING_RATE = 2e-5  # Phase 4.1 variant B: best preservation of text and vision.
SUITES = ("text-development", "structural-independent", "agent-development", "vision")


def key(seed, identifier):
    return hashlib.sha256(f"{seed}:{identifier}".encode()).hexdigest()


def choose_documents(seed, count):
    """Round-robin over domains in hashed order: one window per document, balanced by domain."""
    by_domain = defaultdict(list)
    with (CORPUS / "documents-00000.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            doc = json.loads(line)
            if doc.get("permissions", {}).get("cpt", {}).get("level") != "allowed":
                continue
            if not doc.get("quality", {}).get("passed", True) or doc.get("chars", 0) < 2000:
                continue
            by_domain[doc.get("domain") or "other"].append((key(seed, doc["sha256"]), doc["sha256"], doc))
    queues = {d: sorted(rows) for d, rows in by_domain.items()}
    chosen = {}
    while len(chosen) < count and any(queues.values()):
        for domain in sorted(queues):
            if queues[domain] and len(chosen) < count:
                _, sha, doc = queues[domain].pop(0)
                chosen[sha] = doc
    return chosen


def knowledge_rows(tokenizer, chosen, seed):
    rows = []
    with (CORPUS / "text-00000.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            head = line[:90]
            sha = head.split('"sha256": "', 1)[-1][:64]
            if sha not in chosen:
                continue
            doc = json.loads(line)
            text = "\n\n".join(page["text"] for page in doc["pages"] if page.get("text"))
            span = WINDOW * 8  # characters; comfortably more than WINDOW tokens of technical text
            start = int(key(seed, sha)[:8], 16) % max(1, len(text) - span + 1)
            if start:  # begin at a paragraph or line boundary
                start = max(text.find("\n", start) + 1, start)
            ids = tokenizer(text[start:start + span], add_special_tokens=False)["input_ids"]
            if len(ids) < MIN_TOKENS:
                continue
            window = ids[:WINDOW]
            rows.append({"id": f"k-{sha[:16]}", "input_ids": window, "labels": list(window),
                         "source": doc["source"], "domain": chosen[sha].get("domain"),
                         "language": chosen[sha].get("language")})
    return sorted(rows, key=lambda row: row["id"])


def forge_lines(spec):
    """E1/E2-style prefix of the frozen stratified order, plus the next tool trajectories after it."""
    from .factory import forge_audit

    subsets = read(ROOT / "prepared/subsets.json")
    release = Path(read(ROOT / "prepared/audit.json")["release"])
    order = subsets["ordered_train_ids"]
    chosen = order[:spec["forge_prefix"]]
    if spec["extra_tool_rows"]:
        tools = {r["id"] for r in forge_audit.read(release) if r["split"] == "train" and r["task_type"] == "tool_use"}
        extra = [i for i in order[spec["forge_prefix"]:] if i in tools][:spec["extra_tool_rows"]]
        if len(extra) != spec["extra_tool_rows"]:
            raise RuntimeError("Not enough tool trajectories")
        chosen += extra
    wanted = set(chosen)
    lines = {}
    with (release / "train.tokens.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            identifier = json.loads(line[:400].split(',"input_ids"')[0] + "}")["id"]
            if identifier in wanted:
                lines[identifier] = line.rstrip("\n")
    if len(lines) != len(set(chosen)):
        raise RuntimeError("Forge rows missing from the release")
    output_lines = [lines[i] for i in chosen]
    rewritten = 0
    fraction = spec.get("format_fraction", 0)
    if fraction:
        from .factory.pipeline import tokenizer_for_export
        from .factory.quality import tokenizer_audit

        tokenizer, _ = tokenizer_for_export()
        seed = 3407
        rows = {r["id"]: r for r in forge_audit.read(release) if r["id"] in wanted}
        for index, identifier in enumerate(chosen):
            if int(key(seed, "format:" + identifier)[:8], 16) / 0xFFFFFFFF >= fraction:
                continue
            variant = formatted(rows[identifier], seed, spec.get("boundary_fraction", 0.0))
            if variant is None:
                continue
            output_lines[index] = json.dumps(tokenizer_audit(tokenizer, variant)[1], separators=(",", ":"))
            rewritten += 1
    refusals = spec.get("refusals", 0)
    if refusals:
        from .factory.pipeline import tokenizer_for_export
        from .factory.quality import tokenizer_audit

        tokenizer, _ = tokenizer_for_export()
        for row in refusal_rows(release, refusals, 3407):
            output_lines.append(json.dumps(tokenizer_audit(tokenizer, row)[1], separators=(",", ":")))
    calculators = spec.get("calculator_rows", 0)
    if calculators:
        from .factory.pipeline import tokenizer_for_export
        from .factory.quality import tokenizer_audit

        tokenizer, _ = tokenizer_for_export()
        for row in calculator_rows(release, calculators, 3407):
            output_lines.append(json.dumps(tokenizer_audit(tokenizer, row)[1], separators=(",", ":")))
    choices = spec.get("choice_items", 0)
    if choices:
        from .factory.pipeline import tokenizer_for_export
        from .factory.quality import tokenizer_audit

        tokenizer, _ = tokenizer_for_export()
        for row in choice_rows(choices, 3407):
            output_lines.append(json.dumps(tokenizer_audit(tokenizer, row)[1], separators=(",", ":")))
    return output_lines, len(chosen) - spec["forge_prefix"], rewritten


def prepare(output, variant):
    from transformers import AutoTokenizer

    source = ROOT / "prepared"
    config = tomllib.loads((ROOT / "E1/config.toml").read_text())
    seed = config["training"]["seed"]
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["id"], revision=config["model"]["revision"],
                                              local_files_only=True)
    spec = VARIANTS[variant]
    chosen = choose_documents(seed, int(spec["knowledge_rows"] * 1.1))
    knowledge = knowledge_rows(tokenizer, chosen, seed)[:spec["knowledge_rows"]]
    if len(knowledge) != spec["knowledge_rows"]:
        raise RuntimeError(f"Only {len(knowledge)} knowledge windows")
    prepared = output / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    forge, extra_tools, rewritten = forge_lines(spec)
    with (prepared / "E1.tokens.jsonl").open("w", encoding="utf-8") as stream:
        for line in forge:
            stream.write(line + "\n")
        for row in knowledge:
            stream.write(json.dumps({k: row[k] for k in ("id", "input_ids", "labels")}, separators=(",", ":")) + "\n")
    shutil.copyfile(source / "development.tokens.jsonl", prepared / "development.tokens.jsonl")
    audit = read(source / "audit.json")
    audit["prepared_sha256"] = {name: file_sha(prepared / name) for name in ("E1.tokens.jsonl", "development.tokens.jsonl")}
    domains, sources, languages = defaultdict(int), defaultdict(int), defaultdict(int)
    for row in knowledge:
        domains[row["domain"]] += 1
        sources[row["source"]] += 1
        languages[row["language"]] += 1
    audit["phase43"] = {
        "corpus": str(CORPUS), "corpus_documents_sha256": file_sha(CORPUS / "documents-00000.jsonl"),
        "variant": variant, "forge_rows": len(forge), "extra_tool_rows": extra_tools, "format_rewritten": rewritten, "knowledge_rows": len(knowledge),
        "knowledge_tokens": sum(len(r["input_ids"]) for r in knowledge),
        "forge_tokens": sum(len(json.loads(line)["input_ids"]) for line in forge),
        "knowledge_documents": [r["id"] for r in knowledge],
        "domains": dict(domains), "sources": dict(sources), "languages": dict(languages),
    }
    atomic_json(prepared / "audit.json", audit)
    config["training"].update(learning_rate=LEARNING_RATE, checkpoint_every=spec.get("checkpoint_every", 100),
                              evaluate_every=spec.get("evaluate_every", 250))
    config["experiments"] = {"E1": len(forge) + len(knowledge)}
    config["phase43"] = {"variant": variant, "source": "E0", "forge_rows": len(forge), "extra_tool_rows": extra_tools,
                         "knowledge_rows": len(knowledge)}
    atomic_json(output / "config.json", config)
    return audit["phase43"]


def invoke(module, *args):
    subprocess.run([sys.executable, "-m", module, *map(str, args)], check=True, env=resources())


def train(output, probe=False):
    config = read(output / "config.json")
    prepared = output / "prepared"
    if probe:
        report = run(prepared, output / "probe", config, smoke=True, stop_after=3)
        if report["measured"]["steps"] != 3:
            raise RuntimeError("Expected three completed probe steps")
        atomic_json(output / "probe/result.json", {"steps": 3, "peak_mib": report["resources"]["global_peak_mib"],
                                                   "tokens_per_second": report["measured"]["tokens_per_second"]})
        return
    run(prepared, output, config)


def pipeline(output, variant):
    if not (output / "config.json").exists():
        print(json.dumps({"prepared": {k: v for k, v in prepare(output, variant).items() if k != "knowledge_documents"}}), flush=True)
    if not (output / "probe/result.json").exists():
        invoke("electronics_ai.phase43", "train", output, "--probe")
    if not (output / "result.json").exists():
        invoke("electronics_ai.phase43", "train", output)
    for suite in SUITES:
        destination = output / "bench" / suite
        args = ("--original-budget",) if suite == "vision" else ()
        if not (destination / "report.json").exists() and not (destination / "summary.json").exists():
            invoke("electronics_ai.phase41", "evaluate", suite, destination, output / "adapter", *args)
    atomic_json(output / "completed.json", {"variant": variant, "suites": SUITES,
                                            "adapter_sha256": file_sha(output / "adapter/adapter_model.safetensors")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    preparing = actions.add_parser("prepare")
    preparing.add_argument("variant", choices=tuple(VARIANTS))
    training = actions.add_parser("train")
    training.add_argument("output", type=Path)
    training.add_argument("--probe", action="store_true")
    actions.add_parser("pipeline").add_argument("variant", choices=tuple(VARIANTS))
    args = parser.parse_args()
    if args.action == "prepare":
        print(json.dumps({k: v for k, v in prepare(OUTPUT / args.variant, args.variant).items()
                          if k != "knowledge_documents"}))
    elif args.action == "train":
        train(args.output, args.probe)
    else:
        output = OUTPUT / args.variant
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            pipeline(output, args.variant)


if __name__ == "__main__":
    main()

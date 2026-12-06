"""Truth tables, digital diagnostics and independent timing checks."""

from itertools import product

from .examples import ORIGINAL, kickoff

# Input order a,b,c,d. Each topology includes an observable internal stage.
GRAPHS = {
    "redundant-interlock": ("and:a:b", "and:c:d", "or:0:1"),
    "parity-protected-enable": ("xor:a:b", "xor:0:c", "and:1:d"),
    "address-mask-exception": ("and:a:b", "or:c:d", "xor:0:1"),
    "safety-vote-abc": ("and:a:b", "and:b:c", "and:a:c", "or:0:1", "or:2:3", "and:4:d"),
    "odd-or-tie-detect": ("xor:a:b", "xor:c:d", "nor:0:1"),
    "dual-bank-active-low": ("nand:a:b", "nor:c:d", "xor:0:1"),
    "cascaded-pulse-gating": ("and:a:b", "xor:0:c", "or:1:d"),
    "priority-update-inhibit": ("or:a:b", "nand:0:c", "and:1:d"),
    "conditional-pulse-merge": ("nor:a:b", "and:0:c", "xor:1:d"),
    "asymmetric-pair-fault": ("xor:a:b", "or:c:d", "nand:0:1"),
    "mux-like-qualified-path": ("and:a:b", "nand:a:c", "and:1:d", "or:0:2"),
    "clock-select-correction": ("or:a:b", "xor:0:c", "xor:1:d"),
    "three-level-compare": ("xor:a:b", "xnor:c:d", "or:0:1", "nand:2:a"),
    "two-branch-inhibited-code": ("nor:a:c", "or:b:d", "and:0:1"),
    "crossover-line-diagnostic": ("xor:a:c", "xor:b:d", "and:0:1"),
    "active-low-data-protection": ("nand:a:b", "and:c:d", "nor:0:1"),
    "exclusive-thermal-request": ("and:a:c", "and:b:d", "xnor:0:1"),
    "interrupt-source-vote": ("or:a:b", "or:b:c", "xor:0:1", "and:2:d"),
    "masked-timeout-compare": ("xnor:a:b", "and:0:c", "nor:1:d"),
    "gate-chain-recovery": ("or:a:c", "nand:0:b", "xor:1:d"),
    "alternating-branch-qualifier": ("xor:a:d", "nand:b:c", "nor:0:1"),
    "dual-channel-acknowledge": ("and:a:b", "or:c:d", "nor:0:1"),
    "paired-alert-trigger": ("nor:a:b", "xor:c:d", "or:0:1"),
    "redundant-permit-mask": ("or:a:d", "nand:b:c", "and:0:1"),
    "cross-coupled-checksum": ("xor:a:b", "and:b:c", "xnor:0:1", "and:2:d"),
    "cascaded-watchdog-qualifier": ("nor:a:c", "nor:b:d", "xor:0:1"),
    "independent-window-combine": ("or:a:c", "and:b:d", "xnor:0:1"),
    "state-parity-override": ("xnor:a:d", "xor:b:c", "or:0:1"),
}
OPERATIONS = {
    "and": (lambda a,b: a & b, (0,0,0,1)),
    "or": (lambda a,b: a | b, (0,1,1,1)),
    "xor": (lambda a,b: a ^ b, (0,1,1,0)),
    "nand": (lambda a,b: 1 - (a & b), (1,1,1,0)),
    "nor": (lambda a,b: 1 - (a | b), (1,0,0,0)),
    "xnor": (lambda a,b: 1 - (a ^ b), (1,0,0,1)),
}
VECTORS = tuple(product((0, 1), repeat=4))


def evaluate(gates, inputs, stuck=None, *, lookup=False, stages=False):
    signals = dict(zip("abcd", inputs, strict=True))
    for i, gate in enumerate(gates):
        kind, left, right = gate.split(":")
        a, b = signals[left], signals[right]
        operation, truth_table = OPERATIONS[kind]
        value = truth_table[2*a + b] if lookup else operation(a, b)
        signals[str(i)] = stuck[1] if stuck and stuck[0] == i else value
    return tuple(signals[str(i)] for i in range(len(gates))) if stages else value


def metrics(gates, lookup=False):
    table = {x: evaluate(gates, x, lookup=lookup) for x in VECTORS}
    choose = lambda key: [x for x in VECTORS if key(x)]
    return {
        "ones": sum(table.values()),
        "inhibited": sum(table[x] for x in choose(lambda x: x[3] == 0)),
        "stuck-zero": sum(table[x] != evaluate(gates, x, (0, 0), lookup=lookup) for x in VECTORS),
        "stuck-one": sum(table[x] != evaluate(gates, x, (1, 1), lookup=lookup) for x in VECTORS),
        "sensitivity": sum(table[x] != table[(*x[:2], 1, x[3])] for x in choose(lambda x: x[2] == 0)),
        "critical-masked": sum(table[x] != table[(1, *x[1:])] for x in choose(lambda x: x[0] == 0 and x[3] == 1)),
        "internal-sampler": sum(
            evaluate(gates, x, lookup=lookup, stages=True)[0] != table[x] for x in choose(lambda x: x[1] == 1)
        ),
        "two-source-mask": sum(table[x] for x in VECTORS if x[0] ^ x[2]),
        "single-active": sum(table[x] for x in choose(lambda x: sum(x) == 1)),
        "first-detect": next((i for i, x in enumerate(VECTORS)
                              if table[x] != evaluate(gates, x, (0, 1), lookup=lookup)), -1),
    }


TASKS = {
    "ones": ("Enumerate the full valid input space and count how many vectors assert the output.",
             "Enumere todo o espaço de entradas e conte quantos vetores ativam a saída."),
    "inhibited": ("The fixture holds d at 0. Count how many settings of a, b, c still assert the output.",
                  "A bancada fixa d em 0. Conte quantas combinações de a, b e c ainda ativam a saída."),
    "stuck-zero": ("A probe shorts stage n0 to logic 0. In how many of the 16 input vectors does the output detect that defect?",
                   "Uma falha fixa o estágio n0 em 0. Em quantos dos 16 vetores a saída detecta a falha?"),
    "stuck-one": ("An assembly defect forces stage n1 to logic 1. Count output mismatches against the fault-free circuit.",
                  "Uma falha de montagem fixa n1 em 1. Conte as saídas diferentes do circuito sem falha."),
    "sensitivity": ("Starting with c=0, force it to 1. For how many assignments of the other inputs does the output change?",
                    "Troque c de 0 para 1. Em quantas atribuições das outras entradas a saída se altera?"),
    "critical-masked": ("d is latched high. For how many assignments of b,c is a functionally observable at the output?",
                        "Com d travado em nível alto, em quantas atribuições de b,c a entrada a altera a saída?"),
    "internal-sampler": ("When b=1, count how often a capture of n0 would disagree with the final output bit.",
                         "Com b=1, conte em quantos vetores a amostra do nó interno n0 difere da saída."),
    "two-source-mask": ("The upstream protocol permits only a and c unequal. Count output-high vectors among permitted inputs.",
                        "O protocolo anterior exige a e c diferentes. Conte os vetores permitidos com saída alta."),
    "single-active": ("Safety test permits only exactly one active input. Count assertions under that constraint.",
                      "O teste permite exatamente uma entrada ativa. Conte as ativações sob essa restrição."),
    "first-detect": ("Find the lowest decimal abcd input index that detects n0 stuck at one, or -1 when undetectable.",
                     "Encontre o menor índice decimal abcd que detecta n0 fixo em um, ou -1 se não detectável."),
}


def descriptions(gates):
    def node(value):
        return "n" + value if value.isdecimal() else value
    lines = []
    for i, gate in enumerate(gates):
        kind, left, right = gate.split(":")
        lines.append(f"n{i}={kind.upper()}({node(left)},{node(right)})")
    return "; ".join(lines)


def candidates(tier):
    for offset, (family, gates) in enumerate(GRAPHS.items()):
        reference = metrics(gates, lookup=True)
        if reference != metrics(gates):
            raise ValueError(f"Divergent truth-table verification: {family}")
        description = descriptions(gates)
        output = f"n{len(gates) - 1}"
        for index, (operation, prompts) in enumerate(TASKS.items()):
            language = (offset + index) % 2
            if language:
                prompt = f"Rede combinacional ideal com entradas a,b,c,d. {description}. Saída {output}. {prompts[1]}"
                answer = f"Enumerando os vetores aceitos e propagando as portas até {output}, o resultado é {reference[operation]}."
            else:
                prompt = f"An ideal combinational network has inputs a,b,c,d. {description}. Output {output}. {prompts[0]}"
                answer = f"Enumerating admissible inputs and propagating each gate to {output} gives {reference[operation]}."
            row = kickoff(f"logic-{family}-{operation}", "digital", "pt" if language else "en",
                          "advanced", "calculation", prompt, answer, [ORIGINAL], f"logic:{family}")
            yield dict(row, assumptions=["Binary combinational logic; no electrical timing inferred."],
                       license="Autoral; uso interno", validation_method="dual-implementation-truth-table",
                       evidence=[{"topology": list(gates), "operation": operation, "state_space": 16,
                                  "checked_result": reference[operation]}],
                       industrial_signature=["logic", list(gates), operation])

"""Bounded embedded event traces with cross-checked FIFO semantics."""

from collections import deque

from .examples import ORIGINAL, kickoff

# Patterns differ in ordering, state changes, and simultaneous observations.
SCENARIOS = (
    ("uart-burst", "RX RX RX READ RX READ READ RX", 2),
    ("spi-duplex", "RX READ RX FLUSH RX RX READ READ", 3),
    ("i2c-sensor", "READ RX READ RX RX RX HOLD RX READ RELEASE READ", 2),
    ("parallel-acquisition", "RX HOLD RX READ RX READ RELEASE RX READ", 2),
    ("timer-capture", "RX RX HOLD RX RX READ RELEASE READ FLUSH READ", 3),
    ("adc-threshold", "RX RX RX FLUSH READ RX HOLD RX RELEASE READ", 2),
    ("diagnostic-drain", "READ READ RX RX READ FLUSH RX HOLD RX READ RELEASE", 2),
    ("codec-frames", "RX HOLD RX RX RELEASE READ RX READ RX READ READ", 3),
    ("gpio-debounce", "HOLD RX READ RX RELEASE READ RX FLUSH RX READ", 1),
    ("encoder-counts", "RX READ HOLD RX RX READ RELEASE FLUSH READ RX", 2),
    ("dma-mailbox", "FLUSH RX RX HOLD RX RELEASE RX READ READ RX", 3),
    ("stream-backpressure", "RX RX READ HOLD RX RX READ RELEASE READ RX", 2),
    ("scanner-queue", "HOLD RX RX FLUSH RX RELEASE READ READ RX READ", 2),
    ("event-timestamp", "RX RX READ RX HOLD FLUSH RX RELEASE READ READ", 3),
    ("wake-replay", "READ HOLD RX RX READ FLUSH RX RELEASE RX READ", 2),
    ("sampling-gate", "RX READ RX HOLD RX RELEASE READ FLUSH READ RX", 1),
    ("halfduplex-receive", "RX HOLD READ RX RX RELEASE READ RX FLUSH READ", 3),
    ("periodic-status", "RX FLUSH RX READ READ HOLD RX RELEASE READ RX", 2),
    ("can-virtual-receive", "RX RX HOLD RX READ RELEASE RX READ READ FLUSH", 2),
    ("fault-event-handoff", "READ RX HOLD RX RELEASE RX FLUSH RX RX READ", 2),
)
TASKS = (
    ("delivered", "How many reads successfully remove a word?", "Quantas leituras retiram efetivamente uma palavra?"),
    ("overruns", "How many incoming words are rejected by capacity, including while held?",
     "Quantas palavras novas são rejeitadas por lotação, inclusive durante HOLD?"),
    ("maximum", "Give the maximum FIFO occupancy observed after any single event.",
     "Dê a ocupação máxima da FIFO observada após qualquer evento individual."),
    ("empty", "Count unsuccessful READ events while the consumer is enabled and the queue is empty.",
     "Conte os READ malsucedidos com consumidor habilitado e fila vazia."),
    ("blocked", "Count READ events skipped because the consumer was held.",
     "Conte os eventos READ ignorados porque o consumidor estava suspenso."),
    ("flushed", "How many buffered words are discarded by explicit FLUSH events?",
     "Quantas palavras enfileiradas foram descartadas por eventos FLUSH?"),
    ("final", "How many words remain after all events finish?", "Quantas palavras permanecem depois de todos os eventos?"),
    ("first-overrun", "Report the first event index, starting at one, that rejects an RX for capacity. Use 0 if none.",
     "Dê o índice do primeiro RX rejeitado por lotação, contando a partir de 1. Use 0 se não ocorreu."),
    ("full-boundaries", "Count the post-event observation points at which the FIFO is full, including consecutive observations.",
     "Conte os pontos após cada evento em que a FIFO está cheia, incluindo observações consecutivas."),
    ("retention", "Give the earliest one-based index at which a surviving final word arrived, or 0 when no word remains.",
     "Dê o menor índice de chegada entre as palavras ainda na fila, ou 0 se a fila terminou vazia."),
)


def simulate(events, capacity):
    history = deque()
    count = dict.fromkeys((task for task, _, _ in TASKS), 0)
    enabled = True
    for index, event in enumerate(events, 1):
        if event == "RX":
            if len(history) == capacity:
                count["overruns"] += 1
                count["first-overrun"] = count["first-overrun"] or index
            else:
                history.append(index)
        elif event == "READ":
            if not enabled:
                count["blocked"] += 1
            elif history:
                history.popleft()
                count["delivered"] += 1
            else:
                count["empty"] += 1
        elif event == "FLUSH":
            count["flushed"] += len(history)
            history.clear()
        else:
            enabled = event == "RELEASE"
        count["maximum"] = max(count["maximum"], len(history))
        count["full-boundaries"] += len(history) == capacity
    count["final"] = len(history)
    count["retention"] = history[0] if history else 0
    return count


def crosscheck(events, capacity, result):
    occupancy = 0
    frozen = False
    boundaries = []
    rejects, successful, empty, blocked = [], 0, 0, 0
    discarded = 0
    for offset, event in enumerate(events, 1):
        if event == "HOLD":
            frozen = True
        if event == "RELEASE":
            frozen = False
        if event == "FLUSH":
            discarded += occupancy
            occupancy = 0
        if event == "RX":
            if occupancy < capacity:
                occupancy += 1
            else:
                rejects.append(offset)
        if event == "READ":
            successful += int(not frozen and occupancy > 0)
            empty += int(not frozen and occupancy == 0)
            blocked += int(frozen)
            occupancy -= int(not frozen and occupancy > 0)
        boundaries.append(occupancy)
    expected = {"final": occupancy, "maximum": max(boundaries), "full-boundaries": boundaries.count(capacity),
                "overruns": len(rejects), "first-overrun": rejects[0] if rejects else 0,
                "delivered": successful, "empty": empty, "blocked": blocked, "flushed": discarded}
    if any(result[key] != value for key, value in expected.items()):
        raise ValueError("FIFO conservation disagrees with the independent occupancy recurrence")
    if result["final"] != events.count("RX") - len(rejects) - successful - discarded:
        raise ValueError("FIFO word-conservation check failed")
    if result["retention"] and (occupancy == 0 or events[result["retention"] - 1] != "RX"
                                or result["retention"] in rejects
                                or "FLUSH" in events[result["retention"]:]):
        raise ValueError("Retained word did not originate from surviving RX")


def candidates(tier):
    for family_index, (family, description, capacity) in enumerate(SCENARIOS):
        events = description.split()
        result = simulate(events, capacity)
        crosscheck(events, capacity, result)
        for i, (method, en, pt) in enumerate(TASKS):
            if (family_index+i) % 2:
                language = "pt"
                setup = (f"FIFO de firmware vazia de {capacity} palavras. RX insere uma palavra se houver espaço. "
                         "READ retira a mais antiga ou falha, HOLD suspende apenas leitura, RELEASE a reativa e FLUSH esvazia. "
                         f"Consumidor começa habilitado. Eventos em ordem: {description}. ")
                answer = f"Aplicando a sequência na ordem e verificando ocupação e estado do consumidor, o resultado é {result[method]}."
                task = pt
            else:
                language = "en"
                setup = (f"Firmware FIFO starts empty, with capacity {capacity} words. RX inserts if there is room. "
                         "READ removes the oldest word if enabled; HOLD suspends reads, RELEASE enables reads, and FLUSH clears the queue. "
                         f"Reads start enabled. Ordered events: {description}. ")
                answer = f"Processing the events in order while tracking occupancy and consumer state gives {result[method]}."
                task = en
            row = kickoff(f"fifo-{family}-{method}", "embarcados", language, "advanced", "calculation",
                          setup + task, answer, [ORIGINAL], f"fifo:{family}")
            yield dict(row, assumptions=["Ideal discrete event queue, fixed capacity and ordered events"],
                       license="Autoral; uso interno", validation_method="fifo-simulation-and-conservation",
                       evidence=[{"event_pattern": events, "capacity": capacity, "operation": method,
                                  "checked_result": result[method]}],
                       industrial_signature=["fifo", events, method])

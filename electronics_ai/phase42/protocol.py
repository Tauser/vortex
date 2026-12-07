"""Backend-neutral generation protocol: thinking budget, forced closing and sampling profiles."""

import hashlib
import time

# Qwen's documented budget-forcing sentence for hybrid thinking models. It closes an
# unfinished reasoning block so that the final answer is still produced and scored.
FORCED_CLOSE = ("\n\nConsidering the limited time by the user, I have to give the solution "
                "based on the thinking directly now.\n</think>\n\n")
NATURAL_CLOSE = "</think>\n\n"

GREEDY = {"temperature": 0.0}
# Documented sampling: Qwen3.5-4B model card ("thinking mode for general tasks") and
# Qwen4-35B-A3B model card ("thinking mode"). Non-thinking runs stay greedy to remain
# comparable with the frozen Phase 4/4.1 protocol.
SAMPLING = {
    "qwen3.5-think": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5},
    "qwen4-think": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0},
    "greedy": GREEDY,
}


def mode(name, family, thinking_budget=4096, answer_budget=256):
    """Return the frozen generation settings of one evaluation mode."""
    if name == "off":
        return {"name": "off", "thinking": False, "sampling": GREEDY, "thinking_budget": 0,
                "answer_budget": answer_budget}
    if name == "think":
        return {"name": "think", "thinking": True, "sampling": SAMPLING[f"{family}-think"],
                "thinking_budget": thinking_budget, "answer_budget": answer_budget}
    raise ValueError(f"Unknown mode {name}")


def case_seed(base, *parts):
    digest = hashlib.sha256(":".join(map(str, (base, *parts))).encode()).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def think_then_answer(backend, messages, tools, settings, seed):
    """Generate one assistant turn and return reasoning, final content and accounting.

    In thinking mode the reasoning phase stops at ``</think>`` or at the budget. A
    budget stop appends the documented forcing sentence; the answer is then generated
    with its own budget, so every case is scored on a final answer.
    """
    started = time.perf_counter()
    prompt = backend.render(messages, tools, settings["thinking"])
    if not settings["thinking"]:
        reply = backend.complete(prompt, settings["answer_budget"], settings["sampling"], seed, stop=None)
        return {"reasoning": "", "content": reply["text"], "thinking_tokens": 0, "answer_tokens": reply["tokens"],
                "forced_close": False, "thinking_finish": None, "answer_finish": reply["finish"],
                "prompt_tokens": reply["prompt_tokens"], "ttft_s": reply["ttft_s"],
                "decode_s": reply["decode_s"], "latency_s": time.perf_counter() - started}
    if not backend.opens_thinking(prompt):
        raise ValueError("The rendered thinking prompt does not open a reasoning block")
    thought = backend.complete(prompt, settings["thinking_budget"], settings["sampling"], seed, stop="</think>")
    closing = NATURAL_CLOSE if thought["finish"] == "stop" else FORCED_CLOSE
    reply = backend.complete(prompt + thought["text"] + closing, settings["answer_budget"], settings["sampling"],
                             seed + 1, stop=None)
    content = reply["text"].lstrip()
    if "</think>" in content:  # a second reasoning block is a format violation; keep only its tail
        content = content.rsplit("</think>", 1)[1].lstrip()
    return {"reasoning": thought["text"], "content": content, "thinking_tokens": thought["tokens"],
            "answer_tokens": reply["tokens"], "forced_close": thought["finish"] != "stop",
            "thinking_finish": thought["finish"], "answer_finish": reply["finish"],
            "prompt_tokens": thought["prompt_tokens"], "ttft_s": thought["ttft_s"],
            "decode_s": thought["decode_s"] + reply["decode_s"], "latency_s": time.perf_counter() - started}

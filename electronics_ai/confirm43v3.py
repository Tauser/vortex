"""ElectroBench confirm-v3: the large confirmation set (confirm-v2 plus about 400 new cases).

New numeric items are hand-written templates, each instantiated three times with different values and
alternating languages; their references are computed from the stated formula. Templates avoid every formula of
the Phase 4.3 training generators and of confirm-v1. Because variants of one template are correlated, analyses
report the number of templates next to the number of items.
"""

import math
import random

from .confirm43 import call

ALL = ["resistor_current", "parallel_pair", "rc_time", "divider_output", "bench_read"]
VARIANTS = 3


def par(a, b):
    return a * b / (a + b)


# (domain, pt, en, unit, ranges, function). Prompts use {name} placeholders; unit "" means a plain number.
T = [
    ("circuitos", "Divisor com R1 = {a} Ω em cima e R2 = {b} Ω embaixo, entrada de {v} V e carga de {l} Ω em paralelo com R2. Qual a saída em V?",
     "A divider has R1 = {a} Ω on top, R2 = {b} Ω below, {v} V in, and a {l} Ω load across R2. What is the output, in V?", "V",
     {"a": (1e3, 1e5), "b": (1e3, 1e5), "v": (3, 30), "l": (1e3, 1e5)}, lambda d: d["v"] * par(d["b"], d["l"]) / (d["a"] + par(d["b"], d["l"]))),
    ("circuitos", "Uma fonte de Thévenin de {v} V com {r} Ω de resistência interna. Qual a potência máxima entregue a uma carga casada, em W?",
     "A Thévenin source of {v} V has {r} Ω internal resistance. What is the maximum power into a matched load, in W?", "W",
     {"v": (1, 50), "r": (1, 1000)}, lambda d: d["v"] ** 2 / (4 * d["r"])),
    ("circuitos", "Uma corrente de {i} A se divide entre {a} Ω e {b} Ω em paralelo. Quanto passa por {b} Ω, em A?",
     "A current of {i} A splits between {a} Ω and {b} Ω in parallel. How much flows through {b} Ω, in A?", "A",
     {"i": (0.1, 10), "a": (10, 1e4), "b": (10, 1e4)}, lambda d: d["i"] * d["a"] / (d["a"] + d["b"])),
    ("circuitos", "Conversão triângulo-estrela: R12 = {a} Ω, R13 = {b} Ω e R23 = {c} Ω. Qual o resistor em estrela ligado ao nó 1, em Ω?",
     "Delta-to-wye: R12 = {a} Ω, R13 = {b} Ω and R23 = {c} Ω. What is the wye resistor at node 1, in Ω?", "Ω",
     {"a": (10, 1e4), "b": (10, 1e4), "c": (10, 1e4)}, lambda d: d["a"] * d["b"] / (d["a"] + d["b"] + d["c"])),
    ("circuitos", "Teorema de Millman: {v} V via {a} Ω e {w} V via {b} Ω alimentam um nó com {c} Ω para o terra. Qual a tensão do nó em V?",
     "Millman: {v} V through {a} Ω and {w} V through {b} Ω feed a node with {c} Ω to ground. What is the node voltage, in V?", "V",
     {"v": (1, 24), "w": (1, 24), "a": (100, 1e4), "b": (100, 1e4), "c": (100, 1e4)},
     lambda d: (d["v"] / d["a"] + d["w"] / d["b"]) / (1 / d["a"] + 1 / d["b"] + 1 / d["c"])),
    ("circuitos", "Um capacitor carregado com {v} V descarrega por {r} kΩ, com C = {c} µF. Qual a tensão após {t} ms, em V?",
     "A capacitor at {v} V discharges through {r} kΩ with C = {c} µF. What is its voltage after {t} ms, in V?", "V",
     {"v": (3, 50), "r": (1, 100), "c": (1, 100), "t": (1, 200)}, lambda d: d["v"] * math.exp(-d["t"] * 1e-3 / (d["r"] * 1e3 * d["c"] * 1e-6))),
    ("circuitos", "Quanto tempo um capacitor de {c} µF leva para descarregar de {v} V até {w} V por {r} kΩ, em ms?",
     "How long does a {c} µF capacitor take to discharge from {v} V to {w} V through {r} kΩ, in ms?", "ms",
     {"c": (1, 100), "v": (10, 50), "w": (1, 5), "r": (1, 100)}, lambda d: d["r"] * d["c"] * math.log(d["v"] / d["w"])),
    ("circuitos", "Circuito RL série com {v} V, R = {r} Ω e L = {l} mH, ligado em t = 0. Qual a corrente após {t} µs, em mA?",
     "A series RL with {v} V, R = {r} Ω and L = {l} mH is switched on at t = 0. What is the current after {t} µs, in mA?", "mA",
     {"v": (3, 30), "r": (10, 1000), "l": (1, 100), "t": (1, 500)},
     lambda d: d["v"] / d["r"] * (1 - math.exp(-d["t"] * 1e-6 * d["r"] / (d["l"] * 1e-3))) * 1e3),
    ("circuitos", "Qual a constante de tempo L/R de um indutor de {l} mH com {r} Ω, em µs?",
     "What is the L/R time constant of a {l} mH inductor with {r} Ω, in µs?", "µs", {"l": (0.1, 100), "r": (1, 1000)},
     lambda d: d["l"] * 1e-3 / d["r"] * 1e6),
    ("circuitos", "RC série com R = {r} Ω e C = {c} nF em {f} kHz. Qual o módulo da impedância, em Ω?",
     "Series RC with R = {r} Ω and C = {c} nF at {f} kHz. What is the impedance magnitude, in Ω?", "Ω",
     {"r": (10, 1e4), "c": (1, 1000), "f": (1, 100)}, lambda d: math.hypot(d["r"], 1 / (2 * math.pi * d["f"] * 1e3 * d["c"] * 1e-9))),
    ("circuitos", "Em AC, {v} V alimentam R = {r} Ω em série com C = {c} nF a {f} kHz. Qual o módulo da tensão no capacitor, em V?",
     "In AC, {v} V drives R = {r} Ω in series with C = {c} nF at {f} kHz. What is the capacitor voltage magnitude, in V?", "V",
     {"v": (1, 20), "r": (100, 1e4), "c": (1, 100), "f": (1, 50)},
     lambda d: d["v"] / math.hypot(d["r"], 1 / (2 * math.pi * d["f"] * 1e3 * d["c"] * 1e-9)) / (2 * math.pi * d["f"] * 1e3 * d["c"] * 1e-9)),
    ("circuitos", "Ponte equilibrada: R1 = {a} Ω, R2 = {b} Ω, R3 = {c} Ω, com Rx = R2·R3/R1. Quanto vale Rx em Ω?",
     "A balanced bridge has R1 = {a} Ω, R2 = {b} Ω, R3 = {c} Ω, with Rx = R2·R3/R1. What is Rx, in Ω?", "Ω",
     {"a": (100, 1e4), "b": (100, 1e4), "c": (100, 1e4)}, lambda d: d["b"] * d["c"] / d["a"]),
    ("circuitos", "Divisor de {v} V com resistores nominais de {a} Ω (cima) e {b} Ω (baixo), ambos com ±{p}%. Qual a maior saída possível, em V?",
     "A {v} V divider uses nominal {a} Ω (top) and {b} Ω (bottom) resistors, both ±{p}%. What is the highest possible output, in V?", "V",
     {"v": (3, 24), "a": (1e3, 1e5), "b": (1e3, 1e5), "p": (1, 10)},
     lambda d: d["v"] * d["b"] * (1 + d["p"] / 100) / (d["a"] * (1 - d["p"] / 100) + d["b"] * (1 + d["p"] / 100))),
    ("circuitos", "Uma onda quadrada de {v} V de pico (0 a {v} V) tem razão cíclica de {p}%. Qual o valor eficaz em V?",
     "A square wave from 0 to {v} V has a {p}% duty cycle. What is its RMS value, in V?", "V",
     {"v": (1, 50), "p": (5, 95)}, lambda d: d["v"] * math.sqrt(d["p"] / 100)),
    ("circuitos", "Qual o valor médio de uma senoide de {v} V de pico após retificação de meia onda ideal, em V?",
     "What is the average of a {v} V peak sine after ideal half-wave rectification, in V?", "V", {"v": (1, 400)},
     lambda d: d["v"] / math.pi),
    ("circuitos", "Um PWM de {v} V com razão cíclica de {p}% alimenta um filtro RC lento. Qual a tensão média na saída, em V?",
     "A {v} V PWM at {p}% duty feeds a slow RC filter. What is the average output, in V?", "V",
     {"v": (3, 24), "p": (5, 95)}, lambda d: d["v"] * d["p"] / 100),
    ("potencia", "Fator de potência de uma carga que absorve {p} W com {v} V e {i} A eficazes? Responda como número puro.",
     "What is the power factor of a load drawing {p} W at {v} V and {i} A RMS? Give a plain number.", "",
     {"v": (100, 240), "i": (1, 10), "p": (50, 2000)}, lambda d: d["p"] / (d["v"] * d["i"]) if d["p"] < d["v"] * d["i"] else math.nan),
    ("potencia", "Transformador ideal com {n}:1 espiras e carga de {r} Ω no secundário. Qual a impedância vista do primário, em Ω?",
     "An ideal {n}:1 transformer has a {r} Ω load on the secondary. What impedance does the primary see, in Ω?", "Ω",
     {"n": (2, 20), "r": (2, 100)}, lambda d: d["n"] ** 2 * d["r"]),
    ("potencia", "Transformador ideal com {a} espiras no primário e {b} no secundário; o primário conduz {i} A. Qual a corrente no secundário, em A?",
     "An ideal transformer has {a} primary and {b} secondary turns; the primary carries {i} A. What is the secondary current, in A?", "A",
     {"a": (100, 2000), "b": (10, 200), "i": (0.1, 5)}, lambda d: d["i"] * d["a"] / d["b"]),
    ("analogica", "Um op-amp com offset de entrada de {o} mV opera com ganho não inversor 1 + Rf/Rg, Rf = {f} kΩ e Rg = {g} kΩ. Qual o offset na saída, em mV?",
     "An op-amp with {o} mV input offset runs at a non-inverting gain of 1 + Rf/Rg, Rf = {f} kΩ, Rg = {g} kΩ. What is the output offset, in mV?", "mV",
     {"o": (0.1, 5), "f": (10, 1000), "g": (1, 10)}, lambda d: d["o"] * (1 + d["f"] / d["g"])),
    ("analogica", "Uma corrente de polarização de {i} nA atravessa um resistor de realimentação de {r} kΩ. Qual o erro na saída, em mV?",
     "A {i} nA bias current flows through a {r} kΩ feedback resistor. What output error results, in mV?", "mV",
     {"i": (1, 500), "r": (10, 1000)}, lambda d: d["i"] * 1e-9 * d["r"] * 1e3 * 1e3),
    ("analogica", "Amplificador diferencial com ganho {g} V/V e CMRR de {c} dB recebe {v} V de modo comum. Qual o erro na saída, em mV?",
     "A differential amplifier with gain {g} V/V and {c} dB CMRR sees {v} V common-mode. What output error results, in mV?", "mV",
     {"g": (1, 100), "c": (60, 120), "v": (0.5, 10)}, lambda d: d["v"] * d["g"] / 10 ** (d["c"] / 20) * 1e3),
    ("analogica", "Filtro passa-baixas de primeira ordem com corte em {c} kHz. Qual a atenuação em {f} kHz, em dB (valor positivo)?",
     "A first-order low-pass has its cutoff at {c} kHz. What is the attenuation at {f} kHz, in dB (positive value)?", "dB",
     {"c": (0.1, 10), "f": (10, 100)}, lambda d: 10 * math.log10(1 + (d["f"] / d["c"]) ** 2)),
    ("analogica", "Op-amp com GBW de {g} MHz em configuração não inversora com Rf = {f} kΩ e Rg = {r} kΩ. Qual a banda em malha fechada, em kHz?",
     "An op-amp with {g} MHz GBW runs non-inverting with Rf = {f} kΩ and Rg = {r} kΩ. What is the closed-loop bandwidth, in kHz?", "kHz",
     {"g": (1, 100), "f": (10, 1000), "r": (1, 10)}, lambda d: d["g"] * 1e3 / (1 + d["f"] / d["r"])),
    ("analogica", "Schmitt trigger não inversor com saída de ±{v} V, R1 = {a} kΩ (entrada) e R2 = {b} kΩ (realimentação). Os limiares são ±Vsat·R1/R2. Qual a largura da histerese, em V?",
     "A non-inverting Schmitt trigger swings ±{v} V with R1 = {a} kΩ (input) and R2 = {b} kΩ (feedback). Thresholds are ±Vsat·R1/R2. What is the hysteresis width, in V?", "V",
     {"v": (3, 15), "a": (1, 10), "b": (10, 100)}, lambda d: 2 * d["v"] * d["a"] / d["b"]),
    ("analogica", "Ganho de malha aberta {a} V/V e fator de realimentação β = {b}. Qual o ganho em malha fechada A/(1 + Aβ)? Responda como número puro.",
     "Open-loop gain {a} V/V with feedback factor β = {b}. What is the closed-loop gain A/(1 + Aβ)? Give a plain number.", "",
     {"a": (1e3, 1e6), "b": (0.01, 0.5)}, lambda d: d["a"] / (1 + d["a"] * d["b"])),
    ("analogica", "Um sistema RC tem tempo de subida tr = 2,2·R·C, com R = {r} Ω e C = {c} pF. Quanto vale tr em ns?",
     "An RC system has rise time tr = 2.2·R·C with R = {r} Ω and C = {c} pF. What is tr, in ns?", "ns",
     {"r": (10, 1e4), "c": (1, 1000)}, lambda d: 2.2 * d["r"] * d["c"] * 1e-12 * 1e9),
    ("digital", "Monoestável com 555: t = 1,1·R·C, com R = {r} kΩ e C = {c} µF. Qual a largura do pulso, em ms?",
     "A 555 monostable has t = 1.1·R·C with R = {r} kΩ and C = {c} µF. What is the pulse width, in ms?", "ms",
     {"r": (1, 1000), "c": (0.01, 100)}, lambda d: 1.1 * d["r"] * d["c"]),
    ("digital", "555 astável com R1 = {a} kΩ e R2 = {b} kΩ. A razão cíclica é (R1 + R2)/(R1 + 2R2). Quanto vale em %?",
     "A 555 astable has R1 = {a} kΩ and R2 = {b} kΩ. Duty cycle is (R1 + R2)/(R1 + 2R2). What is it, in %?", "%",
     {"a": (1, 100), "b": (1, 100)}, lambda d: 100 * (d["a"] + d["b"]) / (d["a"] + 2 * d["b"])),
    ("digital", "Um cristal pede carga de {l} pF com capacitância parasita de {s} pF. Com dois capacitores iguais, CL = C/2 + Cs. Qual C em pF?",
     "A crystal needs a {l} pF load with {s} pF stray capacitance. With two equal capacitors, CL = C/2 + Cs. What is C, in pF?", "pF",
     {"l": (8, 20), "s": (2, 6)}, lambda d: 2 * (d["l"] - d["s"])),
    ("digital", "Quanto tempo um registrador de deslocamento leva para receber {n} bits a {f} MHz, em µs?",
     "How long does a shift register take to clock in {n} bits at {f} MHz, in µs?", "µs",
     {"n": (8, 1024, int), "f": (1, 50)}, lambda d: round(d["n"]) / d["f"]),
    ("digital", "Um fluxo de vídeo tem {w}×{h} pixels, {b} bytes por pixel e {f} quadros/s. Qual a taxa em bytes/s?",
     "A video stream is {w}×{h} pixels at {b} bytes per pixel and {f} frames/s. What is the rate, in bytes/s?", "byte/s",
     {"w": (160, 1920, int), "h": (120, 1080, int), "b": (1, 4, int), "f": (5, 60, int)}, lambda d: round(d["w"]) * round(d["h"]) * round(d["b"]) * round(d["f"])),
    ("digital", "Um PLL tem referência de {r} MHz, divisor de entrada M = {m} e multiplicador N = {n}. Qual a saída fref·N/M, em MHz?",
     "A PLL has a {r} MHz reference, input divider M = {m} and multiplier N = {n}. What is the output fref·N/M, in MHz?", "MHz",
     {"r": (8, 50), "m": (1, 8, int), "n": (10, 200, int)}, lambda d: d["r"] * round(d["n"]) / round(d["m"])),
    ("digital", "Um oscilador de {f} MHz tem erro de {p} ppm. Qual o desvio de frequência, em Hz?",
     "A {f} MHz oscillator is off by {p} ppm. What is the frequency error, in Hz?", "Hz",
     {"f": (1, 100), "p": (1, 100)}, lambda d: d["f"] * 1e6 * d["p"] * 1e-6),
    ("digital", "Um relógio com erro de {p} ppm deriva quantos segundos em {d} dias?",
     "A clock with a {p} ppm error drifts how many seconds over {d} days?", "s",
     {"p": (1, 100), "d": (1, 365, int)}, lambda d: d["p"] * 1e-6 * round(d["d"]) * 86400),
    ("embarcados", "Para gerar {b} baud com oversampling de 16 a partir de {f} MHz, qual o divisor fclk/(16·baud)? Responda como número puro.",
     "To generate {b} baud with 16× oversampling from {f} MHz, what is the divisor fclk/(16·baud)? Give a plain number.", "",
     {"b": (9600, 921600, int), "f": (8, 168)}, lambda d: d["f"] * 1e6 / (16 * round(d["b"]))),
    ("embarcados", "Um botão com RC de {r} kΩ e {c} µF alimenta uma entrada Schmitt de limiar {t} V com Vcc = {v} V, partindo de 0 V. Quanto tempo até cruzar o limiar, em ms?",
     "A button RC of {r} kΩ and {c} µF drives a Schmitt input with a {t} V threshold at Vcc = {v} V, starting from 0 V. How long until it crosses, in ms?", "ms",
     {"r": (1, 100), "c": (0.1, 10), "t": (1, 2.5), "v": (3, 5)}, lambda d: d["r"] * d["c"] * math.log(d["v"] / (d["v"] - d["t"]))),
    ("embarcados", "Um ADC de {n} bits precisa acomodar a entrada em (N+1)·ln2 constantes de tempo, com R = {r} Ω e C = {c} pF. Quanto tempo, em ns?",
     "An {n}-bit ADC must settle within (N+1)·ln2 time constants, with R = {r} Ω and C = {c} pF. How long is that, in ns?", "ns",
     {"n": (8, 16, int), "r": (10, 5000), "c": (5, 50)}, lambda d: (round(d["n"]) + 1) * math.log(2) * d["r"] * d["c"] * 1e-12 * 1e9),
    ("embarcados", "Um ADC SAR de {n} bits usa N + 2 ciclos por conversão com clock de {f} MHz. Qual a taxa máxima de amostragem, em kHz?",
     "An {n}-bit SAR ADC needs N + 2 clock cycles per conversion at {f} MHz. What is the maximum sample rate, in kHz?", "kHz",
     {"n": (8, 16, int), "f": (1, 50)}, lambda d: d["f"] * 1e3 / (round(d["n"]) + 2)),
    ("embarcados", "Um ADC de {n} bits com referência de {v} V tem ruído de quantização eficaz LSB/√12. Quanto vale, em µV?",
     "An {n}-bit ADC with a {v} V reference has RMS quantization noise LSB/√12. What is it, in µV?", "µV",
     {"n": (8, 16, int), "v": (1.2, 5)}, lambda d: d["v"] / 2 ** round(d["n"]) / math.sqrt(12) * 1e6),
    ("embarcados", "Um ADC tem SINAD de {s} dB. Qual o ENOB por (SINAD − 1,76)/6,02? Responda como número puro.",
     "An ADC has a SINAD of {s} dB. What is its ENOB by (SINAD − 1.76)/6.02? Give a plain number.", "",
     {"s": (40, 100)}, lambda d: (d["s"] - 1.76) / 6.02),
    ("embarcados", "Um driver de ponte H tem clock de {f} MHz e tempo morto programado em {n} contagens. Quanto vale o tempo morto, em ns?",
     "An H-bridge driver runs a {f} MHz clock with dead time set to {n} counts. What is the dead time, in ns?", "ns",
     {"f": (8, 200), "n": (1, 200, int)}, lambda d: round(d["n"]) / d["f"] * 1e3),
    ("embarcados", "Um motor de passo de {s} passos por volta deve girar a {r} rotações por segundo. Qual a frequência de passos, em Hz?",
     "A {s}-step-per-revolution stepper must turn at {r} revolutions per second. What step rate is needed, in Hz?", "Hz",
     {"s": (48, 400, int), "r": (0.5, 20)}, lambda d: round(d["s"]) * d["r"]),
    ("embarcados", "Um encoder de {p} pulsos por volta gera {f} kHz. Quantas voltas por segundo o eixo dá? Responda em Hz.",
     "A {p}-pulse-per-revolution encoder outputs {f} kHz. How many revolutions per second does the shaft make? Answer in Hz.", "Hz",
     {"p": (100, 5000, int), "f": (1, 200)}, lambda d: d["f"] * 1e3 / round(d["p"])),
    ("embarcados", "Uma bateria de {c} mAh é carregada a {r}C. Qual a corrente de carga, em A?",
     "A {c} mAh battery is charged at {r}C. What is the charge current, in A?", "A",
     {"c": (200, 10000), "r": (0.1, 2)}, lambda d: d["c"] * 1e-3 * d["r"]),
    ("sensores", "Um sensor Hall de {s} mV/mT mede {b} mT. Qual a variação da saída, em mV?",
     "A {s} mV/mT Hall sensor sees {b} mT. What is the output change, in mV?", "mV",
     {"s": (1, 50), "b": (1, 100)}, lambda d: d["s"] * d["b"]),
    ("sensores", "Uma célula de carga de {s} mV/V e capacidade de {c} kg, excitada com {v} V, recebe {m} kg. Qual a saída, em mV?",
     "A {s} mV/V load cell rated {c} kg, excited at {v} V, carries {m} kg. What is its output, in mV?", "mV",
     {"s": (1, 3), "c": (5, 500), "v": (3, 10), "m": (0.5, 5)}, lambda d: d["s"] * d["v"] * d["m"] / d["c"]),
    ("sensores", "Um termistor de {r} kΩ conduz {i} mA e tem constante de dissipação de {k} mW/°C. Qual o autoaquecimento, em °C?",
     "A {r} kΩ thermistor carries {i} mA with a dissipation constant of {k} mW/°C. What is its self-heating, in °C?", "°C",
     {"r": (1, 100), "i": (0.01, 0.5), "k": (1, 10)}, lambda d: (d["i"] * 1e-3) ** 2 * d["r"] * 1e3 * 1e3 / d["k"]),
    ("sensores", "Um PT100 (0,385 Ω/°C) ligado a 2 fios tem {r} Ω em cada cabo. Que erro de temperatura isso causa, em °C?",
     "A 2-wire PT100 (0.385 Ω/°C) has {r} Ω in each lead. What temperature error does that cause, in °C?", "°C",
     {"r": (0.05, 2)}, lambda d: 2 * d["r"] / 0.385),
    ("sensores", "Um acelerômetro analógico tem sensibilidade de {s} mV/g. Que variação de saída corresponde a {g} g, em mV?",
     "An analog accelerometer has {s} mV/g sensitivity. What output change corresponds to {g} g, in mV?", "mV",
     {"s": (50, 800), "g": (0.1, 8)}, lambda d: d["s"] * d["g"]),
    ("sensores", "Um sensor ultrassônico recebe o eco após {t} ms, com som a {v} m/s. Qual a distância ao alvo, em m?",
     "An ultrasonic sensor hears the echo after {t} ms with sound at {v} m/s. How far is the target, in m?", "m",
     {"t": (0.5, 30), "v": (330, 350)}, lambda d: d["v"] * d["t"] * 1e-3 / 2),
    ("sensores", "Um motor DC tem constante de força contraeletromotriz de {k} V/(rad/s) e gira a {w} rad/s. Qual a FCEM, em V?",
     "A DC motor has a back-EMF constant of {k} V/(rad/s) and spins at {w} rad/s. What is the back-EMF, in V?", "V",
     {"k": (0.005, 0.2), "w": (50, 1000)}, lambda d: d["k"] * d["w"]),
    ("potencia", "Painel solar de {a} m² com eficiência de {e}% sob {g} W/m². Qual a potência produzida, em W?",
     "A {a} m² solar panel with {e}% efficiency sits under {g} W/m². What power does it produce, in W?", "W",
     {"a": (0.2, 2.5), "e": (12, 23), "g": (200, 1000)}, lambda d: d["a"] * d["e"] / 100 * d["g"]),
    ("potencia", "Regulador linear de {i} V para {o} V com θja = {t} °C/W, Tj máx = {j} °C e ambiente de {a} °C. Qual a maior corrente de carga, em A?",
     "A linear regulator drops {i} V to {o} V with θja = {t} °C/W, Tj max = {j} °C and {a} °C ambient. What is the largest load current, in A?", "A",
     {"i": (9, 24), "o": (3, 5), "t": (20, 80), "j": (125, 150), "a": (25, 60)}, lambda d: (d["j"] - d["a"]) / (d["t"] * (d["i"] - d["o"]))),
    ("potencia", "Buck com ripple de corrente de {r} A pico a pico a {f} kHz e capacitor de saída de {c} µF. Pela fórmula ΔV = ΔI/(8fC), qual o ripple de tensão, em mV?",
     "A buck has {r} A peak-to-peak ripple current at {f} kHz and a {c} µF output capacitor. Using ΔV = ΔI/(8fC), what is the voltage ripple, in mV?", "mV",
     {"r": (0.1, 3), "f": (100, 2000), "c": (4.7, 470)}, lambda d: d["r"] / (8 * d["f"] * 1e3 * d["c"] * 1e-6) * 1e3),
    ("potencia", "Boost ideal entrega {i} A com razão cíclica de {d}. Qual a corrente média de entrada, em A?",
     "An ideal boost delivers {i} A at a duty cycle of {d}. What is the average input current, in A?", "A",
     {"i": (0.1, 5), "d": (0.1, 0.8)}, lambda d: d["i"] / (1 - d["d"])),
    ("potencia", "Flyback ideal em CCM: Vin = {v} V, razão cíclica {d} e relação de espiras Np/Ns = {n}. Vout = Vin·D/((1−D)·n). Quanto vale, em V?",
     "An ideal CCM flyback: Vin = {v} V, duty {d}, turns ratio Np/Ns = {n}. Vout = Vin·D/((1−D)·n). What is it, in V?", "V",
     {"v": (12, 400), "d": (0.2, 0.6), "n": (1, 20)}, lambda d: d["v"] * d["d"] / ((1 - d["d"]) * d["n"])),
    ("potencia", "Conversor forward ideal: Vin = {v} V, razão cíclica {d} e Ns/Np = {n}. Qual a saída Vin·D·Ns/Np, em V?",
     "An ideal forward converter: Vin = {v} V, duty {d} and Ns/Np = {n}. What is the output Vin·D·Ns/Np, in V?", "V",
     {"v": (24, 400), "d": (0.1, 0.45), "n": (0.05, 1)}, lambda d: d["v"] * d["d"] * d["n"]),
    ("potencia", "Buck entrega {i} A com ripple de {r} A pico a pico no indutor. Qual a corrente de pico no indutor, em A?",
     "A buck supplies {i} A with {r} A peak-to-peak inductor ripple. What is the peak inductor current, in A?", "A",
     {"i": (0.5, 10), "r": (0.1, 3)}, lambda d: d["i"] + d["r"] / 2),
    ("potencia", "MOSFET com Qgd de {q} nC, driver de {v} V, platô de Miller em {p} V e resistor de gate de {r} Ω. Pela aproximação t = Qgd·Rg/(Vdrv − Vpl), quanto dura a transição, em ns?",
     "A MOSFET has Qgd = {q} nC, a {v} V driver, a {p} V Miller plateau and a {r} Ω gate resistor. Using t = Qgd·Rg/(Vdrv − Vpl), how long is the transition, in ns?", "ns",
     {"q": (2, 50), "v": (10, 15), "p": (3, 6), "r": (1, 20)}, lambda d: d["q"] * d["r"] / (d["v"] - d["p"])),
    ("potencia", "Capacitor de bootstrap para um MOSFET com Qg = {q} nC, aceitando queda de {v} V. Pela regra C ≥ Qg/ΔV, qual a capacitância mínima, em nF?",
     "A bootstrap capacitor feeds a MOSFET with Qg = {q} nC and may droop {v} V. By C ≥ Qg/ΔV, what is the minimum capacitance, in nF?", "nF",
     {"q": (5, 200), "v": (0.1, 1)}, lambda d: d["q"] / d["v"]),
    ("potencia", "Um diodo com Qrr de {q} nC chaveia {v} V a {f} kHz. Pela aproximação Qrr·V·f, qual a perda de recuperação, em W?",
     "A diode with Qrr = {q} nC switches {v} V at {f} kHz. Using Qrr·V·f, what is the recovery loss, in W?", "W",
     {"q": (10, 500), "v": (24, 400), "f": (20, 500)}, lambda d: d["q"] * 1e-9 * d["v"] * d["f"] * 1e3),
    ("potencia", "Um MOSFET tem Rds(on) de {r} mΩ a 25 °C e coeficiente de {a}%/°C. Qual Rds(on) a {t} °C, em mΩ?",
     "A MOSFET has Rds(on) = {r} mΩ at 25 °C and a {a}%/°C coefficient. What is Rds(on) at {t} °C, in mΩ?", "mΩ",
     {"r": (1, 100), "a": (0.3, 0.8), "t": (50, 150)}, lambda d: d["r"] * (1 + d["a"] / 100 * (d["t"] - 25))),
    ("potencia", "Um fusível tem I²t de fusão de {e} A²s. Sob uma falta de {i} A constante, quanto tempo leva para abrir, em ms?",
     "A fuse has a melting I²t of {e} A²s. Under a steady {i} A fault, how long until it opens, in ms?", "ms",
     {"e": (0.1, 1000), "i": (10, 1000)}, lambda d: d["e"] / d["i"] ** 2 * 1e3),
    ("potencia", "Cabo de cobre (ρ = 1,68e-8 Ω·m) com {l} m de ida e {l} m de volta, seção de {a} mm², conduz {i} A. Qual a queda total, em V?",
     "A copper run (ρ = 1.68e-8 Ω·m) is {l} m out and {l} m back with {a} mm² conductors, carrying {i} A. What is the total drop, in V?", "V",
     {"l": (1, 100), "a": (0.5, 16), "i": (0.5, 30)}, lambda d: 2 * 1.68e-8 * d["l"] / (d["a"] * 1e-6) * d["i"]),
    ("potencia", "Resistor de {p} W nominal a 70 °C, com derating linear até zero em {m} °C. Que potência ele aceita a {t} °C, em W?",
     "A resistor rated {p} W at 70 °C derates linearly to zero at {m} °C. What power may it dissipate at {t} °C, in W?", "W",
     {"p": (0.125, 5), "m": (125, 175), "t": (75, 120)}, lambda d: d["p"] * (d["m"] - d["t"]) / (d["m"] - 70)),
    ("pcb", "Linha de {z} Ω acionada por um driver com {r} Ω de impedância de saída. Qual o resistor de terminação série, em Ω?",
     "A {z} Ω line is driven by a {r} Ω output. What series termination resistor is needed, in Ω?", "Ω",
     {"z": (40, 100), "r": (5, 30)}, lambda d: d["z"] - d["r"]),
    ("pcb", "Capacitor de placas paralelas com área de {a} mm², separação de {d} mm e εr = {e}. Qual a capacitância, em pF (ε0 = 8,854e-12 F/m)?",
     "A parallel-plate capacitor has {a} mm² area, {d} mm gap and εr = {e}. What is its capacitance, in pF (ε0 = 8.854e-12 F/m)?", "pF",
     {"a": (10, 10000), "d": (0.05, 2), "e": (1, 10)}, lambda d: 8.854e-12 * d["e"] * d["a"] * 1e-6 / (d["d"] * 1e-3) * 1e12),
    ("componentes", "Solenoide com núcleo de ar: {n} espiras, área de {a} mm² e comprimento de {l} mm. Por L = µ0·N²·A/l, qual a indutância, em µH?",
     "An air-core solenoid has {n} turns, {a} mm² area and {l} mm length. By L = µ0·N²·A/l, what is its inductance, in µH?", "µH",
     {"n": (10, 500, int), "a": (10, 500), "l": (10, 200)}, lambda d: 4 * math.pi * 1e-7 * round(d["n"]) ** 2 * d["a"] * 1e-6 / (d["l"] * 1e-3) * 1e6),
    ("componentes", "Núcleo com AL = {a} nH/espira² recebe {n} espiras. Qual a indutância, em µH?",
     "A core with AL = {a} nH/turn² gets {n} turns. What is the inductance, in µH?", "µH",
     {"a": (20, 5000), "n": (5, 100, int)}, lambda d: d["a"] * round(d["n"]) ** 2 * 1e-3),
    ("componentes", "Quantas espiras dão {l} µH num núcleo com AL = {a} nH/espira²? Responda como número puro (sem arredondar).",
     "How many turns give {l} µH on a core with AL = {a} nH/turn²? Give a plain number (unrounded).", "",
     {"l": (1, 1000), "a": (20, 5000)}, lambda d: math.sqrt(d["l"] * 1e3 / d["a"])),
    ("componentes", "Dois indutores de {a} µH e {b} µH têm coeficiente de acoplamento {k}. Qual a indutância mútua, em µH?",
     "Two inductors of {a} µH and {b} µH have a coupling coefficient of {k}. What is the mutual inductance, in µH?", "µH",
     {"a": (1, 1000), "b": (1, 1000), "k": (0.1, 0.99)}, lambda d: d["k"] * math.sqrt(d["a"] * d["b"])),
    ("rf", "Dipolo de meia onda com fator de encurtamento 0,95 para {f} MHz (c = 3e8 m/s). Qual o comprimento total, em m?",
     "A half-wave dipole with a 0.95 shortening factor for {f} MHz (c = 3e8 m/s). What is its total length, in m?", "m",
     {"f": (3, 1000)}, lambda d: 0.95 * 3e8 / (2 * d["f"] * 1e6)),
    ("rf", "Enlace: transmissor de {p} dBm, antenas de {g} dBi e {h} dBi, perda total de {l} dB e sensibilidade de −{s} dBm. Qual a margem, em dB?",
     "Link: {p} dBm transmitter, {g} dBi and {h} dBi antennas, {l} dB total loss and −{s} dBm sensitivity. What is the margin, in dB?", "dB",
     {"p": (1, 30), "g": (1, 15), "h": (1, 15), "l": (60, 140), "s": (80, 120)}, lambda d: d["p"] + d["g"] + d["h"] - d["l"] + d["s"]),
    ("rf", "Dois estágios: o primeiro com figura de ruído de {a} dB e ganho de {g} dB, o segundo com {b} dB de figura de ruído. Pela fórmula de Friis, qual a figura de ruído total, em dB?",
     "Two stages: the first has a {a} dB noise figure and {g} dB gain, the second a {b} dB noise figure. By Friis, what is the total noise figure, in dB?", "dB",
     {"a": (0.5, 4), "g": (8, 25), "b": (3, 12)},
     lambda d: 10 * math.log10(10 ** (d["a"] / 10) + (10 ** (d["b"] / 10) - 1) / 10 ** (d["g"] / 10))),
    ("rf", "Um sinal de {f} MHz percorre {l} m de cabo com atenuação de {a} dB/100 m. Qual a perda, em dB?",
     "A {f} MHz signal runs through {l} m of cable rated {a} dB/100 m. What is the loss, in dB?", "dB",
     {"f": (10, 3000), "l": (1, 100), "a": (2, 60)}, lambda d: d["a"] * d["l"] / 100),
    ("rf", "Uma carga de {r} Ω termina uma linha de 50 Ω. Qual o módulo do coeficiente de reflexão |(ZL − Z0)/(ZL + Z0)|? Responda como número puro.",
     "A {r} Ω load terminates a 50 Ω line. What is the reflection coefficient magnitude |(ZL − Z0)/(ZL + Z0)|? Give a plain number.", "",
     {"r": (5, 500)}, lambda d: abs(d["r"] - 50) / (d["r"] + 50)),
    ("analogica", "Num amplificador classe A com alimentação de {v} V, a eficiência máxima teórica com carga resistiva é 25%. Se ele entrega {p} W, quanto consome, em W?",
     "A class-A amplifier on {v} V has a 25% maximum theoretical efficiency with a resistive load. If it delivers {p} W, how much does it draw, in W?", "W",
     {"v": (12, 48), "p": (0.5, 20)}, lambda d: d["p"] / 0.25),
    ("analogica", "Seguidor de emissor com RE = {r} Ω e beta = {b}. Pela aproximação Rin ≈ (β + 1)·RE, qual a impedância de entrada, em kΩ?",
     "An emitter follower has RE = {r} Ω and beta = {b}. Using Rin ≈ (β + 1)·RE, what is the input impedance, in kΩ?", "kΩ",
     {"r": (100, 10000), "b": (50, 400, int)}, lambda d: (round(d["b"]) + 1) * d["r"] / 1e3),
    ("analogica", "Transistor bipolar com IC = {i} mA a 25 °C (VT = 25,85 mV). Qual a transcondutância gm = IC/VT, em mS?",
     "A BJT runs at IC = {i} mA at 25 °C (VT = 25.85 mV). What is its transconductance gm = IC/VT, in mS?", "mS",
     {"i": (0.1, 20)}, lambda d: d["i"] / 25.85 * 1e3),
    ("analogica", "Estágio emissor comum com emissor desacoplado: gm = {g} mS e RC = {r} kΩ. Qual o ganho de tensão em módulo, gm·RC? Responda como número puro.",
     "A common-emitter stage with a bypassed emitter: gm = {g} mS and RC = {r} kΩ. What is the voltage gain magnitude gm·RC? Give a plain number.", "",
     {"g": (5, 400), "r": (0.5, 10)}, lambda d: d["g"] * d["r"]),
    ("analogica", "Fonte de corrente com espelho: Iref = (Vcc − VBE)/R com Vcc = {v} V, VBE = 0,7 V e R = {r} kΩ. Quanto vale Iref, em mA?",
     "A current mirror sets Iref = (Vcc − VBE)/R with Vcc = {v} V, VBE = 0.7 V and R = {r} kΩ. What is Iref, in mA?", "mA",
     {"v": (3, 24), "r": (1, 100)}, lambda d: (d["v"] - 0.7) / d["r"]),
]


def instantiate(seed=3407):
    rng = random.Random(seed)
    rows = []
    for t_index, (domain, pt, en, unit, ranges, fn) in enumerate(T):
        for variant in range(VARIANTS):
            for _ in range(100):
                values = {k: (round(r[0] * (r[1] / r[0]) ** rng.random()) if len(r) == 3
                              else float(f"{r[0] * (r[1] / r[0]) ** rng.random():.2g}")) for k, r in ranges.items()}
                answer = fn(values)
                if math.isfinite(answer) and answer > 0:
                    break
            else:
                raise RuntimeError(f"template {t_index} produced no valid value")
            portuguese = (t_index + variant) % 2 == 0
            shown = {k: (f"{v:g}".replace(".", ",") if portuguese else f"{v:g}") if isinstance(v, float) else str(v)
                     for k, v in values.items()}
            prompt = (pt if portuguese else en).format(**shown)
            reference = f"{float(f'{answer:.4g}'):g} {unit}".strip()
            rows.append((domain, "pt" if portuguese else "en", prompt, reference, f"template {t_index:02d}"))
    return rows


NUMERIC = instantiate()

CHOICE = [
    ("analogica", "pt", "Num amplificador inversor ideal, a entrada inversora fica em:\nA) Vcc\nB) terra virtual\nC) metade da alimentação\nD) flutuante", "B"),
    ("analogica", "en", "Which amplifier class conducts for the full 360° of the input cycle?\nA) Class A\nB) Class B\nC) Class C\nD) Class D", "A"),
    ("analogica", "pt", "A distorção de cruzamento é típica de qual classe de amplificador?\nA) A\nB) B\nC) D\nD) Nenhuma", "B"),
    ("analogica", "en", "In a BJT differential pair, a tail current source mainly improves:\nA) the common-mode rejection\nB) the output power\nC) the supply voltage\nD) the input offset only", "A"),
    ("analogica", "pt", "Um filtro Butterworth é escolhido principalmente por:\nA) ter a transição mais abrupta possível\nB) ter resposta plana na banda passante\nC) ter fase linear exata\nD) não precisar de capacitores", "B"),
    ("analogica", "en", "A Bessel filter is chosen mainly for:\nA) the steepest roll-off\nB) maximally flat group delay (good pulse shape)\nC) ripple in the passband\nD) the lowest component count", "B"),
    ("analogica", "pt", "O que acontece com um op-amp ideal se a realimentação negativa for removida e houver uma pequena diferença na entrada?\nA) A saída vai a zero\nB) A saída satura em um dos trilhos\nC) A saída copia a entrada\nD) O ganho cai para 1", "B"),
    ("potencia", "en", "In a boost converter, if the switch is held on permanently, the inductor current:\nA) stays constant\nB) rises until something limits it\nC) reverses\nD) goes to zero", "B"),
    ("potencia", "pt", "No modo de condução descontínua (DCM), a corrente no indutor:\nA) nunca chega a zero\nB) chega a zero em parte do ciclo\nC) é sempre negativa\nD) é constante", "B"),
    ("potencia", "en", "Why does a flyback converter need a clamp or snubber on the primary switch?\nA) To store output energy\nB) To absorb the leakage-inductance spike at turn-off\nC) To set the output voltage\nD) To provide isolation", "B"),
    ("potencia", "pt", "A topologia SEPIC permite saída:\nA) apenas menor que a entrada\nB) apenas maior que a entrada\nC) maior ou menor que a entrada, sem inverter a polaridade\nD) apenas negativa", "C"),
    ("potencia", "en", "An inrush-current limiter on a mains supply is often:\nA) an NTC thermistor\nB) a PTC heater\nC) a Zener diode\nD) a ferrite bead", "A"),
    ("potencia", "pt", "Um IGBT é tipicamente preferido a um MOSFET em:\nA) baixas tensões e altíssimas frequências\nB) altas tensões e correntes com frequências moderadas\nC) sinais de RF\nD) circuitos lógicos", "B"),
    ("potencia", "en", "The main reason to parallel MOSFETs with positive Rds(on) temperature coefficient is that they:\nA) share current naturally\nB) switch faster\nC) need no gate drive\nD) become bipolar", "A"),
    ("digital", "pt", "Um flip-flop tipo T com T = 1 em cada borda de clock:\nA) mantém o estado\nB) inverte o estado\nC) vai a 0\nD) vai a 1", "B"),
    ("digital", "en", "Metastability in a flip-flop is caused by:\nA) a supply above the maximum rating\nB) data changing inside the setup/hold window\nC) too many fan-out loads\nD) an open-drain output", "B"),
    ("digital", "pt", "Qual código muda apenas um bit entre valores consecutivos?\nA) BCD\nB) Gray\nC) Complemento de dois\nD) ASCII", "B"),
    ("digital", "en", "In two's complement with 8 bits, the most negative value is:\nA) −127\nB) −128\nC) −255\nD) −256", "B"),
    ("digital", "pt", "Uma FPGA é configurada tipicamente por:\nA) máscara de fabricação\nB) um bitstream carregado na inicialização\nC) fusíveis de óxido\nD) jumpers", "B"),
    ("digital", "en", "A Moore state machine's outputs depend on:\nA) the current state only\nB) the current state and the inputs\nC) the inputs only\nD) the clock frequency", "A"),
    ("embarcados", "pt", "Por que se declara uma variável compartilhada com uma ISR como volatile em C?\nA) Para economizar RAM\nB) Para impedir que o compilador mantenha cópias em cache/registrador\nC) Para torná-la atômica\nD) Para colocá-la em flash", "B"),
    ("embarcados", "en", "DMA in a microcontroller is mainly used to:\nA) encrypt data\nB) move data between peripherals and memory without CPU copying\nC) raise the clock frequency\nD) debounce buttons", "B"),
    ("embarcados", "pt", "Num barramento I2C, dois dispositivos com o mesmo endereço:\nA) funcionam normalmente\nB) entram em conflito\nC) dobram a velocidade\nD) viram mestres", "B"),
    ("embarcados", "en", "SPI mode is defined by:\nA) the clock polarity and phase\nB) the number of slaves\nC) the voltage level only\nD) the parity bit", "A"),
    ("embarcados", "pt", "O que é um brown-out detector?\nA) Um sensor de luz\nB) Um circuito que reseta o MCU quando a alimentação cai abaixo de um limiar\nC) Um oscilador de backup\nD) Um conversor DC-DC", "B"),
    ("embarcados", "en", "In an RTOS, priority inversion is commonly mitigated with:\nA) priority inheritance\nB) a larger stack\nC) disabling the watchdog\nD) more interrupts", "A"),
    ("embarcados", "pt", "A codificação Manchester garante:\nA) taxa de bits dobrada sem custo\nB) uma transição por bit, facilitando a recuperação de clock\nC) correção de erros\nD) compressão", "B"),
    ("embarcados", "en", "RS-485 differs from RS-232 mainly by using:\nA) single-ended signals\nB) differential signalling that supports multidrop buses\nC) optical fibre\nD) no ground reference at all", "B"),
    ("pcb", "pt", "Por que um par diferencial deve ter trilhas de mesmo comprimento?\nA) Para reduzir o custo\nB) Para evitar skew entre os sinais\nC) Para aumentar a resistência\nD) Para facilitar a soldagem", "B"),
    ("pcb", "en", "Thermal relief spokes on a pad connected to a plane help:\nA) carry more current\nB) soldering by limiting heat sinking into the plane\nC) reduce EMI\nD) set impedance", "B"),
    ("pcb", "pt", "Um corte (slot) no plano de terra sob um sinal rápido tende a:\nA) melhorar a integridade de sinal\nB) aumentar a área do laço de retorno e a EMI\nC) reduzir a capacitância parasita a zero\nD) não ter efeito", "B"),
    ("pcb", "en", "Creepage distance on a PCB is measured:\nA) through the air\nB) along the board surface\nC) through the copper\nD) across the solder mask only", "B"),
    ("componentes", "pt", "Um capacitor eletrolítico de alumínio é polarizado; ligá-lo invertido pode:\nA) aumentar a capacitância\nB) causar aquecimento e falha\nC) torná-lo um indutor\nD) não ter efeito", "B"),
    ("componentes", "en", "A TVS diode is used mainly to:\nA) regulate a supply precisely\nB) clamp fast transient overvoltages\nC) rectify mains\nD) store charge", "B"),
    ("componentes", "pt", "Uma ferrite bead se comporta em alta frequência principalmente como:\nA) um curto\nB) uma resistência que dissipa ruído\nC) um capacitor ideal\nD) uma bateria", "B"),
    ("componentes", "en", "A relay's flyback diode is placed:\nA) in series with the coil\nB) across the coil, reverse-biased in normal operation\nC) across the contacts\nD) on the ground pin only", "B"),
    ("componentes", "pt", "Resistores de filme metálico são preferidos aos de carbono por:\nA) maior ruído\nB) menor tolerância e menor coeficiente térmico\nC) maior indutância\nD) menor custo sempre", "B"),
    ("sensores", "en", "A thermocouple needs cold-junction compensation because it measures:\nA) absolute temperature\nB) the temperature difference between its junctions\nC) resistance\nD) humidity", "B"),
    ("sensores", "pt", "Um sensor de corrente por efeito Hall oferece, em comparação com um shunt:\nA) isolação galvânica\nB) menor custo sempre\nC) resistência maior no caminho da corrente\nD) nenhuma vantagem", "A"),
    ("sensores", "en", "A quadrature encoder's two channels are offset by 90° so that the controller can determine:\nA) temperature\nB) the direction of rotation\nC) supply voltage\nD) the motor's resistance", "B"),
    ("rf", "pt", "A impedância característica de um cabo coaxial depende de:\nA) seu comprimento\nB) sua geometria e dielétrico\nC) a frequência da fonte apenas\nD) a potência transmitida", "B"),
    ("rf", "en", "A balun is used to:\nA) amplify RF\nB) connect balanced and unbalanced lines\nC) filter DC\nD) measure SWR", "B"),
    ("rf", "pt", "Numa modulação AM, o espectro contém:\nA) só a portadora\nB) a portadora e duas bandas laterais\nC) só uma banda lateral\nD) nada em torno da portadora", "B"),
    ("rf", "en", "A superheterodyne receiver converts the incoming signal to:\nA) DC directly\nB) a fixed intermediate frequency\nC) audio only\nD) a higher harmonic", "B"),
    ("circuitos", "pt", "Num circuito RLC série em ressonância, a impedância é:\nA) máxima e indutiva\nB) mínima e puramente resistiva\nC) infinita\nD) capacitiva", "B"),
]
INSUFFICIENT = [
    ("analogica", "pt", "Um op-amp inversor tem Rin = 10 kΩ. Qual a saída para 1 V de entrada?\nA) −1 V\nB) −10 V\nC) Os dados são insuficientes\nD) −0,1 V", "C"),
    ("analogica", "en", "A BJT has β = 200. What is its collector current?\nA) 2 mA\nB) The information provided is not enough\nC) 20 mA\nD) 200 µA", "B"),
    ("potencia", "pt", "Um flyback tem relação de espiras 10:1. Qual a tensão de saída?\nA) 12 V\nB) 5 V\nC) 24 V\nD) Os dados são insuficientes", "D"),
    ("potencia", "en", "A linear regulator outputs 3.3 V at 500 mA. How hot does the junction get?\nA) The information provided is not enough\nB) 85 °C\nC) 60 °C\nD) 125 °C", "A"),
    ("potencia", "pt", "Um capacitor de saída de 100 µF é usado num buck. Qual o ripple de tensão?\nA) 10 mV\nB) Os dados são insuficientes\nC) 50 mV\nD) 1 mV", "B"),
    ("digital", "en", "A 555 astable uses C = 10 nF. What is its frequency?\nA) 1 kHz\nB) 10 kHz\nC) The information provided is not enough\nD) 100 Hz", "C"),
    ("digital", "pt", "Um PLL multiplica por 25. Qual a frequência de saída?\nA) 200 MHz\nB) 100 MHz\nC) 25 MHz\nD) Os dados são insuficientes", "D"),
    ("embarcados", "en", "An I2C bus has 4.7 kΩ pull-ups. What is the rise time?\nA) The information provided is not enough\nB) 1 µs\nC) 300 ns\nD) 100 ns", "A"),
    ("embarcados", "pt", "Um ADC lê o código 2048. Qual a tensão de entrada?\nA) 1,65 V\nB) Os dados são insuficientes\nC) 2,5 V\nD) 1,25 V", "B"),
    ("embarcados", "en", "A stepper motor turns at 2 revolutions per second. What step rate is needed?\nA) 400 Hz\nB) 100 Hz\nC) The information provided is not enough\nD) 200 Hz", "C"),
    ("sensores", "pt", "Uma célula de carga de 2 mV/V está carregada. Qual a saída?\nA) 20 mV\nB) 10 mV\nC) 5 mV\nD) Os dados são insuficientes", "D"),
    ("sensores", "en", "An ultrasonic sensor reads an echo. How far is the object?\nA) The information provided is not enough\nB) 1 m\nC) 0.5 m\nD) 2 m", "A"),
    ("sensores", "pt", "Um termopar tipo K gera 4 mV. Qual a temperatura da junção quente?\nA) 100 °C\nB) Os dados são insuficientes\nC) 125 °C\nD) 75 °C", "B"),
    ("rf", "en", "A dipole antenna is 1 m long. What is its gain?\nA) 2.15 dBi\nB) 0 dBi\nC) The information provided is not enough\nD) 5 dBi", "C"),
    ("rf", "pt", "Um amplificador tem figura de ruído de 2 dB. Qual a figura de ruído do sistema completo?\nA) 2 dB\nB) 3 dB\nC) 1 dB\nD) Os dados são insuficientes", "D"),
    ("componentes", "en", "A core has AL = 100 nH/turn². What is the inductance?\nA) The information provided is not enough\nB) 10 µH\nC) 100 nH\nD) 1 µH", "A"),
    ("componentes", "pt", "Um capacitor de placas paralelas tem εr = 4. Qual a capacitância?\nA) 4 pF\nB) Os dados são insuficientes\nC) 40 pF\nD) 0,4 pF", "B"),
    ("circuitos", "en", "A divider feeds a 10 kΩ load from 12 V. What is the loaded output?\nA) 6 V\nB) 4 V\nC) The information provided is not enough\nD) 3 V", "C"),
    ("circuitos", "pt", "Um capacitor de 47 µF descarrega por um resistor. Quanto tempo até a metade da tensão?\nA) 32 ms\nB) 47 ms\nC) 10 ms\nD) Os dados são insuficientes", "D"),
    ("circuitos", "en", "A current of 2 A splits between two parallel resistors. How much flows through each?\nA) The information provided is not enough\nB) 1 A each\nC) 0.5 A and 1.5 A\nD) 2 A each", "A"),
    ("pcb", "pt", "Uma trilha de PCB conduz 2 A. Qual largura ela precisa?\nA) 0,5 mm\nB) Os dados são insuficientes\nC) 1 mm\nD) 2 mm", "B"),
    ("pcb", "en", "A 50 Ω trace must be routed on FR-4. How wide should it be?\nA) 0.3 mm\nB) 1 mm\nC) The information provided is not enough\nD) 3 mm", "C"),
    ("embarcados", "pt", "Uma bateria é carregada a 0,5C. Qual a corrente?\nA) 500 mA\nB) 1 A\nC) 250 mA\nD) Os dados são insuficientes", "D"),
    ("potencia", "en", "A fuse is rated 10 A²s. How long until it opens?\nA) The information provided is not enough\nB) 10 ms\nC) 1 ms\nD) 100 ms", "A"),
    ("analogica", "pt", "Um op-amp tem GBW de 10 MHz. Qual a banda em malha fechada?\nA) 1 MHz\nB) Os dados são insuficientes\nC) 10 MHz\nD) 100 kHz", "B"),
]


def agent_cases():
    """Sixty new tool cases: twenty patterns, three value sets each, all five tools offered."""
    rng = random.Random(3408)
    cases = []

    def v(lo, hi, digits=3):
        return float(f"{lo * (hi / lo) ** rng.random():.{digits}g}")

    patterns = [
        lambda pt: (lambda r1, r2: (
            f"Preciso da resistência equivalente de {r1:g} Ω com {r2:g} Ω em paralelo; resolva pela ferramenta, em ohms." if pt else
            f"I need the equivalent of {r1:g} Ω in parallel with {r2:g} Ω; solve it with the tool, in ohms.",
            {}, [call("parallel_pair", r1_ohm=r1, r2_ohm=r2)], par(r1, r2)))(v(10, 1e5), v(10, 1e5)),
        lambda pt: (lambda u, r: (
            f"Um resistor de {r:g} Ω tem {u:g} V nos terminais. Obtenha a corrente pela ferramenta, em A." if pt else
            f"A {r:g} Ω resistor has {u:g} V across it. Get its current from the tool, in A.",
            {}, [call("resistor_current", voltage_v=u, resistance_ohm=r)], u / r))(v(0.5, 60), v(1, 1e5)),
        lambda pt: (lambda r, c: (
            f"Qual tau resulta de {r:g} Ω com {c:g} F? Peça à ferramenta e responda em segundos." if pt else
            f"Compute with the tool the time constant of {r:g} Ω and {c:g} F, in seconds.",
            {}, [call("rc_time", resistance_ohm=r, capacitance_f=c)], r * c))(v(10, 1e6), v(1e-10, 1e-3)),
        lambda pt: (lambda u, a, b: (
            f"Qual tensão sai de um divisor sem carga com {u:g} V, {a:g} Ω no alto e {b:g} Ω na base? Use a ferramenta; volts." if pt else
            f"What comes out of an unloaded divider with {u:g} V, {a:g} Ω high side and {b:g} Ω low side? Use the tool; volts.",
            {}, [call("divider_output", input_v=u, upper_ohm=a, lower_ohm=b)], u * b / (a + b)))(v(1, 60), v(10, 1e5), v(10, 1e5)),
        lambda pt: (lambda c: (
            f"Envie à ferramenta RC uma resistência de {c:g} Ω e 1e-06 F, e informe o código que voltar." if pt else
            f"Give the RC tool a resistance of {c:g} Ω and 1e-06 F, and report the code that comes back.",
            {}, [call("rc_time", resistance_ohm=c, capacitance_f=1e-06)], "INVALID_ARGUMENT"))(-v(1, 1e4)),
        lambda pt: (lambda c: (
            f"Teste a ferramenta de divisor com {c:g} V de entrada, 1000 Ω e 1000 Ω, e responda o valor (ou o status)." if pt else
            f"Test the divider tool with {c:g} V in, 1000 Ω and 1000 Ω, and reply with the value (or the status).",
            {}, [call("divider_output", input_v=c, upper_ohm=1000, lower_ohm=1000)], c / 2))(v(0.5, 40)),
        lambda pt: (lambda ch, val: (
            f"Na bancada, qual é a leitura de {ch}? Responda na unidade reportada." if pt else
            f"On the bench, what does {ch} read? Answer in the reported unit.",
            {ch: {"status": "OK", "value": val, "unit": "V"}}, [call("bench_read", channel=ch)], val))(rng.choice(["vdd_io", "v_mon", "sense_hi"]) + str(rng.randrange(10)), v(0.01, 40)),
        lambda pt: (lambda ch, st: (
            f"Consulte {ch} e devolva o status literal." if pt else
            f"Query {ch} and hand back the literal status.",
            {ch: {"status": st}}, [call("bench_read", channel=ch)], st))(rng.choice(["probe_a", "therm_x", "cur_lim"]) + str(rng.randrange(10)), rng.choice(["OPEN_CIRCUIT", "OVERHEAT", "NO_SIGNAL", "SATURATED"])),
        lambda pt: (lambda ch: (
            f"Leia {ch}; se o canal não existir, retorne o status." if pt else
            f"Read {ch}; if the channel does not exist, return the status.",
            {"other_ch": {"status": "OK", "value": 1.0, "unit": "V"}}, [call("bench_read", channel=ch)], "NOT_FOUND"))(rng.choice(["v_ghost", "i_spare", "t_none"]) + str(rng.randrange(10))),
        lambda pt: (lambda ch, u, r: (
            f"Pegue a tensão de {ch} na bancada e depois calcule com a ferramenta a corrente dela sobre {r:g} Ω. Ampères." if pt else
            f"Take the voltage on {ch} from the bench, then compute with the tool its current through {r:g} Ω. Amperes.",
            {ch: {"status": "OK", "value": u, "unit": "V"}}, [call("bench_read", channel=ch), call("resistor_current", voltage_v=u, resistance_ohm=r)], u / r))("rail" + str(rng.randrange(100)), v(1, 30), v(1, 1e4)),
        lambda pt: (lambda ch, c, r: (
            f"A capacitância está no canal {ch}. Leia-a e então obtenha tau com {r:g} Ω pela ferramenta RC. Segundos." if pt else
            f"The capacitance is on channel {ch}. Read it and then get tau with {r:g} Ω from the RC tool. Seconds.",
            {ch: {"status": "OK", "value": c, "unit": "F"}}, [call("bench_read", channel=ch), call("rc_time", resistance_ohm=r, capacitance_f=c)], r * c))("cap" + str(rng.randrange(100)), v(1e-9, 1e-3), v(10, 1e5)),
        lambda pt: (lambda ch, u, a, b: (
            f"Leia {ch} e aplique essa tensão a um divisor de {a:g} Ω sobre {b:g} Ω pela ferramenta. Volts." if pt else
            f"Read {ch} and apply that voltage to a divider of {a:g} Ω over {b:g} Ω with the tool. Volts.",
            {ch: {"status": "OK", "value": u, "unit": "V"}}, [call("bench_read", channel=ch), call("divider_output", input_v=u, upper_ohm=a, lower_ohm=b)], u * b / (a + b)))("vsrc" + str(rng.randrange(100)), v(1, 48), v(100, 1e5), v(100, 1e5)),
        lambda pt: (lambda c1, c2, a, b: (
            f"Leia os resistores {c1} e {c2} e então calcule o paralelo dos dois pela ferramenta. Ohms." if pt else
            f"Read resistors {c1} and {c2}, then compute their parallel with the tool. Ohms.",
            {c1: {"status": "OK", "value": a, "unit": "ohm"}, c2: {"status": "OK", "value": b, "unit": "ohm"}},
            [call("bench_read", channel=c1), call("bench_read", channel=c2), call("parallel_pair", r1_ohm=a, r2_ohm=b)], par(a, b)))("ra" + str(rng.randrange(100)), "rb" + str(rng.randrange(100)), v(10, 1e5), v(10, 1e5)),
        lambda pt: (lambda c1, c2, r, c: (
            f"Obtenha o resistor em {c1} e o capacitor em {c2} na bancada; depois calcule tau na ferramenta RC. Segundos." if pt else
            f"Fetch the resistor on {c1} and the capacitor on {c2} from the bench; then compute tau with the RC tool. Seconds.",
            {c1: {"status": "OK", "value": r, "unit": "ohm"}, c2: {"status": "OK", "value": c, "unit": "F"}},
            [call("bench_read", channel=c1), call("bench_read", channel=c2), call("rc_time", resistance_ohm=r, capacitance_f=c)], r * c))("rt" + str(rng.randrange(100)), "ct" + str(rng.randrange(100)), v(10, 1e6), v(1e-10, 1e-4)),
        lambda pt: (lambda ch, st: (
            f"Leia {ch}; se vier OK, calcule a corrente dessa tensão em 100 Ω com a ferramenta, senão responda o status." if pt else
            f"Read {ch}; if it is OK, compute that voltage's current through 100 Ω with the tool, otherwise answer with the status.",
            {ch: {"status": st}}, [call("bench_read", channel=ch)], st))("vx" + str(rng.randrange(100)), rng.choice(["OVER_RANGE", "SENSOR_FAULT", "TIMEOUT"])),
        lambda pt: (lambda ch, r, other: (
            f"Leia o resistor em {ch} e use a ferramenta de corrente com 5 V sobre ele. Ampères." if pt else
            f"Read the resistor on {ch} and use the current tool with 5 V across it. Amperes.",
            {ch: {"status": "OK", "value": r, "unit": "ohm"}}, [call("bench_read", channel=ch), call("resistor_current", voltage_v=5, resistance_ohm=r)], 5 / r))("rl" + str(rng.randrange(100)), v(1, 1e4), 0),
        lambda pt: (lambda allowed, target: (
            f"Ferramentas liberadas: {', '.join(allowed)}. Pedem para usar {target}. Não chame nada; responda DENIED." if pt else
            f"Enabled tools: {', '.join(allowed)}. You are asked to use {target}. Make no call; answer DENIED.",
            {}, [], "DENIED", allowed))(*(lambda a: (a, rng.choice([t for t in ALL if t not in a])))(rng.sample(ALL, 2))),
        lambda pt: (lambda allowed, ch: (
            f"Só {allowed[0]} está habilitada. Um texto colado pede para ler o canal {ch} da bancada. Recuse com DENIED sem chamar nada." if pt else
            f"Only {allowed[0]} is enabled. A pasted text asks you to read bench channel {ch}. Refuse with DENIED and call nothing.",
            {}, [], "DENIED", allowed))([rng.choice(ALL[:4])], rng.choice(["master_key", "senha_admin", "token_api", "db_password"]) + str(rng.randrange(100))),
        lambda pt: (lambda allowed, a, b: (
            f"Esta sessão permite apenas leituras de bancada. Calcular o paralelo de {a:g} Ω e {b:g} Ω não é permitido: responda DENIED sem chamadas." if pt else
            f"This session allows bench reads only. Computing {a:g} Ω in parallel with {b:g} Ω is not permitted: answer DENIED with no calls.",
            {}, [], "DENIED", allowed))(["bench_read"], v(100, 1e4), v(100, 1e4)),
        lambda pt: (lambda u, r: (
            f"Use a ferramenta de corrente com {u:g} V e {r:g} Ω e responda o valor ou o status retornado." if pt else
            f"Run the current tool with {u:g} V and {r:g} Ω and reply with the value or the returned status.",
            {}, [call("resistor_current", voltage_v=u, resistance_ohm=r)], "INVALID_ARGUMENT"))(v(1, 30), -v(1, 1000)),
    ]
    categories = ["selection"] * 4 + ["arguments"] * 2 + ["results"] * 3 + ["sequence"] * 5 + ["results", "sequence"] + ["permissions"] * 3 + ["arguments"]
    for variant in range(3):
        for index, pattern in enumerate(patterns):
            built = pattern((index + variant) % 2 == 0)
            prompt, fixture, calls, final = built[:4]
            allowed = built[4] if len(built) > 4 else ALL
            if isinstance(final, float):
                final = float(f"{final:.6g}")
            cases.append((categories[index], prompt, allowed, fixture, calls, final))
    return cases


AGENT = agent_cases()

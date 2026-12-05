"""Original, paired image fixtures for electronics vision regression."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SIZE = (448, 336)

CASES = {
    "schematic": {
        "question": "What component connects OUT to GND in the schematic?",
        "options": ["Resistor", "Capacitor", "Diode"],
        "answers": ["A", "B"],
    },
    "pcb": {
        "question": "How many gold-plated through-hole pads appear along the top of the board?",
        "options": ["Two", "Three", "Four"],
        "answers": ["B", "C"],
    },
    "component": {
        "question": "What package is depicted by the image?",
        "options": ["Dual in-line package with 8 pins", "TO-220 with 3 pins", "Axial resistor"],
        "answers": ["A", "B"],
    },
    "datasheet_graph": {
        "question": "What is the marked typical output current at VIN = 3 V?",
        "options": ["10 mA", "20 mA", "30 mA"],
        "answers": ["A", "C"],
    },
}


def label(draw, point, text, size=20, fill="#152435", anchor="mm"):
    font = ImageFont.load_default(size=size)
    draw.text(point, text, font=font, fill=fill, anchor=anchor)


def schematic(draw, variant):
    y = 109
    draw.line([(45, y), (107, y)], fill="#17643a", width=3)
    draw.rectangle((107, y-9, 165, y+9), outline="#172333", width=3)
    draw.line([(165, y), (392, y)], fill="#17643a", width=3)
    draw.line([(278, y), (278, 173)], fill="#17643a", width=3)
    draw.ellipse((273, y-5, 283, y+5), fill="#17643a")
    if variant == 0:
        draw.rectangle((267, 173, 289, 228), outline="#172333", width=3)
        label(draw, (325, 200), "R2")
    else:
        draw.line((260, 173, 296, 173), fill="#172333", width=4)
        draw.line((260, 187, 296, 187), fill="#172333", width=4)
        draw.line((278, 187, 278, 228), fill="#17643a", width=3)
        label(draw, (322, 179), "C1")
    draw.line((278, 228, 278, 262), fill="#17643a", width=3)
    for i, width in enumerate((38, 26, 14)):
        draw.line((278-width/2, 262+7*i, 278+width/2, 262+7*i), fill="#172333", width=3)
    label(draw, (278, 305), "GND")
    label(draw, (59, 80), "IN")
    label(draw, (134, 76), "R1")
    label(draw, (381, 80), "OUT")


def pcb(draw, variant):
    draw.rounded_rectangle((35, 40, 413, 296), radius=16, fill="#17664c", outline="#0e4535", width=3)
    xs = [118, 188, 258, 328][:3 + variant]
    for x in xs:
        draw.line((x, 103, x, 151, x-10, 164, x-10, 187), fill="#90ad48", width=6)
        draw.ellipse((x-17, 86, x+17, 120), fill="#e8be64", outline="#f7df9f", width=2)
        draw.ellipse((x-7, 96, x+7, 110), fill="#0d2423")
    draw.rounded_rectangle((150, 178, 291, 243), radius=7, fill="#24292b")
    for x in range(165, 281, 22):
        draw.rectangle((x-4, 165, x+4, 181), fill="#bcbbad")
        draw.rectangle((x-4, 240, x+4, 256), fill="#bcbbad")
    label(draw, (222, 210), "U1", fill="#dce5e3")


def component(draw, variant):
    if variant == 0:
        for x in range(145, 306, 52):
            draw.rectangle((x-9, 78, x+9, 258), fill="#a1aab0", outline="#788690", width=2)
        draw.rounded_rectangle((111, 110, 338, 227), radius=11, fill="#262d32")
        draw.ellipse((125, 123, 139, 137), fill="#74828a")
    else:
        for x in (180, 225, 270):
            draw.rectangle((x-9, 190, x+9, 282), fill="#a1aab0", outline="#788690", width=2)
        draw.rounded_rectangle((154, 48, 296, 221), radius=8, fill="#aaaeb0")
        draw.ellipse((211, 63, 239, 91), fill="#f8f9fb")
        draw.rounded_rectangle((147, 111, 303, 224), radius=6, fill="#262d32")


def datasheet_graph(draw, variant):
    label(draw, (224, 22), "Typical output current", 21)
    label(draw, (224, 310), "VIN (V)")
    label(draw, (37, 48), "mA", 17)
    x_axis, base = 80, 261
    for tick in range(5):
        y = base - 49*tick
        draw.line((x_axis, y, 405, y), fill="#cbd7df", width=1)
        label(draw, (56, y), str(tick*10), 17)
        x = x_axis + tick*80
        label(draw, (x, 283), str(tick), 17)
    draw.line([(80, 62), (80, base), (407, base)], fill="#263542", width=2)
    values = (2, 5, 7, 10, 12) if variant == 0 else (7, 12, 21, 30, 37)
    points = [(80+i*80, base-4.9*v) for i, v in enumerate(values)]
    draw.line(points, fill="#0069aa", width=4)
    x, y = points[3]
    draw.line((x, y, x, base), fill="#be2829", width=2)
    draw.line((80, y, x, y), fill="#be2829", width=2)
    draw.ellipse((x-6, y-6, x+6, y+6), fill="#be2829")


DRAW = {"schematic": schematic, "pcb": pcb, "component": component, "datasheet_graph": datasheet_graph}


def render(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for kind, spec in CASES.items():
        for variant, answer in enumerate(spec["answers"]):
            identifier = f"{kind}-{variant+1}"
            name = f"{identifier}.png"
            img = Image.new("RGB", SIZE, "#f8f9fb")
            DRAW[kind](ImageDraw.Draw(img), variant)
            img.save(directory / name)
            records.append({
                "id": identifier, "version": 1, "split": "regression", "category": kind,
                "language": "en", "prompt": spec["question"], "reference": answer, "options": spec["options"],
                "media": [{"path": name, "mime_type": "image/png", "width": SIZE[0], "height": SIZE[1],
                           "provenance": "Synthetic fixture authored for Electronics AI", "license": "Internal use"}],
                "review": "verified",
            })
    return records

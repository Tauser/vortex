import io
import json
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

from electronics_ai.knowledge import analyze, catalog, extract, pdf, poppler
from electronics_ai.knowledge.fetch import Client, Disallowed
from electronics_ai.knowledge import pipeline


def build_pdf(pages, info_title="Test Note"):
    """Minimal PDF: one Type1-like font with a ToUnicode CMap mapping 0x01 to Ω and Flate content."""
    objects = []

    def add(body):
        objects.append(body)
        return len(objects)

    cmap = (b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap 1 begincodespacerange <00> <FF> "
            b"endcodespacerange 1 beginbfchar <01> <03A9> endbfchar 1 beginbfrange <20> <7E> <0020> endbfrange "
            b"endcmap end end")
    tu = add(b"<< /Length %d >>\nstream\n" % len(cmap) + cmap + b"\nendstream")
    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 32 /LastChar 126 /ToUnicode %d 0 R >>" % tu)
    kids = []
    pages_id = len(objects) + 2 * len(pages) + 1
    for lines in pages:
        content = b"BT /F1 10 Tf 72 720 Td 14 TL\n"
        for line in lines:
            if isinstance(line, tuple):  # table row: cells at fixed x positions
                y = None
                content += b"ET BT /F1 10 Tf\n"
                for x, cell in line[1]:
                    content += b"1 0 0 1 %d %d Tm (%s) Tj\n" % (x, line[0], cell)
                continue
            content += b"(" + line + b") Tj T*\n"
        content += b"ET"
        data = zlib.compress(content)
        stream = add(b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(data) + data + b"\nendstream")
        kids.append(add(b"<< /Type /Page /Parent %d 0 R /Contents %d 0 R /Resources << /Font << /F1 %d 0 R >> >> "
                        b"/MediaBox [0 0 612 792] >>" % (pages_id, stream, font)))
    assert add(b"<< /Type /Pages /Kids [%s] /Count %d >>" % (b" ".join(b"%d 0 R" % k for k in kids), len(kids))) == pages_id
    root = add(b"<< /Type /Catalog /Pages %d 0 R >>" % pages_id)
    info = add(b"<< /Title (%s) >>" % info_title.encode())
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % i + body + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    for off in offsets:
        out.write(b"%010d 00000 n \n" % off)
    out.write(b"trailer\n<< /Size %d /Root %d 0 R /Info %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, root, info, xref))
    return out.getvalue()


PAGE1 = [b"SLVA999A - Buck converter layout guide", b"1 Introduction",
         b"The inductor ripple current sets the output capacitor. The duty cycle of a buck converter is computed below.",
         b"D = VOUT / (VIN x \x01) (1)", b"Figure 1-1. Typical Application Circuit",
         (560, [(72, b"Parameter"), (250, b"Min"), (400, b"Max")]),
         (546, [(72, b"VIN"), (250, b"4.5"), (400, b"17")]),
         (532, [(72, b"IOUT"), (250, b"0"), (400, b"3")])]
PAGE2 = [b"2 Layout"] + [b"Place the input capacitor close to the switch node and keep the ground plane solid."] * 4 + [
         b"Other reproduction and display of these resources is prohibited."]


class PdfTests(unittest.TestCase):
    def test_text_pages_tables_formulas_figures(self):
        result = extract.extract_pdf(build_pdf([PAGE1, PAGE2]))
        self.assertEqual(result["page_count"], 2)
        page1 = result["pages"][0]["text"]
        self.assertIn("Buck converter layout guide", page1)
        self.assertIn("Ω", page1)  # ToUnicode mapping of a non-ASCII code
        self.assertEqual([f["label"] for f in result["figures"]], ["Figure 1-1"])
        self.assertEqual(result["figures"][0]["kind"], "schematic")
        self.assertTrue(any(f["numbered"] and f["page"] == 1 for f in result["formulas"]))
        self.assertEqual(result["tables"][0]["rows"][1], ["VIN", "4.5", "17"])
        self.assertIn("ground plane", result["pages"][1]["text"])
        ident = extract.identify(result, "https://www.ti.com/lit/pdf/slva999")
        self.assertEqual((ident["doc_number"], ident["revision"]), ("SLVA999", "A"))

    def test_rejects_non_pdf_and_survives_garbage(self):
        with self.assertRaises(pdf.PDFError):
            pdf.Document(b"<html></html>")
        broken = build_pdf([PAGE1])[:-200]  # truncated trailer: objects are still found by scanning
        self.assertIn("Introduction", extract.extract_pdf(broken)["pages"][0]["text"])

    def test_crypto_primitives(self):
        self.assertEqual(pdf.aes_decrypt_block(bytes.fromhex("69c4e0d86a7b0430d8cdb78070b4c55a"),
                                               pdf.aes_expand(bytes(range(16)))).hex(), "00112233445566778899aabbccddeeff")
        self.assertEqual(pdf.rc4(b"Key", b"Plaintext").hex(), "bbf316e8d940af0ad3")
        self.assertEqual(pdf.lzw(bytes.fromhex("800B6050220C0C8501")), b"-----A---B")
        self.assertEqual(pdf.a85(b"87cURD]i,\"Ebo80~>"), b"Hello World!")

    def test_cmap_ranges(self):
        mapping, lengths = pdf.parse_cmap(b"1 begincodespacerange <0000> <FFFF> endcodespacerange "
                                          b"1 beginbfrange <0010> <0012> <0041> endbfrange "
                                          b"1 beginbfrange <0020> <0021> [<03BC> <2126>] endbfrange")
        self.assertEqual((mapping[b"\x00\x11"], mapping[b"\x00\x20"], mapping[b"\x00\x21"]), ("B", "μ", "\u2126"))
        self.assertEqual(lengths, [2])


@unittest.skipUnless(poppler.available(), "portable poppler not installed in .cache/poppler")
class PopplerTests(unittest.TestCase):
    def test_backend_matches_pure_python_essentials(self):
        data = build_pdf([PAGE1, PAGE2])
        result = extract.extract(data, "application/pdf")
        self.assertTrue(result["backend"].startswith("pdftotext"))
        self.assertIn("Ω", result["pages"][0]["text"])
        self.assertEqual([f["label"] for f in result["figures"]], ["Figure 1-1"])
        self.assertEqual(result["tables"][0]["rows"][1], ["VIN", "4.5", "17"])
        self.assertIn("ground plane", result["pages"][1]["text"])

    @unittest.skipUnless(poppler.ocr_available(), "portable tesseract not installed")
    def test_scanned_page_is_read_by_ocr(self):
        import zlib
        text = build_pdf([[b"Ohm's law: the voltage across a resistor equals current times resistance."] * 4])
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "t.pdf"
            src.write_bytes(text)
            poppler.run("pdftoppm", "-r", 150, "-gray", "-singlefile", src, Path(tmp) / "p")
            pgm = (Path(tmp) / "p.pgm").read_bytes()
        header, rest = pgm.split(b"\n", 1)[0], pgm.split(b"\n", 3)  # P5 / width height / 255 / pixels
        width, height = map(int, rest[1].split())
        image = zlib.compress(rest[3])
        objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] /Resources << /XObject << /Im 4 0 R >> >> "
                b"/Contents 5 0 R >>" % (width * 72 // 150, height * 72 // 150),
                b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceGray /BitsPerComponent 8 "
                b"/Filter /FlateDecode /Length %d >>\nstream\n" % (width, height, len(image)) + image + b"\nendstream"]
        draw = b"q %d 0 0 %d 0 0 cm /Im Do Q" % (width * 72 // 150, height * 72 // 150)
        objs.append(b"<< /Length %d >>\nstream\n" % len(draw) + draw + b"\nendstream")
        out, offsets = b"%PDF-1.4\n", []
        for i, body in enumerate(objs, 1):
            offsets.append(len(out))
            out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
        xref = len(out)
        out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % o for o in offsets)
        out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
        self.assertEqual(header, b"P5")
        result = extract.extract(out, "application/pdf")
        self.assertEqual(result["ocr"]["pages"], 1)
        self.assertIn("resistance", result["pages"][0]["text"].lower())
        self.assertGreater(result["pages"][0]["ocr_confidence"], 60)

    def test_restructuredtext_sections_math_tables_figures(self):
        rst = """GPIO
====

Overview
--------

The output current is limited: :math:`I_{OH} = 40 mA`.

.. math::

   V_{OUT} = V_{DD} - I R

| Pin | Function |
| --- | --- |
| IO0 | Strapping |

.. figure:: ../_static/gpio.png

   GPIO matrix block diagram

Power
-----

Use a 10 uF capacitor near VDD.
""".encode()
        result = extract.extract(rst, "text/x-rst")
        self.assertEqual(result["info"]["Title"], "GPIO")
        self.assertEqual([p["text"].split("\n")[0] for p in result["pages"]], ["Overview", "Power"])
        self.assertIn("V_{OUT} = V_{DD} - I R", [f["text"] for f in result["formulas"]])
        self.assertEqual(result["tables"][0]["rows"][1], ["IO0", "Strapping"])
        self.assertEqual(result["figures"][0]["caption"], "GPIO matrix block diagram")

    def test_subscripts_and_stacked_equations(self):
        words = [(0, 0, 10, 10, "V"), (10.2, 3, 16, 10, "IN"), (20, 0, 30, 10, "=")]
        self.assertEqual(extract.join_words(words), "V_IN =")
        lines = [[(0, 0, 90, 10, "Duty: D =")], [(40, 0, 60, 10, "V_OUT")], [(40, 0, 60, 10, "V_IN")],
                 [(200, 0, 215, 10, "(1)")]]
        found = extract.block_formulas([lines], 2)
        self.assertEqual(found[0]["text"], "Duty: D = ⏎ V_OUT ⏎ V_IN ⏎ (1)")

    def test_page_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "a.pdf"
            pdf_path.write_bytes(build_pdf([PAGE1]))
            png = poppler.render_page(pdf_path, 1, Path(tmp) / "p1.png", dpi=40)
            self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


class IdentifyTests(unittest.TestCase):
    def doc(self, text, title=""):
        return {"pages": [{"text": text}], "info": {"Title": title}}

    def test_revision_and_year_heuristics(self):
        ident = extract.identify(self.doc("Semiconductor and IC Package Thermal Metrics\nSPRA953D - December 2003 - "
                                          "Revised April 2024\nThis note explains versions of the metric.\n"
                                          "Copyright © 2026 Texas Instruments"))
        self.assertEqual((ident["doc_number"], ident["revision"], ident["year"]), ("SPRA953", "D", 2024))
        ident = extract.identify(self.doc("Datasheet Version 5.3\nseveral versions exist\nCopyright © 2026 X\n2023-10"))
        self.assertEqual((ident["revision"], ident["year"]), ("5.3", 2023))
        self.assertIsNone(extract.identify(self.doc("This chapter covers versions and revisions."))["revision"])

    def test_document_number_choice_is_deterministic(self):
        doc = self.doc("AN-1037 is referenced here. See also AN-1037 and AN-1022.")
        self.assertEqual(extract.identify(doc, "https://x.test/pdf/an-1022.pdf")["doc_number"], "AN-1022")
        self.assertEqual(extract.identify(self.doc("AN-1149 and SNVA021C"))["doc_number"], "AN-1149")

    def test_languages(self):
        self.assertEqual(analyze.language("Новое в системе проектирования печатных плат и схем " * 10), "ru")
        self.assertEqual(analyze.language("le circuit et la tension de sortie est dans les pour une " * 5), "fr")


class HtmlTests(unittest.TestCase):
    def test_html_structure(self):
        page = (b"<html><head><title>Eeschema</title><script>x=1</script></head><body><nav>menu</nav>"
                b"<h1>Schematic Editor</h1><p>Place symbols and wires.</p><table><tr><th>Key</th><th>Action</th></tr>"
                b"<tr><td>W</td><td>Wire</td></tr></table><figure><img src='a.png' alt='ERC dialog'>"
                b"<figcaption>Example schematic of a regulator</figcaption></figure>"
                b"<p>This documentation is licensed under the Creative Commons Attribution License.</p></body></html>")
        result = extract.extract(page, "text/html; charset=utf-8")
        self.assertEqual(result["info"]["Title"], "Eeschema")
        self.assertNotIn("menu", result["pages"][0]["text"])
        self.assertEqual(result["tables"][0]["rows"], [["Key", "Action"], ["W", "Wire"]])
        self.assertIn("schematic", [f.get("kind") for f in result["figures"]])
        self.assertEqual(result["outline"][0]["title"], "Schematic Editor")


class PolicyTests(unittest.TestCase):
    VENDOR = {"id": "v", "license": {"spdx": None, "verified": False}}
    OPEN = {"id": "o", "license": {"spdx": "CC-BY-4.0", "verified": True}, "permissions": {"sft": "review"}}

    def test_nothing_is_assumed_for_vendor_documents(self):
        perms = catalog.source_permissions(self.VENDOR, {"decisions": []})
        self.assertTrue(all(level != "allowed" for level, _ in perms.values()))
        self.assertEqual(perms["redistribute"][0], "denied")

    def test_open_license_catalog_restriction_and_human_decision(self):
        perms = catalog.source_permissions(self.OPEN, {"decisions": []})
        self.assertEqual((perms["rag"][0], perms["cpt"][0], perms["sft"][0]), ("allowed", "allowed", "review"))
        human = {"decisions": [{"source": "v", "purpose": "rag", "level": "allowed", "decided_by": "owner",
                                "rationale": "internal reference use", "version": "B"}]}
        self.assertEqual(catalog.source_permissions(self.VENDOR, human, "B")["rag"][0], "allowed")
        self.assertEqual(catalog.source_permissions(self.VENDOR, human, "C")["rag"][0], "review")  # other revision

    def test_cc_by_1_grants_training_but_sa_and_nc_do_not(self):
        for spdx, cpt in (("CC-BY-1.0", "allowed"), ("CC-BY-SA-4.0", "review"), ("CC-BY-NC-SA-4.0", "review")):
            source = {"id": "o", "license": {"spdx": spdx, "verified": True}}
            self.assertEqual(catalog.source_permissions(source, {"decisions": []})["cpt"][0], cpt, spdx)

    def test_personal_profile_unlocks_copyleft_but_never_express_prohibitions(self):
        source = {"id": "w", "license": {"spdx": "CC-BY-SA-4.0", "verified": True}}
        personal = {"decisions": [], "use_profile": "personal-noncommercial"}
        self.assertEqual(catalog.source_permissions(source, {"decisions": []})["cpt"][0], "review")
        perms = catalog.source_permissions(source, personal)
        self.assertEqual((perms["cpt"][0], perms["redistribute"][0]), ("allowed", "review"))
        denied = {**personal, "decisions": [{"source": "w", "purpose": "cpt", "level": "denied", "decided_by": "o",
                                             "rationale": "terms forbid AI training"}]}
        self.assertEqual(catalog.source_permissions(source, denied)["cpt"][0], "denied")
        out, _ = catalog.document_permissions(perms, "x\nAll rights reserved.", profile="personal-noncommercial")
        self.assertEqual(out["cpt"][0], "review")  # an in-document notice still restricts

    def test_document_notices_only_restrict(self):
        perms = catalog.source_permissions(self.OPEN, {"decisions": []})
        out, findings = catalog.document_permissions(perms, "x\nOther reproduction and display of these resources is prohibited.")
        self.assertEqual(out["cpt"][0], "review")
        self.assertEqual(out["rag"][0], "allowed")
        vendor = catalog.source_permissions(self.VENDOR, {"decisions": []})
        upgraded, _ = catalog.document_permissions(vendor, "text", "CC-BY-4.0", trust_metadata=True)
        self.assertEqual(upgraded["cpt"][0], "allowed")
        ignored, _ = catalog.document_permissions(vendor, "text", "CC-BY-4.0", trust_metadata=False)
        self.assertEqual(ignored["cpt"][0], "review")

    def test_trademark_carve_out_is_not_a_content_restriction(self):
        perms = catalog.source_permissions(self.OPEN, {"decisions": []})
        text = ("The OpenStax name, OpenStax logo, OpenStax book covers and Rice University logo are not subject to "
                "the license and may not be reproduced without the prior and express written consent of Rice University.")
        out, findings = catalog.document_permissions(perms, text)
        self.assertEqual(out["cpt"][0], "allowed")
        self.assertIn("carve_out", findings[0])

    def test_confidential_marking_is_not_triggered_by_watermark_tables(self):
        perms = catalog.source_permissions(self.OPEN, {"decisions": []})
        _, findings = catalog.document_permissions(perms, "Status | Watermark\nDraft | Confidential (excluding v0.5)")
        self.assertEqual(findings, [])
        out, _ = catalog.document_permissions(perms, "NXP Company Confidential")
        self.assertEqual(out["rag"][0], "review")

    def test_catalog_file_is_valid(self):
        data, human, digest = catalog.load()
        self.assertGreaterEqual(len(data["sources"]), 15)
        self.assertEqual(len(digest), 64)

    def test_routing(self):
        good = {"passed": True, "flags": []}
        allowed = {p: ("allowed", "x") for p in catalog.PURPOSES}
        self.assertEqual(pipeline.decide(good, allowed, None, None, True)[0], ["rag", "cpt", "sft", "multimodal"])
        self.assertEqual(pipeline.decide(good, allowed, None, "newer", False)[0], ["rag", "sft"])
        self.assertEqual(pipeline.decide({"passed": False, "flags": ["needs-ocr"]}, allowed, None, None, False)[0], ["quarantine"])
        review = {**allowed, "store": ("review", "x")}
        self.assertEqual(pipeline.decide(good, review, None, None, False), (["quarantine"], ["license:store=review"]))
        self.assertEqual(pipeline.decide(good, allowed, "other", None, False), ([], ["duplicate"]))


class AnalyzeTests(unittest.TestCase):
    def test_simhash_near_duplicates(self):
        base = " ".join(f"word{i}" for i in range(2000))
        near = base.replace("word1000 ", "changed ")
        far = " ".join(f"other{i}" for i in range(2000))
        self.assertLessEqual(analyze.hamming(analyze.simhash(base), analyze.simhash(near)), 3)
        self.assertGreater(analyze.hamming(analyze.simhash(base), analyze.simhash(far)), 10)
        self.assertEqual(len(analyze.bands(analyze.simhash(base))), 4)

    def test_language_and_domain(self):
        self.assertEqual(analyze.language("the converter and the inductor of the circuit is in the loop " * 5), "en")
        self.assertEqual(analyze.language("o conversor e a tensão de saída do circuito para que não haja " * 5), "pt")
        self.assertEqual(analyze.domains("buck converter duty cycle inductor switching frequency")[0], "power")


class FakeResponse:
    def __init__(self, status, body=b"", headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}
        self.text = body.decode("latin-1")

    def iter_content(self, n):
        for i in range(0, len(self._body), n):
            yield self._body[i:i + n]

    def close(self):
        pass


class FakeSession:
    def __init__(self, routes):
        self.routes, self.headers, self.calls = routes, {}, []

    def get(self, url, headers=None, **kwargs):
        self.calls.append((url, headers or {}))
        route = self.routes.get(url)
        if callable(route):
            return route(headers or {})
        return route or FakeResponse(404)


class FetchTests(unittest.TestCase):
    def client(self, routes):
        return Client(min_interval=0, session=FakeSession(routes), sleep=lambda s: None)

    def test_robots_rules_and_redirects(self):
        routes = {"https://a.test/robots.txt": FakeResponse(200, b"User-agent: *\nDisallow: /private\n"),
                  "https://a.test/doc.pdf": FakeResponse(200, b"%PDF-1.4 x", {"Content-Type": "application/pdf"}),
                  "https://a.test/go": FakeResponse(302, headers={"Location": "/private/x.pdf"}),
                  "https://b.test/robots.txt": FakeResponse(403)}
        client = self.client(routes)
        self.assertEqual(client.get("https://a.test/doc.pdf")["body"], b"%PDF-1.4 x")
        with self.assertRaises(Disallowed):
            client.get("https://a.test/private/y.pdf")
        with self.assertRaises(Disallowed):
            client.get("https://a.test/go")  # redirect target is checked against robots.txt
        with self.assertRaises(Disallowed):
            client.get("https://b.test/x.pdf")  # 403 on robots.txt means disallow all
        client.rfc9309_hosts.add("s3.test")
        client.session.routes.update({"https://s3.test/robots.txt": FakeResponse(403),
                                      "https://s3.test/book.pdf": FakeResponse(200, b"%PDF", {"Content-Type": "application/pdf"})})
        self.assertEqual(client.get("https://s3.test/book.pdf")["status"], 200)  # explicit per-host RFC 9309 reading

    def test_sitemap_with_and_without_namespace_and_hash_sampling(self):
        from electronics_ai.knowledge import discover
        plain = b"<urlset>" + b"".join(b"<url><loc>https://t.test/lit/pdf/slva%03d</loc></url>" % i for i in range(50)) + b"</urlset>"
        spaced = (b'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>https://t.test/lit/pdf/sloa001</loc>'
                  b"</url><url><loc>https://t.test/other</loc></url></urlset>")
        routes = {"https://t.test/a.xml": FakeResponse(200, plain, {"Content-Type": "application/xml"}),
                  "https://t.test/b.xml": FakeResponse(200, spaced, {"Content-Type": "application/xml"})}
        source = {"id": "t", "adapter": {"type": "sitemap", "sitemaps": ["https://t.test/a.xml", "https://t.test/b.xml"],
                                         "include": r"/lit/pdf/", "sample": "hash", "max_candidates": 10}}
        urls = lambda: [i["url"] for i in discover.discover(source, self.client(routes), lambda e: None)]
        first = urls()
        self.assertEqual(len(first), 10)
        self.assertNotEqual(first, sorted(first))  # hash sample, not the first N alphabetically
        self.assertEqual(first, urls())  # deterministic
        source["adapter"]["max_candidates"] = 100
        self.assertEqual(len(urls()), 51)  # un-namespaced (TI) and namespaced sitemaps both parsed

    def test_openalex_fetches_only_reviewed_hosts_and_catalogs_the_rest(self):
        from electronics_ai.knowledge import discover
        works = {"meta": {"next_cursor": None}, "results": [
            {"id": "W1", "doi": "https://doi.org/10.1/a", "title": "Buck converter", "locations": [
                {"is_oa": True, "pdf_url": "https://blocked.test/a.pdf", "license": "cc-by"},
                {"is_oa": True, "pdf_url": "https://arxiv.test/pdf/1", "license": "cc-by"}]},
            {"id": "W2", "doi": "https://doi.org/10.1/b", "title": "LDO", "locations": [
                {"is_oa": True, "pdf_url": "https://arxiv.test/pdf/2", "license": "cc-by-nc"}],
             "best_oa_location": {"license": "cc-by-nc", "pdf_url": "https://arxiv.test/pdf/2"}},
            {"id": "W3", "doi": None, "title": "EMC", "locations": [
                {"is_oa": True, "pdf_url": "https://other.test/c.pdf", "license": "cc-by"}]}]}
        api = "https://api.test/works"
        routes = {f"{api}?filter=primary_topic.id:T1,is_oa:true&sort=cited_by_count:desc&per-page=200&select=id,doi,title,"
                  "publication_year,type,language,primary_topic,locations,best_oa_location,cited_by_count&page=1":
                  FakeResponse(200, json.dumps(works).encode(), {"Content-Type": "application/json"})}
        source = {"id": "oa", "adapter": {"type": "openalex", "api": api, "topics": ["T1"],
                                          "fetch_hosts": {"arxiv.test": {"metadata_authoritative": True}}}}
        items = list(discover.discover(source, self.client(routes), lambda e: None))
        self.assertEqual([(i["url"], i.get("status", "pending")) for i in items],
                         [("https://arxiv.test/pdf/1", "pending"), ("https://doi.org/10.1/b", "reference"), ("W3", "reference")])
        self.assertTrue(items[0]["meta"]["metadata_authoritative"])

    def test_openalex_without_base_pass_requests_only_filtered_passes(self):
        from electronics_ai.knowledge import discover
        works = {"results": [{"id": "W9", "doi": None, "title": "Gate driver", "locations": [
            {"is_oa": True, "pdf_url": "https://zenodo.test/9.pdf", "license": "cc-by"}]}]}
        api = "https://api.test/works"
        select = "id,doi,title,publication_year,type,language,primary_topic,locations,best_oa_location,cited_by_count"
        prefix = f"{api}?filter=primary_topic.id:T1,is_oa:true,locations.source.id:S9&sort=cited_by_count:desc&per-page=200&select={select}"
        routes = {f"{prefix}&page=1": FakeResponse(200, json.dumps(works).encode(), {"Content-Type": "application/json"}),
                  f"{prefix}&page=2": FakeResponse(200, b'{"results": []}', {"Content-Type": "application/json"})}
        source = {"id": "oa", "adapter": {"type": "openalex", "api": api, "topics": ["T1"], "base": False,
                                          "passes": [{"filter": "locations.source.id:S9", "per_topic": 5}],
                                          "fetch_hosts": {"zenodo.test": {}}}}
        events = []
        items = list(discover.discover(source, self.client(routes), events.append))
        self.assertEqual([i["url"] for i in items], ["https://zenodo.test/9.pdf"])
        self.assertFalse([e for e in events if e.get("event") == "discover-error"])
        # a body cut mid-transfer (truncated JSON) is requested again instead of aborting the source
        served = []
        good = json.dumps(works).encode()
        routes[f"{prefix}&page=1"] = lambda h: (served.append(1), FakeResponse(
            200, good[:40] if len(served) == 1 else good, {"Content-Type": "application/json"}))[1]
        events = []
        items = list(discover.discover(source, self.client(routes), events.append))
        self.assertEqual(([i["url"] for i in items], len(served)), (["https://zenodo.test/9.pdf"], 2))
        self.assertTrue(any(e.get("event") == "discover-truncated" for e in events))

    def test_reference_promoted_to_candidate_is_counted_once(self):
        from electronics_ai.knowledge.store import Store
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            with store.db:
                store.db.execute("INSERT INTO urls(url,source,meta,discovered,status) VALUES (?,?,?,?,?)",
                                 ("https://doi.org/10.1/x", "oa", json.dumps({"openalex": "W1"}), 0, "reference"))
                store.db.execute("INSERT INTO urls(url,source,meta,discovered,status) VALUES (?,?,?,?,?)",
                                 ("https://doi.org/10.1/y", "oa", json.dumps({"openalex": "W2"}), 0, "reference"))
            items = [{"url": "https://mdpi.test/x.pdf", "meta": {"openalex": "W1"}}]
            with mock.patch("electronics_ai.knowledge.discover.discover", lambda s, c, l: iter(items)):
                pipeline.stage_discover(store, [{"id": "oa2"}], None)
            rows = store.db.execute("SELECT url,status FROM urls ORDER BY url").fetchall()
            self.assertEqual([tuple(r) for r in rows], [("https://doi.org/10.1/y", "reference"),
                                                        ("https://mdpi.test/x.pdf", "pending")])

    def test_arxiv_match_finds_authorized_copy_of_blocked_article(self):
        from electronics_ai.knowledge import discover
        from electronics_ai.knowledge.store import Store
        self.assertEqual(discover.arxiv_license("http://creativecommons.org/licenses/by-nc-nd/4.0/"), "cc-by-nc-nd")
        self.assertEqual(discover.arxiv_license(None), "arxiv-nonexclusive")
        self.assertEqual(discover.arxiv_license("http://arxiv.org/licenses/nonexclusive-distrib/1.0/"), "arxiv-nonexclusive")
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            refs = [("https://doi.org/10.1/a", {"openalex": "W1", "doi": "https://doi.org/10.1/a", "title": "Buck Converter Design",
                                                "oa_url": "https://ieeexplore.ieee.org/a.pdf"}),
                    ("https://doi.org/10.1/b", {"openalex": "W2", "doi": "https://doi.org/10.1/b", "title": "LDO Noise",
                                                "oa_url": "https://ieeexplore.ieee.org/b.pdf"}),
                    ("https://doi.org/10.1/c", {"openalex": "W3", "doi": "https://doi.org/10.1/c", "title": "Other host",
                                                "oa_url": "https://www.mdpi.com/c.pdf"})]
            with store.db:
                for url, meta in refs:
                    store.db.execute("INSERT INTO urls(url,source,meta,discovered,status) VALUES (?,?,?,?,?)",
                                     (url, "oa", json.dumps(meta), 0, "reference"))
            calls = []

            class Stub:
                workdir = Path(tmp)

                def post_json(self, url, payload):
                    calls.append(payload["ids"])
                    return {"status": 200, "body": json.dumps([{"externalIds": {"ArXiv": "2001.00001"}},
                                                                {"externalIds": {"ArXiv": "2001.00002"}}]).encode()}

                def get(self, url):
                    title = "Buck converter design" if "2001.00001" in url else "Something unrelated entirely"
                    lic = "<license>http://creativecommons.org/licenses/by/4.0/</license>" if "2001.00001" in url else ""
                    return {"status": 200, "body": f"<title>{title}</title>{lic}".encode()}

            source = {"id": "am", "adapter": {"type": "arxiv_match", "lookup": "https://s2.test/batch", "oai": "https://oai.test/oai",
                                              "hosts": ["ieeexplore.ieee.org"]}}
            events = []
            items = list(discover.discover(source, Stub(), events.append))
            self.assertEqual(calls, [["DOI:10.1/a", "DOI:10.1/b"]])  # MDPI reference is not looked up
            self.assertEqual([i["url"] for i in items], ["https://arxiv.org/pdf/2001.00001"])  # title mismatch dropped
            self.assertEqual((items[0]["meta"]["license"], items[0]["meta"]["openalex"]), ("cc-by", "W1"))
            self.assertTrue(items[0]["meta"]["metadata_authoritative"])
            self.assertTrue(any(e.get("event") == "arxiv-title-mismatch" for e in events))
        levels = catalog.license_levels("arXiv-nonexclusive-1.0")
        self.assertEqual((levels["rag"], levels["cpt"], levels["redistribute"]), ("allowed", "review", "denied"))
        self.assertEqual(catalog.license_levels("arXiv-nonexclusive-1.0", "personal-noncommercial")["cpt"], "allowed")

    def test_owner_override_lifts_everything_but_keeps_evidence_and_redistribution(self):
        perms = {"store": ("allowed", "decision:x"), "rag": ("denied", "decision:owner"), "cpt": ("review", "x+notice:TI"),
                 "sft": ("denied", "decision:nxp-ai-clause"), "multimodal": ("review", "default:not-assumed"),
                 "redistribute": ("denied", "decision:x")}
        self.assertEqual(catalog.apply_owner_override(perms, {"decisions": []}), perms)
        human = {"owner_override": {"purposes": ["store", "rag", "cpt", "sft", "multimodal"], "date": "2026-12-14"}}
        out = catalog.apply_owner_override(perms, human)
        self.assertEqual({p: v[0] for p, v in out.items()},
                         {"store": "allowed", "rag": "allowed", "cpt": "allowed", "sft": "allowed", "multimodal": "allowed",
                          "redistribute": "denied"})
        self.assertEqual(out["store"], perms["store"])  # already allowed: basis untouched
        self.assertEqual(out["sft"][1], "owner-override:2026-12-14(was denied:decision:nxp-ai-clause)")

    def test_local_files_only_inside_allowed_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "inbox"
            (root / "ti").mkdir(parents=True)
            (root / "ti" / "slva001.pdf").write_bytes(b"%PDF-1.4 x")
            (Path(tmp) / "secret.txt").write_text("no")
            client = self.client({})
            client.local_roots = [root]
            got = client.get(f"file://{root}/ti/slva001.pdf")
            self.assertEqual((got["status"], got["headers"]["Content-Type"]), (200, "application/pdf"))
            with self.assertRaises(Disallowed):
                client.get(f"file://{root}/../secret.txt")

    def test_conditional_get_size_cap_and_types(self):
        routes = {"https://c.test/robots.txt": FakeResponse(404),
                  "https://c.test/a.pdf": lambda h: FakeResponse(304) if h.get("If-None-Match") == "e1" else
                  FakeResponse(200, b"%PDF", {"ETag": "e1", "Content-Type": "application/pdf"}),
                  "https://c.test/big.pdf": FakeResponse(200, b"x" * 5000, {"Content-Type": "application/pdf"}),
                  "https://c.test/a.exe": FakeResponse(200, b"MZ", {"Content-Type": "application/x-msdownload"})}
        client = self.client(routes)
        self.assertTrue(client.get("https://c.test/a.pdf", etag="e1")["not_modified"])
        self.assertEqual(client.get("https://c.test/big.pdf", max_bytes=1000)["status"], 413)
        self.assertEqual(client.get("https://c.test/a.exe")["status"], 415)


class PipelineTests(unittest.TestCase):
    def test_end_to_end_offline(self):
        note = build_pdf([PAGE1, PAGE2])
        open_doc = build_pdf([[b"Ohm's law and Kirchhoff current law for circuit analysis."] * 6 +
                              [b"Licensed under the Creative Commons Attribution License."]] * 3, "Open Notes")
        routes = {"https://v.test/robots.txt": FakeResponse(200, b"User-agent: *\nCrawl-delay: 0\n"),
                  "https://v.test/an1.pdf": FakeResponse(200, note, {"Content-Type": "application/pdf"}),
                  "https://v.test/an1-copy.pdf": FakeResponse(200, note, {"Content-Type": "application/pdf"}),
                  "https://v.test/gone.pdf": FakeResponse(404),
                  "https://o.test/robots.txt": FakeResponse(200, b"User-agent: *\nDisallow: /blocked\n"),
                  "https://o.test/notes.pdf": FakeResponse(200, open_doc, {"Content-Type": "application/pdf"}),
                  "https://o.test/blocked/x.pdf": FakeResponse(200, open_doc)}
        sources = {"version": 1, "sources": [
            {"id": "vendor", "publisher": "V", "homepage": "https://v.test", "kinds": ["application_note"],
             "adapter": {"type": "seeds", "seeds": ["https://v.test/an1.pdf", "https://v.test/an1-copy.pdf",
                                                    "https://v.test/gone.pdf"]},
             "license": {"spdx": None, "verified": False}, "terms": {"url": "https://v.test/terms"}},
            {"id": "open", "publisher": "O", "homepage": "https://o.test", "kinds": ["course_material"],
             "adapter": {"type": "seeds", "seeds": ["https://o.test/notes.pdf", "https://o.test/blocked/x.pdf"]},
             "license": {"spdx": "CC-BY-4.0", "verified": True, "verify_pattern": "Creative Commons"},
             "terms": {"url": "https://o.test/license"}}]}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "sources.json").write_text(json.dumps(sources))
            (tmp / "decisions.json").write_text(json.dumps({"decisions": []}))
            session = FakeSession(routes)
            argv = [str(tmp / "run"), "run", "--limit", "10", "--workers", "1", "--min-interval", "0",
                    "--catalog", str(tmp / "sources.json"), "--decisions", str(tmp / "decisions.json")]
            with mock.patch("electronics_ai.knowledge.fetch.requests.Session", return_value=session):
                pipeline.main(argv)
                report = json.loads((tmp / "run" / "report.json").read_text())
                self.assertEqual(report["url_status"], {"fetched": 2, "duplicate-content": 1, "rejected": 1,
                                                        "disallowed": 1})
                self.assertEqual(report["collections"], {"quarantine": 1, "rag": 1, "cpt": 1, "sft": 1})
                rag = (tmp / "run" / "collections" / "rag" / "chunks-00000.jsonl").read_text().splitlines()
                chunk = json.loads(rag[0])
                self.assertEqual((chunk["source"], chunk["pages"][0]), ("open", 1))
                quarantined = json.loads((tmp / "run" / "collections" / "quarantine" / "documents-00000.jsonl").read_text())
                self.assertIn("vendor notice restricts use to designing with the vendor's products",
                              [n.get("restriction") for n in quarantined["findings"]["notices"]])
                self.assertEqual(quarantined["permissions"]["rag"]["level"], "review")
                calls = len(session.calls)
                pipeline.main(argv)  # resumable: a second run fetches nothing again
                self.assertEqual(len(session.calls), calls)
                # a new license decision re-routes documents that were already exported
                (tmp / "decisions.json").write_text(json.dumps({"decisions": [
                    {"source": "open", "purpose": "cpt", "level": "denied", "decided_by": "owner", "rationale": "test"}]}))
                for stage in ("route", "export", "report"):
                    pipeline.main([argv[0], stage] + argv[2:])
                report = json.loads((tmp / "run" / "report.json").read_text())
                self.assertEqual(report["collections"], {"quarantine": 1, "rag": 1, "sft": 1})


if __name__ == "__main__":
    unittest.main()

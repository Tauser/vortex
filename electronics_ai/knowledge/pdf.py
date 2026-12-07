"""Dependency-free PDF reader for the VORTEX Knowledge Pipeline.

Pure Python (stdlib only): object scanning with incremental-update precedence, object
streams, Flate/LZW/ASCII85/ASCIIHex/RunLength filters with PNG predictors, the standard
security handler with an empty user password (RC4 and AES-128/256), simple and composite
fonts with ToUnicode CMaps, and a text-state interpreter that keeps glyph positions so
that lines, columns and tables can be rebuilt. Form XObjects are followed; image XObjects
are counted with their placed size so figures and schematics can be located per page.

Downloaded PDFs are untrusted: nothing is executed, sizes and recursion are bounded, and
any malformed object degrades to an empty value instead of raising.
"""

from __future__ import annotations

import hashlib
import re
import struct
import zlib

MAX_STREAM = 64 << 20
MAX_DEPTH = 12


class PDFError(ValueError):
    pass


class Name(str):
    pass


class Ref(tuple):
    def __new__(cls, num, gen):
        return tuple.__new__(cls, (num, gen))


class Op(str):
    pass


class Stream:
    __slots__ = ("attrs", "raw", "ref", "_data", "_members")

    def __init__(self, attrs, raw, ref=None):
        self.attrs, self.raw, self.ref = attrs, raw, ref
        self._data, self._members = b"", None


TOKEN = re.compile(rb"""
  (?P<ws>(?:[\x00\t\n\x0c\r ]+|%[^\r\n]*)+)
| (?P<dopen><<) | (?P<dclose>>>)
| (?P<hex><[0-9A-Fa-f\x00\t\n\x0c\r ]*>)
| (?P<lit>\()
| (?P<aopen>\[) | (?P<aclose>\])
| (?P<name>/[^\x00\t\n\x0c\r ()<>\[\]{}/%]*)
| (?P<num>[+-]?(?:\d+\.?\d*|\.\d+)(?![^\x00\t\n\x0c\r ()<>\[\]{}/%]))
| (?P<brace>[{}])
| (?P<kw>[^\x00\t\n\x0c\r ()<>\[\]{}/%]+)
| (?P<bad>.)
""", re.X | re.S)
NAME_ESC = re.compile(rb"#([0-9A-Fa-f]{2})")
ESC = {ord("n"): b"\n", ord("r"): b"\r", ord("t"): b"\t", ord("b"): b"\b", ord("f"): b"\f",
       ord("("): b"(", ord(")"): b")", ord("\\"): b"\\"}


def literal(data, pos):
    """Parse a literal string starting after '('; returns (bytes, new position)."""
    out, depth, i, n = bytearray(), 1, pos, len(data)
    while i < n:
        c = data[i]
        if c == 0x5C:  # backslash
            i += 1
            if i >= n:
                break
            c = data[i]
            if c in ESC:
                out += ESC[c]
            elif 0x30 <= c <= 0x37:
                j = i
                while j < min(i + 3, n) and 0x30 <= data[j] <= 0x37:
                    j += 1
                out.append(int(data[i:j], 8) & 0xFF)
                i = j - 1
            elif c == 0x0D:
                if i + 1 < n and data[i + 1] == 0x0A:
                    i += 1
            elif c != 0x0A:
                out.append(c)
        elif c == 0x28:
            depth += 1
            out.append(c)
        elif c == 0x29:
            depth -= 1
            if depth == 0:
                return bytes(out), i + 1
            out.append(c)
        else:
            out.append(c)
        i += 1
    return bytes(out), n


def number(text):
    return float(text) if b"." in text else int(text)


class Parser:
    """Recursive-descent parser over a bytes buffer."""

    def __init__(self, data, refs=True):
        self.data, self.refs = data, refs

    def token(self, pos):
        m = TOKEN.match(self.data, pos)
        while m and m.lastgroup == "ws":
            pos = m.end()
            m = TOKEN.match(self.data, pos)
        if not m:
            return None, None, pos
        kind, end = m.lastgroup, m.end()
        if kind == "lit":
            value, end = literal(self.data, end)
            return "str", value, end
        if kind == "hex":
            digits = re.sub(rb"[^0-9A-Fa-f]", b"", m.group()[1:-1])
            if len(digits) % 2:
                digits += b"0"
            return "str", bytes.fromhex(digits.decode()), end
        if kind == "name":
            raw = NAME_ESC.sub(lambda g: bytes([int(g.group(1), 16)]), m.group()[1:])
            return "name", Name(raw.decode("latin-1")), end
        if kind == "num":
            return "num", number(m.group()), end
        return kind, m.group(), end

    def value(self, pos, depth=0):
        if depth > 64:
            raise PDFError("nesting too deep")
        kind, tok, pos = self.token(pos)
        if kind is None:
            raise PDFError("unexpected end")
        if kind == "num":
            if self.refs and isinstance(tok, int):
                k2, t2, p2 = self.token(pos)
                if k2 == "num" and isinstance(t2, int):
                    k3, t3, p3 = self.token(p2)
                    if k3 == "kw" and t3 == b"R":
                        return Ref(tok, t2), p3
            return tok, pos
        if kind in ("str", "name"):
            return tok, pos
        if kind == "aopen":
            items = []
            while True:
                k, t, p = self.token(pos)
                if k is None:
                    raise PDFError("unterminated array")
                if k == "aclose":
                    return items, p
                item, pos = self.value(pos, depth + 1)
                items.append(item)
        if kind == "dopen":
            out = {}
            while True:
                k, t, p = self.token(pos)
                if k is None:
                    raise PDFError("unterminated dictionary")
                if k == "dclose":
                    return out, p
                if k != "name":
                    pos = p  # tolerate junk keys
                    continue
                item, pos = self.value(p, depth + 1)
                out[t] = item
        if kind == "kw":
            if tok == b"true":
                return True, pos
            if tok == b"false":
                return False, pos
            if tok == b"null":
                return None, pos
            return Op(tok.decode("latin-1")), pos
        return None, pos


# ---------------------------------------------------------------- filters

def png_unpredict(data, columns, colors=1, bpc=8):
    bpp = max(1, colors * bpc // 8)
    row = (columns * colors * bpc + 7) // 8
    out, prev = bytearray(), bytearray(row)
    for i in range(0, len(data), row + 1):
        ftype, line = data[i], bytearray(data[i + 1:i + 1 + row])
        line += bytes(row - len(line))
        for j in range(row):
            left = line[j - bpp] if j >= bpp else 0
            up, ul = prev[j], prev[j - bpp] if j >= bpp else 0
            if ftype == 1:
                line[j] = (line[j] + left) & 0xFF
            elif ftype == 2:
                line[j] = (line[j] + up) & 0xFF
            elif ftype == 3:
                line[j] = (line[j] + ((left + up) >> 1)) & 0xFF
            elif ftype == 4:
                p = left + up - ul
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - ul)
                line[j] = (line[j] + (left if pa <= pb and pa <= pc else up if pb <= pc else ul)) & 0xFF
        out += line
        prev = line
    return bytes(out)


def flate(data):
    try:
        return zlib.decompress(data)
    except zlib.error:
        d = zlib.decompressobj()
        try:
            return d.decompress(data, MAX_STREAM)
        except zlib.error:
            return b""


def lzw(data):
    out, table, bits, buf, nbits, prev = bytearray(), [bytes([i]) for i in range(256)] + [b"", b""], 9, 0, 0, None
    for byte in data:
        buf, nbits = (buf << 8) | byte, nbits + 8
        while nbits >= bits:
            nbits -= bits
            code = (buf >> nbits) & ((1 << bits) - 1)
            if code == 256:
                table, bits, prev = table[:258], 9, None
                continue
            if code == 257:
                return bytes(out)
            if code < len(table):
                entry = table[code]
                if prev is not None:
                    table.append(prev + entry[:1])
            elif prev is not None:
                entry = prev + prev[:1]
                table.append(entry)
            else:
                return bytes(out)
            out += entry
            prev = entry
            if len(table) + 1 >= (1 << bits) and bits < 12:
                bits += 1
    return bytes(out)


def a85(data):
    data = re.sub(rb"\s", b"", data)
    if data.startswith(b"<~"):
        data = data[2:]
    data = data.split(b"~>")[0]
    out, group = bytearray(), []
    for c in data:
        if c == ord("z") and not group:
            out += b"\0\0\0\0"
            continue
        group.append(c - 33)
        if len(group) == 5:
            value = 0
            for g in group:
                value = value * 85 + g
            out += struct.pack(">I", value & 0xFFFFFFFF)
            group = []
    if group:
        n = len(group)
        group += [84] * (5 - n)
        value = 0
        for g in group:
            value = value * 85 + g
        out += struct.pack(">I", value & 0xFFFFFFFF)[:n - 1]
    return bytes(out)


def runlength(data):
    out, i = bytearray(), 0
    while i < len(data):
        n = data[i]
        if n == 128:
            break
        if n < 128:
            out += data[i + 1:i + 2 + n]
            i += n + 2
        else:
            out += data[i + 1:i + 2] * (257 - n)
            i += 2
    return bytes(out)


IMAGE_FILTERS = {"DCTDecode", "JPXDecode", "CCITTFaxDecode", "JBIG2Decode", "DCT", "CCF"}


# ---------------------------------------------------------------- encryption

def rc4(key, data):
    s, j = list(range(256)), 0
    for i in range(256):
        j = (j + s[i] + key[i % len(key)]) & 0xFF
        s[i], s[j] = s[j], s[i]
    out, i, j = bytearray(len(data)), 0, 0
    for k, byte in enumerate(data):
        i = (i + 1) & 0xFF
        j = (j + s[i]) & 0xFF
        s[i], s[j] = s[j], s[i]
        out[k] = byte ^ s[(s[i] + s[j]) & 0xFF]
    return bytes(out)


def _aes_tables():
    sbox, p, q = [0] * 256, 1, 1
    while True:
        p = p ^ ((p << 1) & 0xFF) ^ (0x1B if p & 0x80 else 0)
        q ^= q << 1
        q ^= q << 2
        q ^= q << 4
        q &= 0xFF
        if q & 0x80:
            q ^= 0x09
        x = q ^ ((q << 1) | (q >> 7)) & 0xFF ^ ((q << 2) | (q >> 6)) & 0xFF ^ ((q << 3) | (q >> 5)) & 0xFF ^ ((q << 4) | (q >> 4)) & 0xFF
        sbox[p] = (x ^ 0x63) & 0xFF
        if p == 1:
            break
    sbox[0] = 0x63
    inv = [0] * 256
    for i, v in enumerate(sbox):
        inv[v] = i
    return sbox, inv


SBOX, INV_SBOX = _aes_tables()


def _xt(a):
    return ((a << 1) ^ 0x1B) & 0xFF if a & 0x80 else a << 1


def _mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a, b = _xt(a), b >> 1
    return r


MUL = {k: [_mul(i, k) for i in range(256)] for k in (9, 11, 13, 14)}


def aes_expand(key):
    nk = len(key) // 4
    rounds = nk + 6
    w = [list(key[4 * i:4 * i + 4]) for i in range(nk)]
    rcon = 1
    for i in range(nk, 4 * (rounds + 1)):
        t = list(w[i - 1])
        if i % nk == 0:
            t = [SBOX[b] for b in t[1:] + t[:1]]
            t[0] ^= rcon
            rcon = _xt(rcon)
        elif nk > 6 and i % nk == 4:
            t = [SBOX[b] for b in t]
        w.append([a ^ b for a, b in zip(w[i - nk], t)])
    return [sum(w[4 * r:4 * r + 4], []) for r in range(rounds + 1)]


def aes_decrypt_block(block, keys):
    s = [a ^ b for a, b in zip(block, keys[-1])]
    for rnd in range(len(keys) - 2, -1, -1):
        # inverse shift rows (column-major state)
        t = [0] * 16
        for c in range(4):
            for r in range(4):
                t[4 * ((c + r) % 4) + r] = s[4 * c + r]
        s = [INV_SBOX[b] for b in t]
        s = [a ^ b for a, b in zip(s, keys[rnd])]
        if rnd:
            out = []
            for c in range(4):
                a0, a1, a2, a3 = s[4 * c:4 * c + 4]
                out += [MUL[14][a0] ^ MUL[11][a1] ^ MUL[13][a2] ^ MUL[9][a3],
                        MUL[9][a0] ^ MUL[14][a1] ^ MUL[11][a2] ^ MUL[13][a3],
                        MUL[13][a0] ^ MUL[9][a1] ^ MUL[14][a2] ^ MUL[11][a3],
                        MUL[11][a0] ^ MUL[13][a1] ^ MUL[9][a2] ^ MUL[14][a3]]
            s = out
    return bytes(s)


def aes_cbc_decrypt(key, data):
    if len(data) < 32 or len(data) % 16:
        return b""
    keys, iv, out = aes_expand(key), data[:16], bytearray()
    for i in range(16, len(data), 16):
        block = data[i:i + 16]
        out += bytes(a ^ b for a, b in zip(aes_decrypt_block(block, keys), iv))
        iv = block
    pad = out[-1] if out else 0
    return bytes(out[:-pad]) if 1 <= pad <= 16 else bytes(out)


PAD = bytes.fromhex("28BF4E5E4E758A4164004E56FFFA01082E2E00B6D0683E802F0CA9FE6453697A")


class Security:
    """Standard security handler, empty user password only."""

    def __init__(self, enc, file_id):
        self.v, self.r = enc.get("V", 0), enc.get("R", 2)
        self.method = "RC4"
        if self.v in (4, 5):
            cf = enc.get("CF", {}).get(enc.get("StmF", "Identity"), {}) if isinstance(enc.get("CF"), dict) else {}
            self.method = {"AESV2": "AESV2", "AESV3": "AESV3", "V2": "RC4"}.get(cf.get("CFM"), "RC4") \
                if enc.get("StmF", "Identity") != "Identity" else "Identity"
        if self.r >= 5:
            u = enc.get("U", b"")
            ue = enc.get("UE", b"")
            if hashlib.sha256(u[32:40]).digest() != u[:32] and self.r == 5:
                raise PDFError("user password required")
            ik = hashlib.sha256(u[40:48]).digest() if self.r == 5 else self._r6(b"", u[40:48], b"")
            if self.r == 6 and self._r6(b"", u[32:40], b"") != u[:32]:
                raise PDFError("user password required")
            self.key = aes_cbc_decrypt(ik, bytes(16) + ue + bytes([16] * 16))[:32] if ue else b""
            if len(self.key) != 32:
                raise PDFError("cannot derive AES-256 key")
            return
        length = enc.get("Length", 40) // 8 if self.v >= 2 else 5
        h = hashlib.md5(PAD + enc.get("O", b"")[:32] + struct.pack("<i", enc.get("P", 0)) + (file_id or b""))
        if self.r >= 4 and enc.get("EncryptMetadata", True) is False:
            h.update(b"\xff\xff\xff\xff")
        key = h.digest()
        if self.r >= 3:
            for _ in range(50):
                key = hashlib.md5(key[:length]).digest()
        self.key = key[:length]
        if self.r == 2:
            ok = rc4(self.key, PAD) == enc.get("U", b"")[:32]
        else:
            check = rc4(self.key, hashlib.md5(PAD + (file_id or b"")).digest())
            for i in range(1, 20):
                check = rc4(bytes(b ^ i for b in self.key), check)
            ok = check == enc.get("U", b"")[:16]
        if not ok:
            raise PDFError("user password required")

    def _r6(self, password, salt, udata):
        k = hashlib.sha256(password + salt + udata).digest()
        i = 0
        while True:
            k1 = (password + k + udata) * 64
            e = self._aes_cbc_encrypt_noiv(k[:16], k[16:32], k1)
            digest = (hashlib.sha256, hashlib.sha384, hashlib.sha512)[sum(e[:16]) % 3]
            k = digest(e).digest()
            i += 1
            if i >= 64 and e[-1] <= i - 32:
                return k[:32]

    @staticmethod
    def _aes_cbc_encrypt_noiv(key, iv, data):
        raise PDFError("AES-256 revision 6 is not supported")

    def decrypt(self, data, ref):
        if self.method == "Identity" or ref is None:
            return data
        if self.method == "AESV3":
            return aes_cbc_decrypt(self.key, data)
        salt = b"sAlT" if self.method == "AESV2" else b""
        key = hashlib.md5(self.key + struct.pack("<i", ref[0])[:3] + struct.pack("<i", ref[1])[:2] + salt).digest()
        key = key[:min(16, len(self.key) + 5)]
        return aes_cbc_decrypt(key, data) if self.method == "AESV2" else rc4(key, data)


# ---------------------------------------------------------------- document

OBJ = re.compile(rb"(?<![0-9])(\d{1,10})\s+(\d{1,5})\s+obj\b")


class Document:
    def __init__(self, data: bytes):
        if not data.lstrip()[:5].startswith(b"%PDF"):
            raise PDFError("not a PDF")
        self.data = data
        self.offsets = {}
        for m in OBJ.finditer(data):
            self.offsets[(int(m.group(1)), int(m.group(2)))] = m.end()
        self.cache, self.objstm = {}, {}
        self.trailer = self._trailer()
        self.security = None
        self.encrypted = "Encrypt" in self.trailer
        self._index_object_streams()
        if self.encrypted:
            enc = self.resolve(self.trailer["Encrypt"])
            ids = self.trailer.get("ID") or [b""]
            self.security = Security(enc if isinstance(enc, dict) else {}, ids[0] if ids else b"")
            self.cache.clear()
            self._encrypt_ref = self.trailer["Encrypt"] if isinstance(self.trailer["Encrypt"], Ref) else None

    # raw object access -------------------------------------------------
    def _parse_at(self, ref, pos):
        parser = Parser(self.data)
        try:
            value, end = parser.value(pos)
        except (PDFError, RecursionError, ValueError, IndexError):
            return None
        if isinstance(value, dict):
            m = re.compile(rb"\s*stream\r?\n?").match(self.data, end)
            if m:
                start = m.end()
                length = value.get("Length")
                if isinstance(length, Ref):
                    length = self._length(length)
                stop = None
                if isinstance(length, int) and 0 <= length <= MAX_STREAM:
                    tail = self.data[start + length:start + length + 32]
                    if re.match(rb"\s*endstream", tail):
                        stop = start + length
                if stop is None:
                    found = self.data.find(b"endstream", start)
                    stop = found if found >= 0 else len(self.data)
                    while stop > start and self.data[stop - 1] in b"\r\n":
                        stop -= 1
                return Stream(value, self.data[start:stop], ref)
        return value

    def _length(self, ref):
        pos = self.offsets.get(tuple(ref))
        if pos is None:
            return None
        try:
            value, _ = Parser(self.data).value(pos)
        except PDFError:
            return None
        return value if isinstance(value, int) else None

    def _trailer(self):
        trailer = {}
        for m in re.finditer(rb"trailer\s*<<", self.data):
            try:
                value, _ = Parser(self.data).value(m.end() - 2)
                if isinstance(value, dict):
                    trailer.update(value)
            except PDFError:
                continue
        for ref, pos in self.offsets.items():
            head = self.data[pos:pos + 400]
            if b"/XRef" in head:
                value = self._parse_at(ref, pos)
                if isinstance(value, Stream) and value.attrs.get("Type") == "XRef":
                    for key in ("Root", "Info", "Encrypt", "ID"):
                        if key in value.attrs:
                            trailer[key] = value.attrs[key]
        return trailer

    def _index_object_streams(self):
        for ref, pos in sorted(self.offsets.items(), key=lambda kv: kv[1]):
            head = self.data[pos:pos + 300]
            if b"ObjStm" not in head:
                continue
            stream = self._parse_at(ref, pos)
            if not isinstance(stream, Stream) or stream.attrs.get("Type") != "ObjStm":
                continue
            self.objstm[ref] = stream

    def _objstm_lookup(self, num):
        for sref, stream in self.objstm.items():
            members = stream._members
            if members is None:
                members = {}
                try:
                    data = self.decode(stream)
                    first, n = stream.attrs.get("First", 0), stream.attrs.get("N", 0)
                    header = Parser(data[:first], refs=False)
                    pos, nums = 0, []
                    for _ in range(2 * n):
                        kind, tok, pos = header.token(pos)
                        if kind != "num":
                            break
                        nums.append(tok)
                    for i in range(0, len(nums) - 1, 2):
                        members[nums[i]] = first + nums[i + 1]
                    stream._data = data
                except (PDFError, ValueError):
                    stream._data = b""
                stream._members = members
            if num in members:
                try:
                    return Parser(stream._data).value(members[num])[0]
                except (PDFError, RecursionError):
                    return None
        return None

    def resolve(self, value, depth=0):
        while isinstance(value, Ref) and depth < 32:
            key = tuple(value)
            if key not in self.cache:
                self.cache[key] = None
                pos = self.offsets.get(key)
                obj = self._parse_at(value, pos) if pos is not None else self._objstm_lookup(value[0])
                if obj is None and pos is None:
                    obj = self._objstm_lookup(value[0])
                if self.security and pos is not None and not isinstance(obj, Stream):
                    obj = self._decrypt_strings(obj, value)
                self.cache[key] = obj
            value, depth = self.cache[key], depth + 1
        return value

    def _decrypt_strings(self, obj, ref):
        if isinstance(obj, bytes):
            return self.security.decrypt(obj, ref)
        if isinstance(obj, list):
            return [self._decrypt_strings(v, ref) for v in obj]
        if isinstance(obj, dict):
            return {k: self._decrypt_strings(v, ref) for k, v in obj.items()}
        return obj

    def decode(self, stream: Stream, keep_images=False):
        data = stream.raw
        if self.security and stream.ref is not None and stream.attrs.get("Type") != "XRef":
            data = self.security.decrypt(data, stream.ref)
        filters = self.resolve(stream.attrs.get("Filter"))
        params = self.resolve(stream.attrs.get("DecodeParms"))
        filters = filters if isinstance(filters, list) else [filters] if filters else []
        params = params if isinstance(params, list) else [params] * len(filters)
        for f, p in zip(filters, params + [None] * (len(filters) - len(params))):
            f = self.resolve(f)
            p = self.resolve(p) if p else {}
            if f in ("FlateDecode", "Fl"):
                data = flate(data)
            elif f in ("LZWDecode", "LZW"):
                data = lzw(data)
            elif f in ("ASCII85Decode", "A85"):
                data = a85(data)
            elif f in ("ASCIIHexDecode", "AHx"):
                digits = re.sub(rb"[^0-9A-Fa-f]", b"", data.split(b">")[0])
                data = bytes.fromhex((digits + b"0" * (len(digits) % 2)).decode())
            elif f in ("RunLengthDecode", "RL"):
                data = runlength(data)
            elif f in IMAGE_FILTERS:
                return data if keep_images else b""
            else:
                return b""
            if isinstance(p, dict) and p.get("Predictor", 1) >= 10:
                data = png_unpredict(data, p.get("Columns", 1), p.get("Colors", 1), p.get("BitsPerComponent", 8))
            if len(data) > MAX_STREAM:
                raise PDFError("stream too large")
        return data

    # structure -----------------------------------------------------------
    def catalog(self):
        root = self.resolve(self.trailer.get("Root"))
        if isinstance(root, dict):
            return root
        for ref in self.offsets:
            obj = self.resolve(Ref(*ref))
            if isinstance(obj, dict) and obj.get("Type") == "Catalog":
                return obj
        raise PDFError("no catalog")

    def pages(self):
        out, seen = [], set()

        def walk(node, inherited, depth):
            if depth > 64:
                return
            key = tuple(node) if isinstance(node, Ref) else None
            if key in seen:
                return
            if key:
                seen.add(key)
            obj = self.resolve(node)
            if not isinstance(obj, dict):
                return
            attrs = {**inherited}
            for k in ("Resources", "MediaBox", "CropBox", "Rotate"):
                if k in obj:
                    attrs[k] = obj[k]
            kids = self.resolve(obj.get("Kids"))
            if obj.get("Type") == "Pages" or (isinstance(kids, list) and obj.get("Type") != "Page"):
                for kid in kids or []:
                    walk(kid, attrs, depth + 1)
            else:
                out.append({**obj, **{k: v for k, v in attrs.items() if k not in obj}})

        walk(self.catalog().get("Pages"), {}, 0)
        return out

    def info(self):
        info = self.resolve(self.trailer.get("Info"))
        out = {}
        if isinstance(info, dict):
            for key in ("Title", "Author", "Subject", "Keywords", "Creator", "Producer", "CreationDate", "ModDate"):
                value = self.resolve(info.get(key))
                if isinstance(value, bytes):
                    out[key] = text_string(value)
        return out

    def outline(self, limit=400):
        """Bookmarks with the page index they point to (section titles of manuals and books)."""
        cat = self.catalog()
        root = self.resolve(cat.get("Outlines"))
        pages = {}
        for i, page in enumerate(self._page_refs()):
            pages[page] = i
        out, stack, seen = [], [], set()
        node = self.resolve(root.get("First")) if isinstance(root, dict) else None
        ref = root.get("First") if isinstance(root, dict) else None
        depth = 0
        while isinstance(node, dict) and len(out) < limit:
            key = tuple(ref) if isinstance(ref, Ref) else id(node)
            if key in seen:
                break
            seen.add(key)
            title = self.resolve(node.get("Title"))
            dest = self.resolve(node.get("Dest"))
            if dest is None and isinstance(self.resolve(node.get("A")), dict):
                dest = self.resolve(self.resolve(node["A"]).get("D"))
            if isinstance(dest, (bytes, str)):
                dest = self._named_dest(dest)
            page = pages.get(tuple(dest[0])) if isinstance(dest, list) and dest and isinstance(dest[0], Ref) else None
            if isinstance(title, bytes):
                out.append({"title": text_string(title)[:200], "level": depth, "page": None if page is None else page + 1})
            if node.get("First") is not None:
                stack.append((node, ref, depth))
                ref, node, depth = node["First"], self.resolve(node["First"]), depth + 1
                continue
            while node is not None and node.get("Next") is None and stack:
                node, ref, depth = stack.pop()
            if node is None or node.get("Next") is None:
                break
            ref, node = node["Next"], self.resolve(node["Next"])
        return out

    def _named_dest(self, name):
        cat = self.catalog()
        dests = self.resolve(cat.get("Dests"))
        key = name.decode("latin-1") if isinstance(name, bytes) else name
        if isinstance(dests, dict) and key in dests:
            d = self.resolve(dests[key])
            return self.resolve(d.get("D")) if isinstance(d, dict) else d
        names = self.resolve(self.resolve(cat.get("Names") or {}).get("Dests")) if isinstance(self.resolve(cat.get("Names")), dict) else None
        stack, steps = [names], 0
        target = name if isinstance(name, bytes) else name.encode("latin-1")
        while stack and steps < 5000:
            steps += 1
            node = self.resolve(stack.pop())
            if not isinstance(node, dict):
                continue
            pairs = self.resolve(node.get("Names")) or []
            for i in range(0, len(pairs) - 1, 2):
                if self.resolve(pairs[i]) == target:
                    d = self.resolve(pairs[i + 1])
                    return self.resolve(d.get("D")) if isinstance(d, dict) else d
            stack.extend(self.resolve(node.get("Kids")) or [])
        return None

    def _page_refs(self):
        out, seen = [], set()

        def walk(ref, depth):
            if depth > 64 or not isinstance(ref, Ref) or tuple(ref) in seen:
                return
            seen.add(tuple(ref))
            obj = self.resolve(ref)
            if not isinstance(obj, dict):
                return
            kids = self.resolve(obj.get("Kids"))
            if isinstance(kids, list) and obj.get("Type") != "Page":
                for kid in kids:
                    walk(kid, depth + 1)
            else:
                out.append(tuple(ref))

        walk(self.catalog().get("Pages"), 0)
        return out


def text_string(value: bytes):
    if value.startswith(b"\xfe\xff"):
        return value[2:].decode("utf-16-be", errors="replace")
    if value.startswith(b"\xef\xbb\xbf"):
        return value[3:].decode("utf-8", errors="replace")
    return value.decode("latin-1", errors="replace")


# ---------------------------------------------------------------- fonts

GLYPHS = {
    "space": " ", "exclam": "!", "quotedbl": '"', "numbersign": "#", "dollar": "$", "percent": "%", "ampersand": "&",
    "quotesingle": "'", "quoteright": "’", "quoteleft": "‘", "parenleft": "(", "parenright": ")", "asterisk": "*",
    "plus": "+", "comma": ",", "hyphen": "-", "minus": "−", "period": ".", "slash": "/", "colon": ":", "semicolon": ";",
    "less": "<", "equal": "=", "greater": ">", "question": "?", "at": "@", "bracketleft": "[", "backslash": "\\",
    "bracketright": "]", "asciicircum": "^", "underscore": "_", "grave": "`", "braceleft": "{", "bar": "|",
    "braceright": "}", "asciitilde": "~", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "bullet": "•", "endash": "–", "emdash": "—",
    "quotedblleft": "“", "quotedblright": "”", "degree": "°", "plusminus": "±", "multiply": "×", "divide": "÷",
    "mu": "µ", "micro": "µ", "Omega": "Ω", "ohm": "Ω", "Delta": "Δ", "alpha": "α", "beta": "β", "gamma": "γ",
    "delta": "δ", "epsilon": "ε", "theta": "θ", "lambda": "λ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ",
    "phi": "φ", "omega": "ω", "Sigma": "Σ", "Phi": "Φ", "Theta": "Θ", "Pi": "Π", "lessequal": "≤", "greaterequal": "≥",
    "notequal": "≠", "approxequal": "≈", "infinity": "∞", "radical": "√", "partialdiff": "∂", "integral": "∫",
    "summation": "∑", "arrowright": "→", "arrowleft": "←", "periodcentered": "·", "registered": "®",
    "copyright": "©", "trademark": "™", "fi": "fi", "fl": "fl", "ff": "ff", "ffi": "ffi", "ffl": "ffl",
    "ellipsis": "…", "dagger": "†", "section": "§", "paragraph": "¶", "twosuperior": "²", "threesuperior": "³",
    "onehalf": "½", "onequarter": "¼", "nbspace": " ", "eacute": "é", "aacute": "á", "ccedilla": "ç", "atilde": "ã",
    "otilde": "õ", "ocircumflex": "ô", "ecircumflex": "ê", "iacute": "í", "oacute": "ó", "uacute": "ú", "udieresis": "ü",
}
SYMBOL = {0x61: "α", 0x62: "β", 0x63: "χ", 0x64: "δ", 0x65: "ε", 0x66: "φ", 0x67: "γ", 0x68: "η", 0x69: "ι",
          0x6B: "κ", 0x6C: "λ", 0x6D: "μ", 0x6E: "ν", 0x70: "π", 0x71: "θ", 0x72: "ρ", 0x73: "σ", 0x74: "τ",
          0x75: "υ", 0x77: "ω", 0x78: "ξ", 0x79: "ψ", 0x7A: "ζ", 0x44: "Δ", 0x46: "Φ", 0x47: "Γ", 0x4C: "Λ",
          0x50: "Π", 0x51: "Θ", 0x53: "Σ", 0x57: "Ω", 0x59: "Ψ", 0xB1: "±", 0xA3: "≤", 0xB3: "≥", 0xB9: "≠",
          0xBB: "≈", 0xA5: "∞", 0xD6: "√", 0xB6: "∂", 0xF2: "∫", 0xE5: "∑", 0xAE: "→", 0xB4: "×", 0xB8: "÷",
          0xB0: "°", 0xD7: "·", 0x2D: "−"}


def glyph_char(name):
    if name in GLYPHS:
        return GLYPHS[name]
    base = name.split(".")[0].split("_")[0]
    if base in GLYPHS:
        return GLYPHS[base]
    if len(base) == 1:
        return base
    m = re.fullmatch(r"uni([0-9A-Fa-f]{4})+", base)
    if m:
        return "".join(chr(int(base[i:i + 4], 16)) for i in range(3, len(base), 4))
    m = re.fullmatch(r"u([0-9A-Fa-f]{4,6})", base)
    if m:
        return chr(int(m.group(1), 16))
    return None


def parse_cmap(data: bytes):
    """ToUnicode CMap → ({code bytes: str}, sorted code lengths)."""
    mapping, lengths = {}, set()
    parser = Parser(data, refs=False)

    def hexes(block):
        items, pos = [], 0
        sub = Parser(block, refs=False)
        while True:
            try:
                value, pos = sub.value(pos)
            except PDFError:
                return items
            items.append(value)

    def uni(b):
        if not isinstance(b, bytes):
            return ""
        try:
            return b.decode("utf-16-be")
        except UnicodeDecodeError:
            return b.decode("latin-1")

    for m in re.finditer(rb"begincodespacerange(.*?)endcodespacerange", data, re.S):
        for item in hexes(m.group(1)):
            if isinstance(item, bytes):
                lengths.add(len(item))
    for m in re.finditer(rb"beginbfchar(.*?)endbfchar", data, re.S):
        items = hexes(m.group(1))
        for src, dst in zip(items[::2], items[1::2]):
            if isinstance(src, bytes):
                mapping[src] = uni(dst)
                lengths.add(len(src))
    for m in re.finditer(rb"beginbfrange(.*?)endbfrange", data, re.S):
        items = hexes(m.group(1))
        for i in range(0, len(items) - 2, 3):
            lo, hi, dst = items[i:i + 3]
            if not isinstance(lo, bytes) or not isinstance(hi, bytes) or len(lo) != len(hi):
                continue
            a, b, width = int.from_bytes(lo, "big"), int.from_bytes(hi, "big"), len(lo)
            if b - a > 65535:
                continue
            lengths.add(width)
            for k, code in enumerate(range(a, b + 1)):
                key = code.to_bytes(width, "big")
                if isinstance(dst, list):
                    if k < len(dst):
                        mapping[key] = uni(dst[k])
                elif isinstance(dst, bytes) and dst:
                    base = int.from_bytes(dst, "big") + k
                    try:
                        mapping[key] = base.to_bytes(len(dst), "big").decode("utf-16-be")
                    except (UnicodeDecodeError, OverflowError):
                        pass
    del parser
    return mapping, sorted(lengths) or [1]


class Font:
    def __init__(self, doc: Document, obj):
        obj = doc.resolve(obj)
        obj = obj if isinstance(obj, dict) else {}
        self.subtype = obj.get("Subtype")
        self.base = str(doc.resolve(obj.get("BaseFont")) or "")
        self.composite = self.subtype == "Type0"
        self.symbolic = "Symbol" in self.base
        self.cmap, self.lengths = {}, [2] if self.composite else [1]
        tu = doc.resolve(obj.get("ToUnicode"))
        if isinstance(tu, Stream):
            try:
                self.cmap, lengths = parse_cmap(doc.decode(tu))
                if self.composite or lengths != [1]:
                    self.lengths = lengths
            except (PDFError, ValueError, RecursionError):
                self.cmap = {}
        self.encoding = {}
        enc = doc.resolve(obj.get("Encoding"))
        if isinstance(enc, dict):
            code = 0
            for item in doc.resolve(enc.get("Differences")) or []:
                if isinstance(item, int):
                    code = item
                elif isinstance(item, str):
                    char = glyph_char(item)
                    if char is not None:
                        self.encoding[code] = char
                    code += 1
        self.base_encoding = "mac_roman" if (enc == "MacRomanEncoding" or isinstance(enc, dict) and
                                             enc.get("BaseEncoding") == "MacRomanEncoding") else "cp1252"
        self.widths, self.default_width = {}, 500.0
        if self.composite:
            desc = doc.resolve((doc.resolve(obj.get("DescendantFonts")) or [None])[0])
            if isinstance(desc, dict):
                self.default_width = float(doc.resolve(desc.get("DW")) or 1000)
                w = doc.resolve(desc.get("W")) or []
                i = 0
                while i < len(w) - 1:
                    first = doc.resolve(w[i])
                    nxt = doc.resolve(w[i + 1])
                    if isinstance(nxt, list):
                        for k, val in enumerate(nxt):
                            val = doc.resolve(val)
                            if isinstance(val, (int, float)):
                                self.widths[first + k] = float(val)
                        i += 2
                    elif i + 2 < len(w):
                        last, val = nxt, doc.resolve(w[i + 2])
                        if isinstance(first, int) and isinstance(last, int) and last - first < 65536:
                            for c in range(first, last + 1):
                                self.widths[c] = float(val or 0)
                        i += 3
                    else:
                        break
        else:
            first = doc.resolve(obj.get("FirstChar")) or 0
            for k, val in enumerate(doc.resolve(obj.get("Widths")) or []):
                val = doc.resolve(val)
                if isinstance(val, (int, float)):
                    self.widths[first + k] = float(val)
            if self.widths:
                self.default_width = sum(self.widths.values()) / len(self.widths)
        self.unmapped = 0

    def codes(self, data: bytes):
        if self.lengths == [1]:
            return [data[i:i + 1] for i in range(len(data))]
        out, i = [], 0
        while i < len(data):
            for n in self.lengths:
                if data[i:i + n] in self.cmap:
                    out.append(data[i:i + n])
                    i += n
                    break
            else:
                n = self.lengths[-1] if self.composite else 1
                out.append(data[i:i + n])
                i += n
        return out

    def char(self, code: bytes):
        if code in self.cmap:
            return self.cmap[code]
        value = int.from_bytes(code, "big")
        if self.composite:
            self.unmapped += 1
            return "�"
        if value in self.encoding:
            return self.encoding[value]
        if self.symbolic and value in SYMBOL:
            return SYMBOL[value]
        if value < 32:
            return ""
        return code.decode(self.base_encoding, errors="replace")

    def width(self, code: bytes):
        return self.widths.get(int.from_bytes(code, "big"), self.default_width) / 1000.0


# ---------------------------------------------------------------- content interpretation

def mult(a, b):
    return (a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3],
            a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3],
            a[4] * b[0] + a[5] * b[2] + b[4], a[4] * b[1] + a[5] * b[3] + b[5])


IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


class Span:
    __slots__ = ("x", "y", "x1", "size", "text", "font")

    def __init__(self, x, y, x1, size, text, font):
        self.x, self.y, self.x1, self.size, self.text, self.font = x, y, x1, size, text, font


class PageReader:
    def __init__(self, doc: Document):
        self.doc = doc
        self.fonts = {}

    def font(self, resources, name):
        fonts = self.doc.resolve(resources.get("Font")) if isinstance(resources, dict) else None
        ref = fonts.get(name) if isinstance(fonts, dict) else None
        if isinstance(ref, Ref):
            key = tuple(ref)
        else:  # inline font dictionary: key by content, never by id() (ids are reused after garbage collection)
            key = ("inline", name, repr(ref))
        if key not in self.fonts:
            self.fonts[key] = Font(self.doc, ref)
        return self.fonts[key]

    def read(self, page):
        self.spans, self.images, self.paths = [], [], 0
        resources = self.doc.resolve(page.get("Resources")) or {}
        contents = self.doc.resolve(page.get("Contents"))
        parts = contents if isinstance(contents, list) else [contents]
        data = b"\n".join(self.doc.decode(s) for s in (self.doc.resolve(p) for p in parts) if isinstance(s, Stream))
        self.run(data, resources, IDENTITY, 0)
        return self.spans, self.images, self.paths

    def run(self, data, resources, ctm, depth):
        if depth > MAX_DEPTH or not data:
            return
        parser = Parser(data, refs=False)
        stack, operands, pos, n = [], [], 0, len(data)
        tm = tlm = IDENTITY
        font, size, tc, tw, th, tl, rise = None, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0
        cur = None  # current span under construction

        def flush():
            nonlocal cur
            if cur and cur.text.strip():
                self.spans.append(cur)
            cur = None

        def show(string):
            nonlocal tm, cur
            if font is None:
                return
            trm = mult((size * th, 0, 0, size, 0, rise), mult(tm, ctm))
            x, y = trm[4], trm[5]
            eff = (abs(trm[0]) + abs(trm[1])) or abs(trm[3]) or 1.0
            height = abs(trm[3]) or abs(trm[2]) or eff
            if cur is None or abs(cur.y - y) > 0.3 * cur.size or x - cur.x1 > 0.15 * cur.size or x < cur.x1 - cur.size:
                flush()
                cur = Span(x, y, x, height, "", font.base)
            chars = []
            adv = 0.0
            for code in font.codes(string):
                chars.append(font.char(code))
                w = font.width(code) * size + tc + (tw if code == b" " and not font.composite else 0.0)
                adv += w * th
            cur.text += "".join(chars)
            tm = (tm[0], tm[1], tm[2], tm[3], tm[4] + adv * tm[0], tm[5] + adv * tm[1])
            end = mult((1, 0, 0, 1, 0, 0), mult(tm, ctm))
            cur.x1 = end[4] if abs(end[5] - cur.y) < cur.size else cur.x1

        while pos < n:
            try:
                kind, tok, new = parser.token(pos)
            except (PDFError, ValueError):
                break
            if kind is None:
                break
            if kind == "kw" and tok not in (b"true", b"false", b"null"):
                op = tok.decode("latin-1")
                pos = new
                args = operands
                operands = []
                try:
                    if op == "BI":
                        end = re.compile(rb"\sEI(?=[\s/<\[(%]|$)").search(data, pos)
                        pos = end.end() if end else n
                        self.images.append({"inline": True, "w": abs(ctm[0]), "h": abs(ctm[3])})
                    elif op == "q":
                        stack.append(ctm)
                    elif op == "Q":
                        ctm = stack.pop() if stack else ctm
                    elif op == "cm" and len(args) >= 6:
                        ctm = mult(tuple(float(a) for a in args[-6:]), ctm)
                    elif op == "BT":
                        tm = tlm = IDENTITY
                    elif op == "ET":
                        flush()
                    elif op == "Tf" and len(args) >= 2:
                        font, size = self.font(resources, args[-2]), float(args[-1])
                    elif op == "Tc" and args:
                        tc = float(args[-1])
                    elif op == "Tw" and args:
                        tw = float(args[-1])
                    elif op == "Tz" and args:
                        th = float(args[-1]) / 100.0
                    elif op == "TL" and args:
                        tl = float(args[-1])
                    elif op == "Ts" and args:
                        rise = float(args[-1])
                    elif op in ("Td", "TD") and len(args) >= 2:
                        tx, ty = float(args[-2]), float(args[-1])
                        if op == "TD":
                            tl = -ty
                        tlm = mult((1, 0, 0, 1, tx, ty), tlm)
                        tm = tlm
                    elif op == "Tm" and len(args) >= 6:
                        tlm = tm = tuple(float(a) for a in args[-6:])
                    elif op == "T*":
                        tlm = mult((1, 0, 0, 1, 0, -tl), tlm)
                        tm = tlm
                    elif op == "Tj" and args and isinstance(args[-1], bytes):
                        show(args[-1])
                    elif op in ("'", '"') and args and isinstance(args[-1], bytes):
                        if op == '"' and len(args) >= 3:
                            tw, tc = float(args[-3]), float(args[-2])
                        tlm = mult((1, 0, 0, 1, 0, -tl), tlm)
                        tm = tlm
                        show(args[-1])
                    elif op == "TJ" and args and isinstance(args[-1], list):
                        for item in args[-1]:
                            if isinstance(item, bytes):
                                show(item)
                            elif isinstance(item, (int, float)):
                                shift = -float(item) / 1000.0 * size * th
                                tm = (tm[0], tm[1], tm[2], tm[3], tm[4] + shift * tm[0], tm[5] + shift * tm[1])
                    elif op == "Do" and args:
                        self.xobject(resources, args[-1], ctm, depth)
                    elif op in ("re", "l", "c"):
                        self.paths += 1
                except (TypeError, ValueError, IndexError, PDFError):
                    pass
            elif kind in ("aclose", "dclose", "bad", "brace"):
                pos = new
            else:
                try:
                    value, pos = parser.value(pos)
                except (PDFError, RecursionError):
                    pos = new
                    continue
                operands.append(value)
                if len(operands) > 64:
                    operands = operands[-16:]
        flush()

    def xobject(self, resources, name, ctm, depth):
        xobjects = self.doc.resolve(resources.get("XObject")) if isinstance(resources, dict) else None
        obj = self.doc.resolve(xobjects.get(name)) if isinstance(xobjects, dict) else None
        if not isinstance(obj, Stream):
            return
        sub = obj.attrs.get("Subtype")
        if sub == "Image":
            self.images.append({"inline": False, "w": abs(ctm[0]) + abs(ctm[2]), "h": abs(ctm[1]) + abs(ctm[3]),
                                "x": ctm[4], "y": ctm[5], "px": (self.doc.resolve(obj.attrs.get("Width")),
                                                                  self.doc.resolve(obj.attrs.get("Height")))})
        elif sub == "Form":
            matrix = self.doc.resolve(obj.attrs.get("Matrix")) or IDENTITY
            try:
                matrix = tuple(float(v) for v in matrix)
            except (TypeError, ValueError):
                matrix = IDENTITY
            res = self.doc.resolve(obj.attrs.get("Resources")) or resources
            self.run(self.doc.decode(obj), res, mult(matrix, ctm), depth + 1)

"""
elf_verify.py — INDEPENDENT static semantic-preservation check for modified ELF32-LE files.

Deliberately shares no code with src/elf_attacks.py: its own struct-based ELF parser, plus a second
opinion from LIEF (segment table + segment contents).  Nothing is executed.

A modified file is accepted only if ALL of the following hold (each one is stored as a boolean):
  parse               both files parse as ELF32 little-endian
  size_ok             modified file is at least  original + n_requested  bytes long
  hdr_fields_same     e_ident, e_type, e_machine, e_version, e_entry, e_phoff, e_flags, e_ehsize,
                      e_phentsize, e_phnum, e_shentsize are identical            (entry point unchanged)
  phdr_table_same     the program-header table bytes are identical
  segs_within_orig    every program-header file range [p_offset, p_offset+p_filesz) lies inside the ORIGINAL file
                      (so appended bytes can never be mapped)
  prefix_same         the first len(original) bytes are identical, except at the explicitly ALLOWED header
                      fields (overlay attacks: none; section_inject: e_shoff, e_shnum, e_shstrndx)
  segs_bytes_same     for every program header, the bytes of its file range are identical (header fields masked)
  lief_segs_same      LIEF: same segment table (type, offset, filesz, vaddr, memsz, flags) and same segment contents
                      (the 3 allowed header fields masked)
  sections_ok         overlay attacks: section-header fields untouched;
                      section_inject: old table preserved entry by entry + exactly one new non-ALLOC PROGBITS
                      entry located in the appended region, with a valid non-empty name
"""
import hashlib
import struct

import lief
import numpy as np

lief.logging.disable()

ALLOWED_INJECT = set(range(32, 36)) | set(range(48, 52))          # e_shoff, e_shnum, e_shstrndx
HDR_FMT = "<HHIIIIIHHHHHH"                                        # fields from offset 16


def _hdr(b):
    if len(b) < 52 or b[:4] != b"\x7fELF" or b[4] != 1 or b[5] != 1:
        raise ValueError("not ELF32-LE")
    t, m, v, e, phoff, shoff, fl, ehs, phes, phn, shes, shn, shsi = struct.unpack_from(HDR_FMT, b, 16)
    return dict(e_type=t, e_machine=m, e_version=v, e_entry=e, e_phoff=phoff, e_shoff=shoff, e_flags=fl,
                e_ehsize=ehs, e_phentsize=phes, e_phnum=phn, e_shentsize=shes, e_shnum=shn, e_shstrndx=shsi)


def _phdrs(b, h):
    out = []
    for i in range(h["e_phnum"]):
        out.append(struct.unpack_from("<8I", b, h["e_phoff"] + 32 * i))      # type, off, va, pa, filesz, memsz, flags, align
    return out


_LIEF_MASK = sorted(ALLOWED_INJECT)


def lief_segments(path):
    """Segment table + content hashes as seen by LIEF (computed once per original file).
    The ELF-header bytes e_shoff / e_shnum / e_shstrndx are zeroed before hashing: they sit inside the first
    PT_LOAD range but the loader does not use them (the strict byte-level check of the other fields is done
    by verify() with its own parser)."""
    elf = lief.ELF.parse(str(path))
    if elf is None:
        return None
    out = []
    for s in elf.segments:
        content = bytearray(bytes(s.content))
        for pos in _LIEF_MASK:
            i = pos - int(s.file_offset)
            if 0 <= i < len(content):
                content[i] = 0
        out.append((int(s.type.value) if hasattr(s.type, "value") else int(s.type), int(s.file_offset),
                    int(s.physical_size), int(s.virtual_address), int(s.virtual_size),
                    int(s.flags.value) if hasattr(s.flags, "value") else int(s.flags),
                    hashlib.sha256(bytes(content)).hexdigest()))
    return out


def _section_entry(b, off):
    return struct.unpack_from("<10I", b, off)        # name, type, flags, addr, offset, size, link, info, align, entsize


def verify(orig: bytes, mod: bytes, attack: str, n_requested: int, mod_path=None, orig_lief=None) -> dict:
    c = {k: False for k in ["parse", "size_ok", "hdr_fields_same", "phdr_table_same", "segs_within_orig",
                            "prefix_same", "segs_bytes_same", "lief_segs_same", "sections_ok"]}
    try:
        o, m = _hdr(orig), _hdr(mod)
    except ValueError:
        c["ok"] = False
        return c
    c["parse"] = True
    L0 = len(orig)
    c["size_ok"] = len(mod) >= L0 + n_requested
    keys = ["e_type", "e_machine", "e_version", "e_entry", "e_phoff", "e_flags", "e_ehsize", "e_phentsize",
            "e_phnum", "e_shentsize"]
    # e_shentsize is only guaranteed unchanged when the original already had a section table
    if attack == "section_inject" and o["e_shnum"] == 0:
        keys.remove("e_shentsize")
    c["hdr_fields_same"] = (orig[:16] == mod[:16]) and all(o[k] == m[k] for k in keys)

    try:
        ph_o = _phdrs(orig, o)
        tbl_end = o["e_phoff"] + 32 * o["e_phnum"]
        c["phdr_table_same"] = tbl_end <= L0 and orig[o["e_phoff"]:tbl_end] == mod[o["e_phoff"]:tbl_end]
    except struct.error:
        return {**c, "ok": False}
    c["segs_within_orig"] = all((p[4] == 0) or (p[1] + p[4] <= L0) for p in ph_o)

    allowed = ALLOWED_INJECT if attack == "section_inject" else set()
    a = np.frombuffer(orig, dtype=np.uint8)
    b = np.frombuffer(mod, dtype=np.uint8, count=min(L0, len(mod)))
    if len(b) == L0:
        diff = set(np.nonzero(a != b)[0].tolist())
        c["prefix_same"] = diff <= allowed
        am, bm = bytearray(orig[:52]), bytearray(mod[:52])
        for i in allowed:
            am[i] = 0
            bm[i] = 0
        ok = True
        for (_t, off, _va, _pa, fsz, _ms, _fl, _al) in ph_o:
            if fsz == 0:
                continue
            end = off + fsz
            if end > L0:
                ok = False
                break
            oo, mm = bytearray(orig[off:end]), bytearray(mod[off:end])
            if off < 52:                                            # ELF header lies inside this range: mask
                for i in range(off, min(end, 52)):
                    oo[i - off] = am[i]
                    mm[i - off] = bm[i]
            ok &= (oo == mm)
        c["segs_bytes_same"] = ok
    # second opinion: LIEF
    if mod_path is not None and orig_lief is not None:
        try:
            c["lief_segs_same"] = (lief_segments(mod_path) == orig_lief)
        except Exception:
            c["lief_segs_same"] = False
    else:
        c["lief_segs_same"] = True                                    # not requested (unit tests without LIEF)

    # section-header table checks
    try:
        if attack != "section_inject":
            c["sections_ok"] = (o["e_shoff"], o["e_shnum"], o["e_shstrndx"]) == (m["e_shoff"], m["e_shnum"], m["e_shstrndx"])
        else:
            ok = m["e_shentsize"] == 40
            if o["e_shnum"] > 0:
                ok &= (m["e_shnum"] == o["e_shnum"] + 1 and m["e_shstrndx"] == o["e_shstrndx"])
                old = orig[o["e_shoff"]:o["e_shoff"] + 40 * o["e_shnum"]]
                ok &= mod[m["e_shoff"]:m["e_shoff"] + len(old)] == old
                new = _section_entry(mod, m["e_shoff"] + 40 * o["e_shnum"])
                ssh = _section_entry(mod, m["e_shoff"] + 40 * m["e_shstrndx"])
                st = mod[ssh[4]:ssh[4] + ssh[5]]
                nm = new[0]
                ok &= 0 < nm < len(st) and st[nm:nm + 1] != b"\x00"
            else:
                ok &= (m["e_shnum"] == 3 and m["e_shstrndx"] == 2)
                e0 = _section_entry(mod, m["e_shoff"])
                new = _section_entry(mod, m["e_shoff"] + 40)
                ss = _section_entry(mod, m["e_shoff"] + 80)
                ok &= all(v == 0 for v in e0) and ss[1] == 3
                st = mod[ss[4]:ss[4] + ss[5]]
                nm = new[0]
                ok &= 0 < nm < len(st) and st[nm:nm + 1] != b"\x00"
            # the new entry: PROGBITS (1), flags = 0 (not ALLOC/WRITE/EXEC), lives in the appended region
            ok &= new[1] == 1 and new[2] == 0 and new[3] == 0
            ok &= new[4] >= L0 and new[4] + new[5] <= len(mod) and new[5] >= n_requested
            ok &= m["e_shoff"] >= L0                                  # the (new) table lies in the appended region
            c["sections_ok"] = bool(ok)
    except struct.error:
        c["sections_ok"] = False
    c["ok"] = all(c.values())
    return c

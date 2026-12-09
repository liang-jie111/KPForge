#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""doc2md.py -- convert Word files (.doc and .docx) into Markdown.

Zero third-party dependencies (Python 3.8+, stdlib only), so it works on
machines without pandoc / LibreOffice / antiword.

* ``.doc`` (Word 97-2003): the OLE2 compound file is read directly -- Word FIB,
  piece table (CLX/PlcPcd), stylesheet (STSH), PAPX property pages (FKP) and
  the list tables (plcfLst/plfLfo).  Characters are decoded with GBK/GB18030
  (Word's ANSI code page for these documents) for "compressed" pieces and
  UTF-16LE otherwise.
* ``.docx`` (Word 2007+): the Office Open XML package is read with ``zipfile``
  plus ``xml.etree`` -- ``word/document.xml``, ``word/styles.xml``,
  ``word/numbering.xml`` and the relationship part that names the embedded
  media.

The format is detected from the file itself, so both can be mixed on one
command line.

Usage
-----
    python3 doc2md.py FILE.doc [FILE2.docx ...]
    python3 doc2md.py -o OUTDIR FILE.doc ...
    python3 doc2md.py -m FILE.docx          # mark merged cells as text

For every input ``X.doc`` / ``X.docx`` the script writes ``X.md`` next to the
source file (or into OUTDIR).

What the output preserves
-------------------------
* heading levels: ``标题`` (Title) -> ``#``, ``标题 N`` -> ``#`` * (N+1),
  ``目录 N`` (a TOC style that is sometimes used on real headings) -> ``#`` *
  (N+1); the first paragraph of the document is always the ``#`` title.
* tables: one Markdown table per Word table.  Multi-paragraph cells are joined
  with ``<br>``; a table nested inside a cell (which Markdown cannot express)
  is flattened to one line per nested row using `` ｜ `` separators.
* the generated document TOC (the ``目录`` caption, its TOC field and its
  result) is dropped, because the headings reproduce it.
* merged cells: a cell that only exists because the cell above it is merged
  downwards stays in the table (Markdown has no spans) and is written as
  ``（同上）`` with ``-m``/``--fill-merged``, so a reader can tell it apart from a
  cell that is empty in the source; a cell covering several columns shows
  ``（同左）`` on the columns it covers.  ``.docx`` knows both exactly
  (``w:vMerge``/``w:gridSpan``); ``.doc`` infers the vertical merge from the
  text, because the TC80 cell flags sit in a table definition that some
  producers write off-spec (see ``mark_merged_doc``).
* pictures: the first PNG carried by the document (the OLE ``Data`` stream for
  ``.doc``, the referenced ``word/media`` part for ``.docx``) is written as
  ``X-流程图.png`` and referenced as ``![流程图](<X-流程图.png>)``.  Pictures in
  other formats (WMF, OLE objects) are skipped rather than mis-referenced.

Text that Markdown would otherwise interpret (``<``, ``|`` inside cells) is
escaped; original numbering (``1、``, ``（1）``) is kept verbatim.  List labels
that only exist as Word auto-numbering are rebuilt -- from ``plcfLst`` for
``.doc`` and from ``word/numbering.xml`` for ``.docx`` -- so they appear as text
(``1、``, ``（1）``, ``一、``, ``①``, ``I.``) exactly where Word would draw them.
"""

import os
import re
import struct
import sys
import zipfile
import xml.etree.ElementTree as ET

# --------------------------------------------------------------------------
# OLE2 compound file reader (MS-CFB)
# --------------------------------------------------------------------------

_CFB_MAGIC = b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1'
_ENDOFCHAIN = 0xFFFFFFFE
_FREESECT = 0xFFFFFFFF
_MAXREGSECT = 0xFFFFFFFA


def u16(buf, off):
    return struct.unpack_from('<H', buf, off)[0]


def u32(buf, off):
    return struct.unpack_from('<I', buf, off)[0]


class Compound(object):
    """Minimal reader for the streams of an OLE2 compound file."""

    def __init__(self, path):
        with open(path, 'rb') as fh:
            self.blob = fh.read()
        if self.blob[:8] != _CFB_MAGIC:
            raise ValueError('%s: not an OLE2 compound file' % path)
        self.ssz = 1 << u16(self.blob, 0x1E)
        self.mssz = 1 << u16(self.blob, 0x20)
        n_fat = u32(self.blob, 0x2C)
        dir_start = u32(self.blob, 0x30)
        self.mini_cutoff = u32(self.blob, 0x38)
        mini_fat_start = u32(self.blob, 0x3C)
        difat_start = u32(self.blob, 0x44)
        n_difat = u32(self.blob, 0x48)

        # DIFAT -> list of FAT sector ids
        fat_sectors = [u32(self.blob, 0x4C + 4 * i) for i in range(109)]
        sec, seen = difat_start, 0
        while sec < _MAXREGSECT and seen <= n_difat:
            off = self._sector_off(sec)
            for i in range(self.ssz // 4 - 1):
                fat_sectors.append(u32(self.blob, off + 4 * i))
            sec = u32(self.blob, off + self.ssz - 4)
            seen += 1
        fat_sectors = [s for s in fat_sectors if s < _MAXREGSECT][:n_fat]

        self.fat = []
        for sid in fat_sectors:
            off = self._sector_off(sid)
            for i in range(self.ssz // 4):
                self.fat.append(u32(self.blob, off + 4 * i))

        self.dirents = []
        data = self._chain(data=dir_start)
        for i in range(len(data) // 128):
            ent = data[128 * i: 128 * i + 128]
            name = ent[:64].decode('utf-16-le', 'replace').replace('\x00', '')
            self.dirents.append({
                'name': name,
                'type': ent[0x42],
                'start': u32(ent, 0x74),
                'size': u32(ent, 0x78),
            })

        root = self.dirents[0] if self.dirents else None
        self.mini_stream = b''
        self.mini_fat = []
        if root is not None and root['start'] < _MAXREGSECT:
            self.mini_stream = self._chain(data=root['start'])[:root['size']]
            mf = self._chain(data=mini_fat_start)
            for i in range(len(mf) // 4):
                self.mini_fat.append(u32(mf, 4 * i))

    def _sector_off(self, sid):
        return (sid + 1) * self.ssz

    def _chain(self, data):
        """Return the bytes of a (contiguous) sector chain."""
        ids, sid = [], data
        while sid < _MAXREGSECT and len(ids) < 1 << 22:
            ids.append(sid)
            if sid >= len(self.fat):
                break
            sid = self.fat[sid]
        out = []
        for sid in ids:
            off = self._sector_off(sid)
            out.append(self.blob[off: off + self.ssz])
        return b''.join(out)

    def stream(self, name):
        for ent in self.dirents:
            if ent['type'] != 2 or ent['name'] != name:
                continue
            if ent['size'] < self.mini_cutoff and self.mini_fat:
                ids, sid = [], ent['start']
                while sid < _MAXREGSECT and len(ids) < 1 << 22:
                    ids.append(sid)
                    if sid >= len(self.mini_fat):
                        break
                    sid = self.mini_fat[sid]
                raw = b''.join(
                    self.mini_stream[i * self.mssz:(i + 1) * self.mssz]
                    for i in ids
                )
            else:
                raw = self._chain(data=ent['start'])
            return raw[:ent['size']]
        raise KeyError('%s: stream %r not found' % ('compound file', name))

    def stream_or_none(self, name):
        try:
            return self.stream(name)
        except (KeyError, IndexError):
            return None


# --------------------------------------------------------------------------
# sprm walking (MS-DOC 2.2.5)
# --------------------------------------------------------------------------

# spra (bits 13..15) -> operand size in bytes; 6 means "variable".
_SPRA_SIZE = {0: 1, 1: 1, 2: 2, 3: 4, 4: 2, 5: 2, 7: 3}

# Variable-length sprms whose operand begins with a 2-byte size instead of a
# 1-byte one.
_SPRA6_TWO_BYTE = frozenset((
    0xD606, 0xD608, 0xD609, 0xD612, 0xD61D, 0xD620, 0xD623, 0xD626,
    0xC615, 0xC64E, 0xC64F, 0xC60D, 0xC60E, 0xC60F,
))


class Sprm(object):
    __slots__ = ('op', 'operand')

    def __init__(self, op, operand):
        self.op = op
        self.operand = operand

    def __repr__(self):
        return 'Sprm(0x%04X, %r)' % (self.op, self.operand)


def _sprm_candidates(buf, pos):
    """Possible readings of the sprm that starts at *pos*."""
    n = len(buf)
    if pos + 2 > n:
        return []
    op = u16(buf, pos)
    spra = (op >> 13) & 7
    p = pos + 2
    out = []
    if spra == 6:
        # the operand length is either a 1-byte or a 2-byte count; which one
        # applies depends on the sprm, so both readings are offered and the
        # one that lets the rest of the grpprl parse cleanly wins.
        if p < n:
            out.append((op, buf[p], p + 1, 0))
        if p + 1 < n:
            out.append((op, u16(buf, p), p + 2, 1))
    else:
        out.append((op, _SPRA_SIZE[spra], p, 0))
    out = [c for c in out if c[2] + c[1] <= n]
    if spra == 6 and op in _SPRA6_TWO_BYTE:
        out.sort(key=lambda c: -c[3])
    return out


def walk_sprms(buf):
    """Split a grpprl into sprms, choosing lengths that parse to the end."""
    memo = {}

    def reach(pos):
        if pos in memo:
            return memo[pos]
        memo[pos] = pos                     # guards against loops
        best = pos
        for _op, size, p, _kind in _sprm_candidates(buf, pos):
            best = max(best, reach(p + size))
        memo[pos] = best
        return best

    out, pos, n = [], 0, len(buf)
    while pos + 2 <= n:
        cands = _sprm_candidates(buf, pos)
        if not cands:
            break
        chosen, chosen_reach = None, -1
        for c in cands:
            r = reach(c[2] + c[1])
            if r > chosen_reach:
                chosen, chosen_reach = c, r
        if chosen is None:
            break
        op, size, p, _kind = chosen
        out.append(Sprm(op, buf[p:p + size]))
        pos = p + size
    return out


def _bx_array(page, crun):
    """Return the BX (PAPX offsets, in 2-byte units) of one FKP page.

    The offsets normally follow the FC array one byte apart, but files written
    by some producers pad each entry to 13 bytes, so the stride is detected
    from the page itself (the stride that yields the most in-range offsets
    wins).
    """
    if crun <= 0:
        return []
    base = 4 * (crun + 1)                # rgfc occupies crun+1 FCs
    best_stride, best_score = 1, -1
    for stride in range(1, 17):
        score = 0
        for i in range(crun):
            pos = base + stride * i
            if pos >= 511:
                continue
            bx = page[pos]
            if bx and bx * 2 + 2 <= 511:
                score += 1
        if score > best_score:
            best_stride, best_score = stride, score
    out = []
    for i in range(crun):
        pos = base + best_stride * i
        out.append(page[pos] if pos < 511 else 0)
    return out


# --------------------------------------------------------------------------
# Word binary document
# --------------------------------------------------------------------------

# built-in style names, used only when a STD carries no stored name
_STI_NAMES = {
    0: '正文', 1: '标题 1', 2: '标题 2', 3: '标题 3', 4: '标题 4',
    5: '标题 5', 6: '标题 6', 7: '标题 7', 8: '标题 8', 9: '标题 9',
}


def _decode_cp1252(blob):
    try:
        return blob.decode('gbk')
    except UnicodeDecodeError:
        try:
            return blob.decode('gb18030')
        except UnicodeDecodeError:
            return blob.decode('cp1252', 'replace')


class Doc(object):
    """Parsed .doc: text, styles and paragraph/table properties."""

    def __init__(self, path):
        self.path = path
        self.ole = Compound(path)
        self.wd = self.ole.stream('WordDocument')
        flags = u16(self.wd, 0x0A)
        self.table_name = '1Table' if (flags >> 9) & 1 else '0Table'
        self.tbl = self.ole.stream(self.table_name)
        self.data_stream = self.ole.stream_or_none('Data')

        self.ccpText = u32(self.wd, 0x4C)
        self.fcStshf = u32(self.wd, 0xA2)
        self.lcbStshf = u32(self.wd, 0xA6)
        self.fcPlcfBtePapx = u32(self.wd, 0x102)
        self.lcbPlcfBtePapx = u32(self.wd, 0x106)
        self.fcPlcfBteChpx = u32(self.wd, 0xFA)
        self.lcbPlcfBteChpx = u32(self.wd, 0xFE)
        self.fcClx = u32(self.wd, 0x1A2)
        self.lcbClx = u32(self.wd, 0x1A6)
        # FibRgFcLcb97 index 70/71 -- anchored by the entries above (index 1 is
        # fcStshf at 0xA2, index 33 is fcClx at 0x1A2, both verified)
        self.fcPlfLst = u32(self.wd, 0x2CA)
        self.lcbPlfLst = u32(self.wd, 0x2CE)
        self.fcPlfLfo = u32(self.wd, 0x2D2)
        self.lcbPlfLfo = u32(self.wd, 0x2D6)

        self.pieces = []
        self._parse_pieces()
        self.text = ''
        self._read_text()
        self.styles = {}
        self._read_stylesheet()
        self.papx_pages = []
        self.lists = DocLists(self._table_slice(self.fcPlfLst, self.lcbPlfLst),
                              self._table_slice(self.fcPlfLfo, self.lcbPlfLfo))
        self._read_papx()
        self._paras = None

    # -- piece table ------------------------------------------------------
    def _table_slice(self, fc, lcb):
        """A slice of the table stream, or b'' when it is out of range."""
        if not lcb or fc < 0 or fc + lcb > len(self.tbl):
            return b''
        return self.tbl[fc:fc + lcb]

    def _parse_pieces(self):
        clx = self.tbl[self.fcClx:self.fcClx + self.lcbClx]
        i = 0
        while i < len(clx):
            kind = clx[i]
            if kind == 1:                       # Prc: property modifier
                if i + 3 > len(clx):
                    break
                i += 3 + u16(clx, i + 1)
                continue
            if kind != 2:                       # Pcdt
                break
            lcb = u32(clx, i + 1)
            plc = clx[i + 5:i + 5 + lcb]
            n = (lcb - 4) // 12
            rgcp = [u32(plc, 4 * k) for k in range(n + 1)]
            for k in range(n):
                base = 4 * (n + 1) + 8 * k
                fcv = u32(plc, base + 2)
                comp = bool(fcv & 0x40000000)
                fc = fcv & 0x3FFFFFFF
                if comp:
                    fc //= 2
                self.pieces.append((rgcp[k], rgcp[k + 1], fc, comp))
            break

    def _read_text(self):
        limit = self.ccpText
        parts = []
        for cp0, cp1, fc, comp in self.pieces:
            if cp0 >= limit:
                break
            cp1 = min(cp1, limit)
            nch = cp1 - cp0
            if nch <= 0:
                continue
            if comp:
                raw = self.wd[fc:fc + nch]
                s = _decode_cp1252(raw)
            else:
                raw = self.wd[fc:fc + 2 * nch]
                s = raw.decode('utf-16-le', 'replace')
            parts.append(s)
        self.text = ''.join(parts)

    def piece_for_cp(self, cp):
        for cp0, cp1, fc, comp in self.pieces:
            if cp0 <= cp < cp1:
                return cp0, cp1, fc, comp
        if self.pieces:
            return self.pieces[-1]
        return 0, 1, 0, True

    def fc_for_cp(self, cp):
        """Byte offset in WordDocument for character position *cp*."""
        cp0, cp1, fc, comp = self.piece_for_cp(cp)
        delta = cp - cp0
        return fc + (delta if comp else 2 * delta)

    # -- stylesheet -------------------------------------------------------
    def _read_stylesheet(self):
        blob = self.tbl[self.fcStshf:self.fcStshf + self.lcbStshf]
        if len(blob) < 6:
            return
        cb_stshi = u16(blob, 0)
        cstd = u16(blob, 2)
        name_off = u16(blob, 4) if cb_stshi >= 4 else 10
        if not 2 <= name_off <= 28:
            name_off = 10
        pos = 2 + cb_stshi
        for istd in range(cstd):
            if pos + 4 > len(blob):
                break
            cb_std = u16(blob, pos)          # size of the STD payload
            if cb_std == 0:                   # empty STD (e.g. a list style)
                self.styles[istd] = ''
                pos += 2
                continue
            if pos + 2 + cb_std > len(blob):
                break
            body = blob[pos + 2:pos + 2 + cb_std]
            sti = u16(body, 0) & 0x0FFF if len(body) >= 2 else 0x0FFF
            name = _std_name(body, name_off)
            if not name:
                name = _STI_NAMES.get(sti, '')
            self.styles[istd] = name
            pos += 2 + cb_std

    # -- paragraph properties (PAPX FKP pages) ----------------------------
    def _read_papx(self):
        plc = self.tbl[self.fcPlcfBtePapx:self.fcPlcfBtePapx + self.lcbPlcfBtePapx]
        if not plc:
            return
        n = (self.lcbPlcfBtePapx - 4) // 8
        for k in range(n):
            # rgpn holds one 4-byte PnFkpPapx per page; pn is its low 22 bits
            pn = u32(plc, 4 * (n + 1) + 4 * k) & 0x3FFFFF
            page = self.wd[pn * 512:(pn + 1) * 512]
            if len(page) < 512:
                continue
            crun = page[511]
            rgfc = [u32(page, 4 * i) for i in range(crun + 1)]
            runs = []
            base = 4 * (crun + 1)
            for bx in _bx_array(page, crun):
                if bx == 0:                    # run without properties
                    runs.append((0, [], b''))
                    continue
                off = bx * 2
                if off + 1 >= 512:
                    runs.append((0, [], b''))
                    continue
                if page[off] == 0:             # 2-byte size (rare variant)
                    cw = page[off + 1]
                    grp = page[off + 2:off + 2 + 2 * cw]
                else:                          # size counted in 2-byte words
                    cw = page[off]
                    grp = page[off + 1:off + 1 + 2 * cw]
                istd = u16(grp, 0) if len(grp) >= 2 else 0
                runs.append((istd, walk_sprms(grp[2:]), grp))
            self.papx_pages.append((rgfc, runs))

    def papx_at(self, fc):
        """(istd, sprms, grpprl) for the paragraph starting at byte *fc*."""
        empty = (0, [], b'')
        for rgfc, runs in self.papx_pages:
            if not rgfc or not runs:
                continue
            if not (rgfc[0] <= fc < rgfc[-1]):
                continue
            for i in range(len(runs)):
                lo = rgfc[i]
                hi = rgfc[i + 1] if i + 1 < len(rgfc) else rgfc[-1] + 1
                if lo <= fc < hi:
                    return runs[i]
        return empty

    # -- tables -----------------------------------------------------------
    @staticmethod
    def has_tdef(p):
        """True when the paragraph carries a table definition.

        Row-terminating paragraphs carry sprmTDefTable (0xD608).  Files written
        by some producers encode the operand in a way that does not survive a
        strict sprm walk, so the raw property bytes are scanned as well.
        """
        for sp in p['sprms']:
            if sp.op == 0xD608:
                return True
        return b'\x08\xd6' in p.get('grp', b'')

    @staticmethod
    def tdef(p):
        """(itcb, [TC80 flags]) from sprmTDefTable, or None."""
        for sp in p['sprms']:
            if sp.op != 0xD608:
                continue
            op = sp.operand
            if len(op) < 3:
                return None
            itcb = op[2]
            if not 1 <= itcb <= 64:
                return None
            if len(op) < 3 + 20 * itcb:
                return None
            flags = [op[3 + 20 * i:5 + 20 * i] for i in range(itcb)]
            return itcb, flags
        return None

    # -- paragraphs -------------------------------------------------------
    _SKIP_CHARS = frozenset((0x01, 0x02, 0x05, 0x08, 0x00, 0x1F))

    def _numbered(self, text, sprms):
        """Prefix *text* with the list label the paragraph is auto-numbered by.

        sprmPIlfo (0x460B) names the list; 0 means "not numbered".  The label
        has to be rebuilt from plcfLst because Word stores only a template.
        """
        if not text.strip() or not self.lists.lists:
            return text
        ilfo = None
        ilvl = 0
        for sp in sprms:
            if sp.op == 0x460B and len(sp.operand) >= 4:
                ilfo = u32(sp.operand, 0)
            elif sp.op == 0x260A and sp.operand:
                ilvl = sp.operand[0]
        if not ilfo:
            return text
        label = self.lists.prefix(ilfo, ilvl)
        return label + text if label else text

    def paragraphs(self):
        if self._paras is not None:
            return self._paras
        text = self.text
        n = len(text)
        paras = []
        toks = []
        cell = False
        cp_start = 0
        fstate = []                # 'i' (field instruction) / 'r' (field result)
        instr = []
        skip_level = None          # >0: inside a dropped TOC field result
        i = 0

        def emit(cp_end, cell_mark, toks_list, cp_begin):
            text_out = ''.join(
                tk[1] if tk[0] == 't' else '\n' for tk in toks_list
            )
            fc = self.fc_for_cp(cp_begin)
            istd, sprms, grp = self.papx_at(fc)
            itap = 0
            for sp in sprms:
                if sp.op == 0x6649 and len(sp.operand) >= 2:
                    itap = int.from_bytes(sp.operand[0:2], 'little')
                    break
            text_out = self._numbered(text_out, sprms)
            paras.append({
                'tok': toks_list,
                'cell': cell_mark,
                'cp_start': cp_begin,
                'cp_end': cp_end,
                'fc': fc,
                'istd': istd,
                'style': self.styles.get(istd, ''),
                'sprms': sprms,
                'grp': grp,
                'text': text_out,
                'itap': itap,
                'in_table': cell_mark or itap > 0,
            })

        while i < n:
            c = ord(text[i])
            ch = text[i]

            if skip_level is not None:          # inside a dropped TOC result
                if c == 0x13:
                    fstate.append('i')
                elif c == 0x15:
                    if fstate:
                        fstate.pop()
                    if len(fstate) < skip_level:
                        skip_level = None
                i += 1
                continue

            if c == 0x13:                       # field begin
                fstate.append('i')
                if len(fstate) == 1:
                    instr = []
                i += 1
                continue
            if c == 0x14:                       # field separator
                if len(fstate) == 1 and re.match(
                        r'\s*TOC\b', ''.join(instr), re.I):
                    skip_level = 1
                    instr = []
                    i += 1
                    continue
                if fstate:
                    fstate[-1] = 'r'
                if len(fstate) == 1:
                    instr = []
                i += 1
                continue
            if c == 0x15:                       # field end
                if fstate:
                    fstate.pop()
                if not fstate:
                    instr = []
                i += 1
                continue
            if fstate and fstate[-1] == 'i':     # drop the instruction text
                if len(fstate) == 1 and c not in (0x0D, 0x07):
                    instr.append(ch)
                i += 1
                continue

            if c in (0x0D, 0x0C, 0x07):         # paragraph / cell marks
                emit(i, c == 0x07, toks, cp_start)
                toks = []
                cell = c == 0x07
                cp_start = i + 1
                i += 1
                continue

            if c == 0x0B:                       # line break
                toks.append(('br',))
            elif c in self._SKIP_CHARS:
                pass
            elif c == 0x09:                     # tab
                toks.append(('t', ' '))
            elif c == 0x1E:                     # non-breaking hyphen
                toks.append(('t', '-'))
            elif c == 0xA0:                     # non-breaking space
                toks.append(('t', ' '))
            else:
                toks.append(('t', ch))
            i += 1

        if toks or cp_start < n:
            emit(n, cell, toks, cp_start)
        self._paras = paras
        return paras

    # -- pictures ---------------------------------------------------------
    def png(self):
        data = self.data_stream
        if not data:
            return None
        start = data.find(b'\x89PNG\r\n\x1a\n')
        if start < 0:
            return None
        iend = data.find(b'IEND', start)
        if iend < 0:
            return None
        return data[start:iend + 8]


def _std_name(body, name_off):
    """Read the xstzName of a STD (Unicode or single-byte variant)."""
    if name_off + 2 > len(body):
        return ''
    cch = u16(body, name_off)
    if not 1 <= cch <= 128:
        return ''
    uni = body[name_off + 2:name_off + 2 + 2 * cch]
    if len(uni) == 2 * cch and body[name_off + 2 + 2 * cch:
                                name_off + 4 + 2 * cch] == b'\x00\x00':
        try:
            return uni.decode('utf-16-le')
        except UnicodeDecodeError:
            pass
    single = body[name_off + 2:name_off + 2 + cch]
    if len(single) == cch and body[name_off + 2 + cch:
                                   name_off + 3 + cch] == b'\x00':
        try:
            return single.decode('gbk')
        except UnicodeDecodeError:
            pass
    return ''


# --------------------------------------------------------------------------
# .doc list numbering (plcfLst / plfLfo)
# --------------------------------------------------------------------------

# nfc (number format code) -> a name _fmt_num() understands
_NFC_FORMATS = {
    0: 'decimal', 1: 'upperRoman', 2: 'lowerRoman', 3: 'upperLetter',
    4: 'lowerLetter', 5: 'decimal', 6: 'decimal', 7: 'decimal', 8: 'decimal',
    9: 'decimal', 10: 'chineseCounting', 11: 'chineseCounting',
    12: 'lowerLetter', 13: 'lowerLetter', 14: 'decimalFullWidth',
    15: 'decimalHalfWidth', 16: 'chineseCounting', 17: 'chineseCounting',
    18: 'decimalEnclosedCircle', 19: 'decimalFullWidth', 20: 'lowerLetter',
    21: 'lowerLetter', 22: 'decimalZero', 23: 'bullet', 24: 'decimal',
    25: 'decimal', 26: 'chineseCounting', 27: 'chineseCounting',
    28: 'chineseCounting', 29: 'chineseCounting', 30: 'ideographTraditional',
    31: 'ideographZodiac', 32: 'decimal', 33: 'chineseCounting',
    34: 'chineseLegalSimplified', 35: 'chineseCounting',
    36: 'chineseLegalSimplified', 37: 'chineseCounting',
    38: 'chineseLegalSimplified', 39: 'chineseCounting',
    40: 'chineseLegalSimplified', 41: 'chineseCounting', 42: 'chineseCounting',
}

_LSTF_SIZE = 28          # one list definition header in plcfLst
_LVLF_SIZE = 28          # one level header


def _lvl_readings(blob, pos):
    """Plausible readings of the LVL at *pos*, in a fixed order.

    The level header ends with the two grpprl sizes, and the spec order of the
    grpprls (paragraph, then character) is not what every producer writes, so
    all four layouts are offered; the caller keeps the one that makes the whole
    level array end where the list table ends.
    """
    if pos + _LVLF_SIZE > len(blob):
        return []
    out = []
    for cb_first, cb_second, papx_first in ((24, 25, True), (24, 25, False),
                                           (25, 24, True), (25, 24, False)):
        cb_papx = blob[pos + cb_first]
        cb_chpx = blob[pos + cb_second]
        body = pos + _LVLF_SIZE
        if body + cb_papx + cb_chpx + 2 > len(blob):
            continue
        text_at = body + (cb_papx + cb_chpx if papx_first else cb_chpx + cb_papx)
        cch = u16(blob, text_at)
        end = text_at + 2 + 2 * cch
        if end > len(blob):
            continue
        flags = blob[pos + 5]
        out.append({'start': u32(blob, pos),
                    'nfc': blob[pos + 4],
                    'legal': bool(flags & 0x04),
                    'no_restart': bool(flags & 0x08),
                    'follow': blob[pos + 15],
                    'text': blob[text_at + 2:end].decode('utf-16-le',
                                                         'replace'),
                    'end': end})
    return out


class DocLists(object):
    """The auto-numbered lists of a .doc.

    ``plcfLst`` holds the list definitions (a level template such as ``1、``
    with the counter positions stored as characters 0x00-0x08), ``plfLfo`` maps
    the ``ilfo`` a paragraph references onto one of those lists.  Word only
    stores the templates, so the numbers a reader sees are rebuilt here: one
    counter per (list, level), reset for the levels below the current one
    unless that level is marked ``fNoRestart``.
    """

    def __init__(self, lst_blob=b'', lfo_blob=b''):
        self.lists = {}          # lsid -> {ilvl: level dict}
        self.lfo = {}            # ilfo (1 based) -> lsid
        self.counters = {}       # lsid -> {ilvl: count}
        try:
            self._parse_lst(lst_blob or b'')
            self._parse_lfo(lfo_blob or b'')
        except (IndexError, ValueError):
            self.lists, self.lfo = {}, {}

    # -- parsing ---------------------------------------------------------
    def _parse_lst(self, blob):
        if len(blob) < 2 + _LSTF_SIZE:
            return
        count = u16(blob, 0)
        if not 1 <= count <= 512 or 2 + _LSTF_SIZE * count > len(blob):
            return
        entries = []
        for i in range(count):
            off = 2 + _LSTF_SIZE * i
            lsid = u32(blob, off)
            # bit 0 of the flags byte marks a list with a single level
            entries.append((lsid, 1 if blob[off + 26] & 1 else 9))
        start = 2 + _LSTF_SIZE * count
        for layout in range(4):
            levels, pos = {}, start
            for lsid, nlvl in entries:
                table = {}
                for ilvl in range(nlvl):
                    readings = _lvl_readings(blob, pos)
                    if layout >= len(readings):
                        table = None
                        break
                    table[ilvl] = readings[layout]
                    pos = readings[layout]['end']
                if table is None:
                    break
                levels[lsid] = table
            else:
                if pos == len(blob):       # consumed the table exactly
                    self.lists = levels
                    return
        # nothing lined up: keep the first reading of every level
        levels, pos = {}, start
        for lsid, nlvl in entries:
            table = {}
            for ilvl in range(nlvl):
                readings = _lvl_readings(blob, pos)
                if not readings:
                    break
                table[ilvl] = readings[0]
                pos = readings[0]['end']
            levels[lsid] = table
        self.lists = levels

    def _parse_lfo(self, blob):
        if len(blob) < 4:
            return
        count = u32(blob, 0)
        if not 1 <= count <= 4096 or 4 + 16 * count > len(blob):
            return
        for i in range(count):
            self.lfo[i + 1] = u32(blob, 4 + 16 * i)

    # -- labels ----------------------------------------------------------
    def prefix(self, ilfo, ilvl):
        """The label ("1、", "（2）", "一、") a paragraph starts with."""
        lsid = self.lfo.get(ilfo)
        if lsid is None:
            return ''
        table = self.lists.get(lsid) or {}
        level = table.get(ilvl)
        if not level:
            return ''
        suffix = '' if level['follow'] == 2 else ' '
        if _NFC_FORMATS.get(level['nfc']) == 'bullet':
            label = _bullet_label(level['text'])
            return label + (suffix if label else '')

        ctr = self.counters.setdefault(lsid, {})
        start = level['start'] or 1
        ctr[ilvl] = max(ctr.get(ilvl, start - 1) + 1, start)
        for deeper in [k for k in ctr if k > ilvl]:
            if not (table.get(deeper) or {}).get('no_restart'):
                del ctr[deeper]
        return self._substitute(level, table, ctr) + suffix

    @staticmethod
    def _substitute(level, table, ctr):
        out = []
        for ch in level['text']:
            pos = ord(ch)
            if pos < 9:                    # a counter of level `pos`
                other = table.get(pos) or {}
                value = ctr.get(pos)
                if value is None:
                    value = other.get('start', 1)
                fmt = 'decimal' if level['legal'] else _NFC_FORMATS.get(
                    other.get('nfc'), 'decimal')
                out.append(_fmt_num(value, fmt))
            else:
                out.append(ch)
        return ''.join(out)


# --------------------------------------------------------------------------
# .docx reader (Office Open XML: a zip package with WordprocessingML parts)
# --------------------------------------------------------------------------

_NS_W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
_NS_A = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
_NS_R = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
_NS_V = '{urn:schemas-microsoft-com:vml}'
_NS_REL = '{http://schemas.openxmlformats.org/package/2006/relationships}'

_PNG_MAGIC = b'\x89PNG'


def _dx_text(el, out):
    """Collect visible text of a paragraph in document order."""
    for child in el:
        tag = child.tag
        if tag in (_NS_W + 'pPr', _NS_W + 'rPr', _NS_W + 'tblPr',
                   _NS_W + 'trPr', _NS_W + 'tcPr', _NS_W + 'sectPr'):
            continue
        if tag == _NS_W + 't':
            out.append(child.text or '')
        elif tag == _NS_W + 'tab':
            out.append(' ')
        elif tag in (_NS_W + 'br', _NS_W + 'cr'):
            out.append('\n')
        elif tag == _NS_W + 'noBreakHyphen':
            out.append('-')
        elif tag in (_NS_W + 'delText', _NS_W + 'instrText'):
            continue                       # deleted text and field codes
        elif tag in (_NS_A + 'blip', _NS_V + 'imagedata'):
            continue                       # pictures are not text
        else:
            _dx_text(child, out)


_CN_DIGITS = '零一二三四五六七八九'
_CN_UNITS = ('', '十', '百', '千')
_CN_FIN_DIGITS = '零壹贰叁肆伍陆柒捌玖'
_CN_FIN_UNITS = ('', '拾', '佰', '仟')
_CIRCLED = '①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳'
_STEMS = '甲乙丙丁戊己庚辛壬癸'
_ZODIAC = '子丑寅卯辰巳午未申酉戌亥'
_ROMAN = ((1000, 'm'), (900, 'cm'), (500, 'd'), (400, 'cd'), (100, 'c'),
          (90, 'xc'), (50, 'l'), (40, 'xl'), (10, 'x'), (9, 'ix'), (5, 'v'),
          (4, 'iv'), (1, 'i'))


def _cn_num(n, fin=False):
    """Chinese numeral for 0 < n < 10000: 一十二 / 壹拾贰."""
    if n <= 0:
        return _CN_FIN_DIGITS[0] if fin else _CN_DIGITS[0]
    digits = _CN_FIN_DIGITS if fin else _CN_DIGITS
    units = _CN_FIN_UNITS if fin else _CN_UNITS
    parts, zero, started = [], False, False
    for exp in (3, 2, 1, 0):
        d = (n // (10 ** exp)) % 10
        if d:
            if started and zero:
                parts.append(digits[0])
            parts.append(digits[d])
            if exp:
                parts.append(units[exp])
            started, zero = True, False
        elif started:
            zero = True
    out = ''.join(parts)
    if not fin and out.startswith('一十'):
        out = out[1:]
    return out


def _roman(n):
    out = ''
    for value, sym in _ROMAN:
        while n >= value:
            out += sym
            n -= value
    return out


def _letters(n):
    out = ''
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out = chr(ord('a') + rem) + out
    return out


def _fmt_num(n, fmt):
    """Render one counter in the numbering format Word asked for."""
    fmt = (fmt or 'decimal').strip()
    if fmt in ('decimal', 'decimalHalfWidth'):
        return str(n)
    if fmt == 'decimalZero':
        return '%02d' % n
    if fmt in ('decimalFullWidth', 'decimalFullWidth2'):
        return ''.join(chr(0xFF10 + int(c)) for c in str(n))
    if fmt in ('decimalEnclosedCircle', 'decimalEnclosedCircleChinese'):
        return _CIRCLED[n - 1] if 1 <= n <= len(_CIRCLED) else str(n)
    if fmt == 'lowerLetter':
        return _letters(n)
    if fmt == 'upperLetter':
        return _letters(n).upper()
    if fmt == 'lowerRoman':
        return _roman(n)
    if fmt == 'upperRoman':
        return _roman(n).upper()
    if fmt == 'chineseLegalSimplified':
        return _cn_num(n, fin=True)
    if fmt == 'ideographTraditional':
        return _STEMS[n - 1] if 1 <= n <= len(_STEMS) else _cn_num(n)
    if fmt == 'ideographZodiac':
        return _ZODIAC[n - 1] if 1 <= n <= len(_ZODIAC) else _cn_num(n)
    if fmt in ('chineseCounting', 'chineseCountingThousand', 'taiwaneseCounting',
               'taiwaneseCountingThousand', 'japaneseCounting',
               'koreanCounting', 'koreanDigital', 'ideographDigital',
               'numberInDash', 'taiwaneseDigital'):
        return _cn_num(n)
    if fmt in ('none', 'bullet'):
        return ''
    return str(n)


_SYMBOL_GLYPHS = {0xF0B7: '•', 0xF0A7: '▪', 0xF0A8: '◆', 0xF0D8: '➢',
                  0xF0FC: '✓', 0xF06C: '●', 0xF06E: '■', 0xF075: '◆',
                  0xF076: '❖', 0xF0E0: '→'}


def _bullet_label(text):
    """A bullet glyph that survives in Markdown (Symbol-font codes mapped)."""
    out = []
    for ch in text or '':
        code = ord(ch)
        if 0xF000 <= code <= 0xF0FF:       # Symbol / Wingdings private use area
            out.append(_SYMBOL_GLYPHS.get(code, '•'))
        else:
            out.append(ch)
    return ''.join(out)


class Numbering(object):
    """List numbering from ``word/numbering.xml``.

    Word stores the list labels only as a template (``w:lvlText`` such as
    ``%1、``) plus counters, so the numbers a reader sees have to be rebuilt:
    one counter per (list, level), reset for the levels below the current one.
    """

    def __init__(self, z):
        self.levels = {}                   # abstractNumId -> {ilvl: level dict}
        self.nums = {}                     # numId -> (abstractNumId, overrides)
        self.counters = {}                 # abstractNumId -> {ilvl: count}
        self._parse(z)

    def _parse(self, z):
        try:
            root = ET.fromstring(z.read('word/numbering.xml'))
        except (KeyError, ET.ParseError):
            return
        for an in root.findall(_NS_W + 'abstractNum'):
            aid = an.get(_NS_W + 'abstractNumId')
            if aid is None:
                continue
            lvls = {}
            for lvl in an.findall(_NS_W + 'lvl'):
                ilvl = int(lvl.get(_NS_W + 'ilvl') or 0)
                lvls[ilvl] = _dx_level(lvl, ilvl)
            self.levels[aid] = lvls
        for num in root.findall(_NS_W + 'num'):
            nid = num.get(_NS_W + 'numId')
            ref = num.find(_NS_W + 'abstractNumId')
            aid = ref.get(_NS_W + 'val') if ref is not None else None
            overrides = {}
            for ov in num.findall(_NS_W + 'lvlOverride'):
                ilvl = int(ov.get(_NS_W + 'ilvl') or 0)
                start = ov.find(_NS_W + 'startOverride')
                entry = {}
                if start is not None:
                    try:
                        entry['start'] = int(start.get(_NS_W + 'val'))
                    except (TypeError, ValueError):
                        pass
                lvl = ov.find(_NS_W + 'lvl')
                if lvl is not None:
                    entry['level'] = _dx_level(lvl, ilvl)
                overrides[ilvl] = entry
            if nid is not None:
                self.nums[nid] = (aid, overrides)

    def prefix(self, p):
        """The label ("1、", "（2）", "一、") this paragraph starts with."""
        numpr = p.find(_NS_W + 'pPr/' + _NS_W + 'numPr')
        if numpr is None:
            return ''
        nid_el = numpr.find(_NS_W + 'numId')
        nid = nid_el.get(_NS_W + 'val') if nid_el is not None else None
        if not nid or nid == '0' or nid not in self.nums:
            return ''
        il_el = numpr.find(_NS_W + 'ilvl')
        try:
            ilvl = int(il_el.get(_NS_W + 'val')) if il_el is not None else 0
        except (TypeError, ValueError):
            ilvl = 0
        aid, overrides = self.nums[nid]
        lvls = self.levels.get(aid) or {}
        lvl = dict(lvls.get(ilvl) or {'start': 1, 'fmt': 'decimal',
                                      'text': '%1.', 'suff': 'tab'})
        override = overrides.get(ilvl) or {}
        lvl.update(override.get('level') or {})
        if 'start' in override:
            lvl['start'] = override['start']

        fmt = (lvl.get('fmt') or 'decimal').strip()
        label = ''
        if fmt == 'bullet':
            # a bullet has no counter, so it must not disturb the numbering
            label = _bullet_label(lvl.get('text'))
            return label + (' ' if label and
                            (lvl.get('suff') or 'tab') != 'nothing' else '')
        if fmt == 'none':
            return ''

        start = lvl.get('start', 1)
        ctr = self.counters.setdefault(aid, {})
        ctr[ilvl] = max(ctr.get(ilvl, start - 1) + 1, start)
        for deeper in [k for k in ctr if k > ilvl]:
            del ctr[deeper]                 # a new parent restarts its children

        def sub(match):
            level = int(match.group(1)) - 1
            value = ctr.get(level)
            if value is None:
                value = (lvls.get(level) or {}).get('start', 1)
            level_fmt = (lvls.get(level) or {}).get('fmt') or 'decimal'
            if lvl.get('legal'):            # w:isLgl -> arabic numerals
                level_fmt = 'decimal'
            return _fmt_num(value, level_fmt)

        label = re.sub(r'%([1-9])', sub, lvl.get('text') or '')
        if label and (lvl.get('suff') or 'tab') != 'nothing':
            label += ' '
        return label


def _dx_level(lvl, ilvl):
    """One ``w:lvl`` definition as a plain dict."""
    def val(tag, default=None):
        el = lvl.find(_NS_W + tag)
        return el.get(_NS_W + 'val') if el is not None else default

    def num(tag, default):
        try:
            return int(val(tag, default))
        except (TypeError, ValueError):
            return default

    return {'start': num('start', 1),
            'fmt': val('numFmt', 'decimal'),
            'text': val('lvlText', ''),
            'suff': val('suff', 'tab'),
            'legal': val('isLgl') not in (None, '0', 'false'),
            'restart': num('lvlRestart', ilvl)}


def _dx_para_text(p):
    out = []
    _dx_text(p, out)
    # a no-break space is a space, exactly as in the .doc reader
    return ''.join(out).replace('\xa0', ' ')


def _dx_numbered(p, numbering):
    """Paragraph text with the list label Word would draw in front of it."""
    text = _dx_para_text(p)
    if numbering is None or not text.strip():
        return text
    return numbering.prefix(p) + text


def _dx_cell_lines(el, numbering=None):
    """Text lines of a table cell; a nested table becomes bar-joined lines."""
    lines = []
    for child in el:
        tag = child.tag
        if tag == _NS_W + 'p':
            lines.append(_dx_numbered(child, numbering))
        elif tag == _NS_W + 'tbl':
            for row in child.findall(_NS_W + 'tr'):
                texts = []
                for tc in row.findall(_NS_W + 'tc'):
                    # keep paragraph breaks inside a nested cell: esc_cell turns
                    # them into <br>, while cells are separated with a bar
                    cell = '\n'.join(
                        x for x in _dx_cell_lines(tc, numbering) if x.strip())
                    if cell.strip():
                        texts.append(cell.strip())
                if texts:
                    lines.append(' ｜ '.join(texts))
        elif tag == _NS_W + 'sdt':
            content = child.find(_NS_W + 'sdtContent')
            if content is not None:
                lines.extend(_dx_cell_lines(content, numbering))
    return lines


def _dx_images(el):
    """Relationship ids of the pictures drawn inside *el*."""
    ids = []
    for blip in el.iter(_NS_A + 'blip'):
        rid = blip.get(_NS_R + 'embed')
        if rid:
            ids.append(rid)
    for data in el.iter(_NS_V + 'imagedata'):
        rid = data.get(_NS_R + 'id')
        if rid:
            ids.append(rid)
    return ids


def _dx_styles(z):
    """styleId -> style name (``Heading1`` -> ``Heading 1``)."""
    out = {}
    try:
        root = ET.fromstring(z.read('word/styles.xml'))
    except (KeyError, ET.ParseError):
        return out
    for style in root.findall(_NS_W + 'style'):
        sid = style.get(_NS_W + 'styleId')
        name = style.find(_NS_W + 'name')
        if not sid:
            continue
        out[sid] = ((name.get(_NS_W + 'val') if name is not None else None)
                    or sid)
    return out


def _dx_rels(z):
    """rId -> part name inside the package."""
    out = {}
    try:
        root = ET.fromstring(z.read('word/_rels/document.xml.rels'))
    except (KeyError, ET.ParseError):
        return out
    for rel in root:
        rid = rel.get('Id')
        target = rel.get('Target') or ''
        if not rid or rel.get('TargetMode') == 'External':
            continue
        target = target.lstrip('/')
        out[rid] = target if target.startswith('word/') else 'word/' + target
    return out


def _dx_walk(parent, styles, rels, z, blocks, images, numbering=None):
    """Turn the child elements of *parent* into blocks."""
    for child in parent:
        tag = child.tag
        if tag == _NS_W + 'p':
            ps = child.find(_NS_W + 'pPr/' + _NS_W + 'pStyle')
            sid = ps.get(_NS_W + 'val') if ps is not None else ''
            blocks.append({'kind': 'p',
                           'text': _dx_numbered(child, numbering),
                           'style': styles.get(sid, sid or '')})
            for rid in _dx_images(child):
                target = rels.get(rid)
                if not target:
                    continue
                try:
                    blob = z.read(target)
                except KeyError:
                    continue
                images.append(blob)
                blocks.append({'kind': 'image', 'index': len(images) - 1})
        elif tag == _NS_W + 'tbl':
            rows = []
            for tr in child.findall(_NS_W + 'tr'):
                cells = []
                for tc in tr.findall(_NS_W + 'tc'):
                    props = tc.find(_NS_W + 'tcPr')
                    vmerge = props.find(_NS_W + 'vMerge') if props is not None \
                        else None
                    span = props.find(_NS_W + 'gridSpan') if props is not None \
                        else None
                    try:
                        span_n = int(span.get(_NS_W + 'val')) if span is not None \
                            else 1
                    except (TypeError, ValueError):
                        span_n = 1
                    cells.append({
                        'text': '\n'.join(_dx_cell_lines(tc, numbering)),
                        # a vMerge cell without val="restart" continues the cell
                        # written in the row above
                        'vmerge': vmerge is not None
                                  and vmerge.get(_NS_W + 'val') != 'restart',
                        'span': max(1, span_n),
                    })
                rows.append(cells)
            width = max((sum(c['span'] for c in r) for r in rows), default=0)
            blocks.append({'kind': 'table', 'rows': rows, 'cols': width})
        elif tag == _NS_W + 'sdt':
            gallery = ''
            for g in child.iter(_NS_W + 'docPartGallery'):
                gallery = (g.get(_NS_W + 'val') or '').strip()
            if gallery.lower().startswith(('table of contents', '目录')):
                continue                   # the generated TOC: headings cover it
            content = child.find(_NS_W + 'sdtContent')
            if content is not None:
                _dx_walk(content, styles, rels, z, blocks, images, numbering)
        else:
            _dx_walk(child, styles, rels, z, blocks, images, numbering)


def docx_blocks(path):
    """(blocks, image blobs) read from a .docx package."""
    with zipfile.ZipFile(path) as z:
        styles = _dx_styles(z)
        rels = _dx_rels(z)
        numbering = Numbering(z)
        root = ET.fromstring(z.read('word/document.xml'))
        body = root.find(_NS_W + 'body')
        blocks, images = [], []
        if body is not None:
            _dx_walk(body, styles, rels, z, blocks, images, numbering)
    return blocks, images


def _is_docx(path):
    with open(path, 'rb') as fh:
        return fh.read(2) == b'PK'


# --------------------------------------------------------------------------
# Markdown rendering
# --------------------------------------------------------------------------

HEADING_RE = re.compile(r'^heading\s*([1-9])$', re.I)


def heading_level(style):
    """Markdown heading level implied by the paragraph style (0 = body)."""
    if not style:
        return 0
    s = style.strip()
    compact = s.replace(' ', '')
    if compact.lower().startswith('toc'):
        return -1                              # "TOC 标题" caption: drop
    if compact.startswith('目录'):
        m = re.search(r'(\d+)', compact)
        return (int(m.group(1)) + 1) if m else 2
    if s in ('标题', 'Title', 'title'):
        return 1
    if s.startswith('标题') and 'Char' not in s:
        m = re.search(r'(\d+)', s)
        return (int(m.group(1)) + 1) if m else 1
    m = HEADING_RE.match(s)
    if m:
        lvl = int(m.group(1))
        return lvl + 1
    return 0


def para_text(p):
    return p['text']


#: what a cell shows when it only exists because the cell above/left of it is
#: merged across (Markdown has no row/column spans, so the region is made
#: explicit in text instead -- and a merged continuation stays distinguishable
#: from a cell that is simply empty in the source)
MERGED_ABOVE = '（同上）'
MERGED_LEFT = '（同左）'


def esc_cell(text):
    """One table cell: blank lines dropped, lines joined with ``<br>``."""
    lines = []
    for line in text.split('\n'):
        line = re.sub(r'[ \t]+', ' ', line).strip()
        if line:
            # escape before joining, so the inserted <br> stays intact
            lines.append(line.replace('|', '\\|').replace('<', '\\<'))
    return ' <br>'.join(lines)


def esc_body(text):
    return text.replace('<', '\\<')


def is_row_end(doc, q):
    """True for a row-terminating (fTtp) cell paragraph."""
    if not q['cell']:
        return False
    return doc.has_tdef(q) or q['itap'] == 0


def build_blocks(doc):
    """Group paragraphs into body paragraphs and tables."""
    paras = doc.paragraphs()
    n = len(paras)
    blocks = []
    i = 0
    while i < n:
        p = paras[i]
        if not p['in_table']:
            blocks.append({'kind': 'p', 'para': p})
            i += 1
            continue
        rows, cur, pending, nested, holders = [], [], [], [], []
        while i < n and paras[i]['in_table']:
            q = paras[i]
            if q['itap'] >= 2:                 # paragraph of a nested table
                if doc.has_tdef(q):            # nested row end
                    texts = [t for t in nested if t.strip()]
                    nested = []
                    if texts:
                        ph = {'text': '', 'nested': texts}
                        holders.append(ph)
                        pending.append(ph)
                else:
                    nested.append(para_text(q))
                i += 1
                continue
            if q['cell']:
                if is_row_end(doc, q):
                    rows.append({'cells': cur, 'end': q})
                    cur, pending = [], []
                else:
                    cur.append({'extra': pending, 'para': q})
                    pending = []
            else:
                pending.append(q)              # extra paragraph of a cell
            i += 1
        if cur:
            rows.append({'cells': cur, 'end': None})

        # A nested table cannot be expressed in Markdown: flatten it to one
        # line per nested row, cells separated by a full-width bar.  The column
        # count is the most common cell count of those rows.
        if holders:
            counts = {}
            for ph in holders:
                k = len(ph['nested'])
                counts[k] = counts.get(k, 0) + 1
            ncols = max(counts, key=lambda k: (counts[k], k))
            for ph in holders:
                texts = ph['nested']
                if ncols > 1 and len(texts) >= ncols:
                    cells = texts[:ncols - 1] + ['\n'.join(texts[ncols - 1:])]
                else:
                    cells = texts
                ph['text'] = ' ｜ '.join(cells)

        cols = max((len(r['cells']) for r in rows), default=0)
        blocks.append({'kind': 'table', 'rows': rows, 'cols': cols})
    return blocks


def rows_to_text(rows, fill_merged):
    """Rows of cell records -> rows of cell strings.

    A cell spanning several columns is expanded into as many cells as it
    covers, so the columns of a row stay aligned with the table grid.  When
    *fill_merged* is set, the cells that only exist because of a merge say so
    in words instead of staying blank.
    """
    out = []
    for row in rows:
        cells = []
        for cell in row:
            text = cell['text']
            if fill_merged and cell.get('vmerge'):
                text = MERGED_ABOVE
            cells.append(text)
            for _ in range(cell.get('span', 1) - 1):
                cells.append(MERGED_LEFT if fill_merged else '')
        out.append(cells)
    return out


def cell_text(cell):
    parts = [para_text(x) for x in cell['extra'] if para_text(x).strip()]
    parts.append(para_text(cell['para']))
    return '\n'.join(parts)


def render_table(block):
    grid = [list(r) for r in block['rows']]
    cols = block['cols'] or max((len(r) for r in grid), default=0)
    cols = max(cols, max((len(r) for r in grid), default=0))
    if not cols:
        return []
    grid = [r[:cols] + [''] * (cols - len(r)) for r in grid]
    if not any(x.strip() for x in grid[0]):
        grid.insert(0, [''] * cols)
    lines = ['| ' + ' | '.join(esc_cell(c) for c in grid[0]) + ' |',
             '| ' + ' | '.join(['---'] * cols) + ' |']
    for cells in grid[1:]:
        lines.append('| ' + ' | '.join(esc_cell(c) for c in cells) + ' |')
    return lines


def mark_merged_doc(rows):
    """Flag the cells that continue a vertically merged cell.

    ``.doc`` keeps that information in the TC80 array of the table definition,
    which some producers (these files included) do not write where the spec
    says, so it is inferred from the text instead: an empty cell whose column
    holds content further up is a merge continuation.  On the six documents in
    ``tests/data/`` this agrees with the OOXML ``w:vMerge`` flags of the
    matching ``.docx`` files on every cell (74 merges, no false positives).
    """
    texts = [[cell_text(c) for c in r['cells']] for r in rows]
    for r in range(1, len(rows)):
        for c in range(len(rows[r]['cells'])):
            if texts[r][c].strip():
                continue
            for above in range(r - 1, -1, -1):
                if c >= len(rows[above]['cells']):
                    break
                if texts[above][c].strip():
                    rows[r]['cells'][c]['vmerge'] = True
                    break


def _normalise_doc_blocks(doc, fill_merged=False):
    """Flatten the .doc block structure into the shape the renderer wants."""
    out = []
    for b in build_blocks(doc):
        if b['kind'] == 'table':
            mark_merged_doc(b['rows'])
            rows = [[{'text': cell_text(c), 'vmerge': c.get('vmerge', False)}
                     for c in r['cells']] for r in b['rows']]
            out.append({'kind': 'table',
                        'rows': rows_to_text(rows, fill_merged),
                        'cols': b['cols']})
        else:
            p = b['para']
            out.append({'kind': 'p', 'text': para_text(p),
                        'style': p['style']})
    return out


# 编号节标题的样子：`一、适用团队` / `1、流程图`。首段护栏（A1）据此判断"这段
# 到底是文档标题还是第一节标题"。判据与 `headings.py` 的编号链投票一致：短、不带
# 句读 —— 标题短，句子长。
_CN_HEAD_LABEL = re.compile(r'^([一二三四五六七八九十]+)\s*[、．]')
_AR_HEAD_LABEL = re.compile(r'^[0-9]{1,2}\s*[、．]')
_HEAD_TAIL = ('。', '；', ';', '，', ',', '：', ')', '）')


def numbered_family(text):
    """`'cn'`（一、二、…）/ `'arabic'`（1、2、…）/ `None`。"""
    t = (text or '').strip()
    if _CN_HEAD_LABEL.match(t):
        return 'cn'
    if _AR_HEAD_LABEL.match(t):
        return 'arabic'
    return None


def looks_like_numbered_heading(text):
    t = (text or '').strip()
    m = _CN_HEAD_LABEL.match(t) or _AR_HEAD_LABEL.match(t)
    if not m:
        return False
    body = t[m.end():].strip()
    return bool(body) and len(body) <= 20 and body[-1] not in _HEAD_TAIL


def has_numbered_sibling(blocks, text):
    """同族编号段在全文里是否还有别的（`一、` 存在才敢认定它不是标题）。"""
    fam = numbered_family(text)
    if not fam:
        return False
    n = sum(1 for b in blocks
            if b.get('kind') == 'p' and numbered_family(b.get('text')) == fam)
    return n >= 2


def render_markdown(blocks, image_name=None, legacy_png=False,
                    first_para_guard=False):
    """Blocks -> Markdown text.

    *legacy_png* keeps the .doc behaviour of placing the extracted流程图 right
    after the paragraph whose text mentions it; .docx pictures already arrive
    as ``image`` blocks at their real position.
    """
    md, prev_blank, image_used = [], True, False
    first = True
    for b in blocks:
        if b['kind'] == 'image':
            if not image_name:                 # e.g. a WMF object we cannot use
                continue
            md.append('')
            md.append('![流程图](<%s>)' % image_name)
            md.append('')
            prev_blank = True
            image_used = True
            continue
        if b['kind'] == 'table':
            lines = render_table(b)
            if lines:
                if not prev_blank:
                    md.append('')
                md.extend(lines)
                md.append('')
                prev_blank = True
            continue
        text = b['text']
        style = b['style']
        stripped = text.strip()
        level = heading_level(style)
        if not stripped or stripped == '目录':
            continue
        if first and not md:
            # the first real paragraph is the document title, whatever style it
            # was given (some files tag it with a TOC style by mistake)
            # A1 护栏：老文档常把 `一、适用团队` 写在首段 —— 那时它是**节标题**，
            # 抬成 `#` 会把后面的 `二、`…`七、` 全变成编号孤儿（结构审计判不可信）。
            if not (first_para_guard and looks_like_numbered_heading(stripped)
                    and has_numbered_sibling(blocks, stripped)):
                md.append('# ' + stripped)
                md.append('')
                prev_blank = True
                first = False
                continue
            # 守卫命中：不当标题，继续走下面的样式/条目判定（当节标题或正文）
            first = False
        if level == -1:                        # "TOC 标题" (the 目录 caption)
            continue
        if level:
            md.append('')
            md.append('#' * level + ' ' + stripped)
            md.append('')
            prev_blank = True
            continue
        if not prev_blank:
            md.append('')
        md.append(esc_body(text).replace('\n', '  \n').rstrip())
        prev_blank = False
        if legacy_png and image_name and not image_used \
                and '流程图' in stripped:
            md.append('')
            md.append('![流程图](<%s>)' % image_name)
            md.append('')
            prev_blank = True
            image_used = True
    if legacy_png and image_name and not image_used:
        md.append('')
        md.append('![流程图](<%s>)' % image_name)
        md.append('')

    while md and not md[-1].strip():
        md.pop()
    out = []
    for line in md:
        if not line.strip() and (not out or not out[-1].strip()):
            continue
        out.append(line.rstrip())
    return '\n'.join(out) + '\n'


def convert(path, out_path, image_name, fill_merged=False):
    """Convert one .doc or .docx file, write the Markdown, return its text."""
    picture = None
    if _is_docx(path):
        blocks, images = docx_blocks(path)
        for blob in images:
            if blob[:4] == _PNG_MAGIC:
                picture = blob
                break
        for block in blocks:                   # tables carry cell records
            if block['kind'] == 'table':
                block['rows'] = rows_to_text(block['rows'], fill_merged)
        text = render_markdown(blocks, image_name if picture else None)
    else:
        doc = Doc(path)
        blocks = _normalise_doc_blocks(doc, fill_merged)
        picture = doc.png()
        text = render_markdown(blocks, image_name if picture else None,
                               legacy_png=True)
    if picture and image_name:
        with open(os.path.join(os.path.dirname(out_path) or '.', image_name),
                  'wb') as fh:
            fh.write(picture)
    with open(out_path, 'w', encoding='utf-8') as fh:
        fh.write(text)
    return text


def main(argv):
    outdir = None
    fill_merged = False
    args = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ('-o', '--out'):
            outdir = argv[i + 1]
            i += 2
            continue
        if a in ('-m', '--fill-merged'):
            fill_merged = True
            i += 1
            continue
        if a in ('-h', '--help'):
            print(__doc__)
            return 0
        args.append(a)
        i += 1
    if not args:
        print(__doc__)
        return 2
    for path in args:
        stem = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(outdir or os.path.dirname(path) or '.', stem + '.md')
        image_name = stem + '-流程图.png'
        out = convert(path, out_path, image_name, fill_merged)
        print('%s -> %s (%d bytes)' % (path, out_path, len(out)))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
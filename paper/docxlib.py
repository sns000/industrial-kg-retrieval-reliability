"""Build the IEEE A4 Word paper inside the supplied conference template.

Keeps the template's styles, numbering, section breaks, page setup, headers and footers.
Only the body content is replaced. Table values come from the experiment's result files.
"""
import json, os, re, shutil, zipfile
from xml.sax.saxutils import escape

TPL = '/home/claude/word/tpl'                      # unpacked template (converted from the .doc)
OUT_DIR = 'build'


tpl = open(f'{TPL}/word/document.xml', encoding='utf8').read()
paras = re.findall(r'<w:p[ >].*?</w:p>', tpl, re.S)
head = tpl[:tpl.index('<w:body>') + len('<w:body>')]
final_sect = tpl[tpl.rindex('<w:sectPr'):tpl.rindex('</w:body>')]
sect_paras = [p for p in paras if '<w:sectPr' in p]
# template order: [0] title section, [1] author section (3 col), [2] spacer section (3 col), [3] body (2 col)
title_spacers = paras[1:3]
author_sect = sect_paras[1].replace('<w:cols w:num="3" w:space="720" w:equalWidth="true" w:sep="false"></w:cols>',
                                    '<w:cols w:num="1" w:space="720" w:equalWidth="true" w:sep="false"></w:cols>')
assert author_sect != sect_paras[1]
spacer_para = paras[paras.index(sect_paras[1]) + 1]
body_sect = sect_paras[3]

# ------------------------------------------------------------------ inline markup -> runs
TAG = re.compile(r'(<i>|</i>|<b>|</b>|<sub>|</sub>|<sup>|</sup>|<sym:[0-9A-F]{4}>|<br/>|<tab/>)')
def runs(text, base=''):
    out, i, b, va = [], False, False, None
    for tok in TAG.split(text):
        if not tok: continue
        if tok == '<i>': i = True; continue
        if tok == '</i>': i = False; continue
        if tok == '<b>': b = True; continue
        if tok == '</b>': b = False; continue
        if tok == '<sub>': va = 'subscript'; continue
        if tok == '<sup>': va = 'superscript'; continue
        if tok in ('</sub>', '</sup>'): va = None; continue
        rpr = base + ('<w:b/><w:bCs/>' if b else '') + ('<w:i/><w:iCs/>' if i else '') + (f'<w:vertAlign w:val="{va}"/>' if va else '')
        if tok == '<br/>': out.append(f'<w:r><w:rPr>{rpr}</w:rPr><w:br/></w:r>'); continue
        if tok == '<tab/>': out.append(f'<w:r><w:rPr>{rpr}</w:rPr><w:tab/></w:r>'); continue
        if tok.startswith('<sym:'):
            out.append(f'<w:r><w:rPr>{rpr}</w:rPr><w:sym w:font="Symbol" w:char="{tok[5:9]}"/></w:r>'); continue
        out.append(f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(tok)}</w:t></w:r>')
    return ''.join(out)

def P(style, text, ppr_extra='', rbase=''):
    return f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{ppr_extra}<w:rPr></w:rPr></w:pPr>{runs(text, rbase)}</w:p>'
def body(text): return P('BodyText', text)
def h1(text): return P('Heading1', text)
def h2(text): return P('Heading2', text, '<w:ind w:hanging="0" w:start="0"/>')
def h5(text): return P('Heading5', text)
def bullet(text): return P('bulletlist', text, '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="3"/></w:numPr>')
def ref(text): return P('references', text, '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="5"/></w:numPr><w:ind w:hanging="354" w:start="354" w:end="0"/>')
def tablehead(text): return P('tablehead', text, '<w:keepNext/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="7"/></w:numPr><w:ind w:hanging="0" w:start="0"/>')
def figcaption(text): return P('figurecaption', text, '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="6"/></w:numPr>')
def tablefoot(text, num=4): return P('tablefootnote', text, f'<w:numPr><w:ilvl w:val="0"/><w:numId w:val="{num}"/></w:numPr>')
TNR = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
def equation(expr, n):
    return P('equation', f'<tab/>{expr}<tab/>({n})', rbase=TNR)

# ------------------------------------------------------------------ tables (template border and style conventions)
BORDER = ''.join(f'<w:{s} w:val="single" w:sz="2" w:space="0" w:color="000000"/>' for s in ('top', 'start', 'bottom', 'end'))
def cell(text, w, style, jc=None, span=1, bold=False, keep=True):
    jcx = ('<w:keepNext/>' if keep else '') + (f'<w:jc w:val="{jc}"/>' if jc else '')
    gs = f'<w:gridSpan w:val="{span}"/>' if span > 1 else ''
    t = f'<b>{text}</b>' if bold else text
    return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{gs}<w:tcBorders>{BORDER}</w:tcBorders><w:vAlign w:val="center"/></w:tcPr>'
            f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{jcx}<w:rPr></w:rPr></w:pPr>{runs(t)}</w:p></w:tc>')
def table(widths, rows, mar=108):
    """rows: list of (kind, cells). kind in head, sub, body. cells: list of (text, jc, span, bold)."""
    total = sum(widths)
    x = (f'<w:tbl><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/><w:tblInd w:w="0" w:type="dxa"/>'
         f'<w:tblLayout w:type="fixed"/><w:tblCellMar><w:top w:w="0" w:type="dxa"/><w:start w:w="{mar}" w:type="dxa"/>'
         f'<w:bottom w:w="0" w:type="dxa"/><w:end w:w="{mar}" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>'
         + ''.join(f'<w:gridCol w:w="{w}"/>' for w in widths) + '</w:tblGrid>')
    for ri, (kind, cells) in enumerate(rows):
        trpr = '<w:trPr><w:tblHeader w:val="true"/><w:trHeight w:val="240" w:hRule="atLeast"/><w:cantSplit w:val="true"/></w:trPr>' if kind == 'head' \
            else '<w:trPr><w:trHeight w:val="200" w:hRule="atLeast"/><w:cantSplit w:val="true"/></w:trPr>'
        x += f'<w:tr>{trpr}'; ci = 0
        for text, jc, span, bold in cells:
            w = sum(widths[ci:ci + span]); ci += span
            style = {'head': 'tablecolhead', 'sub': 'tablecolsubhead', 'body': 'tablecopy'}[kind]
            x += cell(text, w, style, jc, span, bold, keep=(ri < len(rows) - 1))
        x += '</w:tr>'
    return x + '</w:tbl>'
def C(text, jc='center', span=1, bold=False): return (text, jc, span, bold)

# ------------------------------------------------------------------ floating full-width text box (template: "use a text box to insert a graphic")
TEXT_W_EMU = 10092 * 635
_id = [100]
DIST_T = 137160
def textbox(inner_xml, height_emu):
    _id[0] += 1; n = _id[0]
    return (f'<w:r><mc:AlternateContent><mc:Choice Requires="wps"><w:drawing>'
            f'<wp:anchor distT="{DIST_T}" distB="0" distL="0" distR="0" simplePos="0" relativeHeight="{251658240 + n}" behindDoc="0" locked="0" layoutInCell="1" allowOverlap="0">'
            f'<wp:simplePos x="0" y="0"/><wp:positionH relativeFrom="margin"><wp:align>center</wp:align></wp:positionH>'
            f'<wp:positionV relativeFrom="margin"><wp:align>bottom</wp:align></wp:positionV>'
            f'<wp:extent cx="{TEXT_W_EMU}" cy="{height_emu}"/><wp:effectExtent l="0" t="0" r="0" b="0"/><wp:wrapTopAndBottom/>'
            f'<wp:docPr id="{n}" name="Text Box {n}"/><wp:cNvGraphicFramePr/>'
            f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingShape">'
            f'<wps:wsp><wps:cNvSpPr txBox="1"/><wps:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{TEXT_W_EMU}" cy="{height_emu}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></wps:spPr>'
            f'<wps:txbx><w:txbxContent>{inner_xml}</w:txbxContent></wps:txbx>'
            f'<wps:bodyPr rot="0" vert="horz" wrap="square" lIns="0" tIns="0" rIns="0" bIns="0" anchor="t" anchorCtr="0"><a:noAutofit/></wps:bodyPr>'
            f'</wps:wsp></a:graphicData></a:graphic></wp:anchor></w:drawing></mc:Choice></mc:AlternateContent></w:r>')
def picture(rid, cx, cy, name, descr='Figure'):
    _id[0] += 1; n = _id[0]
    return (f'<w:p><w:pPr><w:pStyle w:val="Normal"/><w:keepNext/><w:spacing w:before="0" w:after="80"/><w:jc w:val="center"/><w:rPr></w:rPr></w:pPr><w:r><w:rPr></w:rPr><w:drawing>'
            f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
            f'<wp:docPr id="{n}" name="{name}" descr="{escape(descr)}"/>'
            f'<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="{n}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
            f'</a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')
def with_float(text, float_run):
    """Body paragraph that also anchors a floating text box."""
    return f'<w:p><w:pPr><w:pStyle w:val="BodyText"/><w:rPr></w:rPr></w:pPr>{float_run}{runs(text)}</w:p>'


// Generates the master-thesis draft (docx) from chapters/*.md.
//
//   node build_thesis.js "Master Thesis - Albanian Autocorrect (DRAFT).docx"
//   powershell -File finalize_docx.ps1        (fills the table of contents / lists)
//
// Needs `npm i docx@8.5.0` (not saved in the repo) and figures/*.png
// (python docs/thesis/make_figures.py).  The text lives in chapters/*.md, the
// bibliography in refs.json.  Markdown subset understood by this script:
//
//   # / ## / ###            headings (a `#` heading starts a new page)
//   **bold**  *italic*  `code`
//   [@key] or [@a; @b]      numbered citation(s), numbered in order of first use
//   [#fig:x]  [#tab:x]      cross-reference -> "Figure 3" / "Table 2"
//   ![Caption](file.png){#fig:x width=560}          figure with numbered caption
//   Table: Caption {#tab:x}                         table caption, followed by
//   widths: 20,40,40                                optional relative widths and
//   | a | b |                                       pipe rows (first row = header)
//   - item / 1. item        lists          $$ formula $$    numbered equation
//   ``` ... ```             code listing   > NOTE: text     author note
//
// Files: 00_*.md = front matter (before the table of contents), 9*.md = appendices
// (after the bibliography), everything else = numbered chapters.
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, BorderStyle, ShadingType, ImageRun, LevelFormat, Footer, PageNumber, NumberFormat,
  TableOfContents, StyleLevel, HeightRule, VerticalAlign, TabStopType,
} = require("docx");
const fs = require("fs");
const path = require("path");

const HERE = __dirname;
const BLUE = "0F4761";        // heading colour of the faculty layout
const COVER_BLUE = "00367A";
const NOTE = "7A3E00";
const FONT = "Times New Roman";
const CONTENT_W = 9026;       // A4 width minus 1-inch margins, in twentieths of a point

const META = {
  title: "Building an Albanian Autocorrect System",
  candidate: "Altin Abdurahmani",
  mentor: "Prof. Dr. Arbana Kadriu",
  place: "Tetovo",
  date: "November, 2026",
};

/* ------------------------------------------------------------------ registry */
const refs = JSON.parse(fs.readFileSync(path.join(HERE, "refs.json"), "utf8"));
const citeOrder = [];                      // keys in order of first citation
const labels = {};                         // "fig:x" -> "Figure 3"
const counters = { fig: 0, tab: 0, eq: 0 };

function citeNumber(key) {
  if (!(key in refs)) throw new Error(`unknown citation key: ${key}`);
  let i = citeOrder.indexOf(key);
  if (i < 0) { citeOrder.push(key); i = citeOrder.length - 1; }
  return i + 1;
}

const CHAPTERS = fs.readdirSync(path.join(HERE, "chapters")).filter((f) => f.endsWith(".md")).sort();
const readChapter = (f) => fs.readFileSync(path.join(HERE, "chapters", f), "utf8").replace(/\r\n/g, "\n");

// pass 1: number figures and tables in document order so that forward references work
for (const f of CHAPTERS) {
  for (const line of readChapter(f).split("\n")) {
    let m = line.match(/^!\[.*\]\(.*\)\{#(fig:[\w-]+)/);
    if (m) labels[m[1]] = `Figure ${++counters.fig}`;
    m = line.match(/^Table: .*\{#(tab:[\w-]+)\}\s*$/);
    if (m) labels[m[1]] = `Table ${++counters.tab}`;
  }
}

/* ------------------------------------------------------------------ inline text */
function inline(text, base = {}) {
  const runs = [];
  const parts = text.split(/(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[@[^\]]+\]|\[#[^\]]+\])/);
  for (const part of parts) {
    if (!part) continue;
    if (part.startsWith("**")) runs.push(new TextRun({ ...base, text: part.slice(2, -2), bold: true }));
    else if (part.startsWith("*")) runs.push(new TextRun({ ...base, text: part.slice(1, -1), italics: true }));
    else if (part.startsWith("`")) runs.push(new TextRun({ ...base, text: part.slice(1, -1), font: "Courier New", size: (base.size || 22) - 2 }));
    else if (part.startsWith("[@")) {
      const nums = part.slice(1, -1).split(";").map((k) => citeNumber(k.trim().replace(/^@/, "")));
      runs.push(new TextRun({ ...base, text: nums.map((n) => `[${n}]`).join(", ") }));
    } else if (part.startsWith("[#")) {
      const key = part.slice(2, -1);
      if (!(key in labels)) throw new Error(`unknown label: ${key}`);
      runs.push(new TextRun({ ...base, text: labels[key] }));
    } else runs.push(new TextRun({ ...base, text: part }));
  }
  return runs;
}

/* ------------------------------------------------------------------ block builders */
const para = (text, opts = {}) => new Paragraph({ children: inline(text), alignment: AlignmentType.JUSTIFIED, ...opts });
const heading = (text, level) => new Paragraph({
  text, heading: [HeadingLevel.HEADING_1, HeadingLevel.HEADING_2, HeadingLevel.HEADING_3][level - 1],
  pageBreakBefore: level === 1,
});
const note = (text) => new Paragraph({
  children: [new TextRun({ text: "✎ Author note — " + text, italics: true, color: NOTE, size: 19 })],
  indent: { left: 300 }, spacing: { before: 60, after: 160 },
  border: { left: { style: BorderStyle.SINGLE, size: 12, color: NOTE, space: 10 } },
});
const codeLine = (t, last) => new Paragraph({
  children: [new TextRun({ text: t || " ", font: "Courier New", size: 17 })],
  spacing: { before: 0, after: last ? 160 : 0, line: 240 }, alignment: AlignmentType.LEFT,
  shading: { type: ShadingType.CLEAR, color: "auto", fill: "F2F2F2" }, keepNext: !last,
});

function figure(caption, file, width, label) {
  const buf = fs.readFileSync(path.join(HERE, "figures", file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);          // PNG IHDR
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 40 },
      children: [new ImageRun({ data: buf, transformation: { width, height: Math.round((width * h) / w) }, type: "png" })] }),
    new Paragraph({ style: "FigureCaption", children: inline(`${labels[label]}. ${caption}`, { italics: true, size: 19, color: "404040" }) }),
  ];
}

function table(caption, label, rows, widths) {
  const n = rows[0].length;
  const rel = widths && widths.length === n ? widths : Array(n).fill(1);
  const total = rel.reduce((a, b) => a + b, 0);
  const w = rel.map((x) => Math.round((CONTENT_W * x) / total));
  const cell = (text, i, header, first) => new TableCell({
    width: { size: w[i], type: WidthType.DXA },
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    shading: header ? { type: ShadingType.CLEAR, color: "auto", fill: BLUE } : first ? { type: ShadingType.CLEAR, color: "auto", fill: "EEF3F8" } : undefined,
    children: [new Paragraph({ alignment: AlignmentType.LEFT, spacing: { before: 0, after: 0 },
      children: inline(text, { size: 19, bold: header, color: header ? "FFFFFF" : undefined }) })],
  });
  const out = [];
  if (caption) out.push(new Paragraph({ style: "TableCaption", keepNext: true,
    children: inline(`${labels[label]}. ${caption}`, { italics: true, size: 19, color: "404040" }) }));
  out.push(new Table({
    width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: w,
    rows: rows.map((r, ri) => new TableRow({ tableHeader: ri === 0, cantSplit: true,
      children: r.map((c, i) => cell(c, i, ri === 0, i === 0)) })),
  }));
  out.push(new Paragraph({ text: "", spacing: { before: 0, after: 60 } }));
  return out;
}

/* ------------------------------------------------------------------ markdown -> blocks */
function renderMarkdown(src) {
  const out = [];
  const lines = src.split("\n");
  let i = 0;
  const isBlockStart = (l) => /^(#{1,3} |- |\d+\. |> NOTE:|```|\$\$|!\[|Table: |widths: |\|)/.test(l);
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    let m;
    if ((m = line.match(/^(#{1,3}) (.*)$/))) { out.push(heading(m[2], m[1].length)); i++; continue; }
    if (line.startsWith("> NOTE:")) { out.push(note(line.slice(7).trim())); i++; continue; }
    if (line.startsWith("```")) {
      const code = [];
      for (i++; i < lines.length && !lines[i].startsWith("```"); i++) code.push(lines[i]);
      i++;
      code.forEach((c, k) => out.push(codeLine(c, k === code.length - 1)));
      continue;
    }
    if ((m = line.match(/^\$\$ (.*) \$\$$/))) {
      out.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 100, after: 140 },
        tabStops: [{ type: TabStopType.RIGHT, position: CONTENT_W }],
        children: [...inline(m[1], { italics: true }), new TextRun({ text: `\t(${++counters.eq})` })] }));
      i++; continue;
    }
    if ((m = line.match(/^!\[(.*)\]\((.*)\)\{#(fig:[\w-]+)(?: width=(\d+))?\}$/))) {
      out.push(...figure(m[1], m[2], Number(m[4] || 560), m[3])); i++; continue;
    }
    if (line.startsWith("Table: ") || line.startsWith("widths: ") || line.startsWith("|")) {
      let caption = null, label = null, widths = null;
      if ((m = line.match(/^Table: (.*) \{#(tab:[\w-]+)\}\s*$/))) { caption = m[1]; label = m[2]; i++; }
      if (lines[i].startsWith("widths: ")) { widths = lines[i].slice(8).split(",").map(Number); i++; }
      const rows = [];
      for (; i < lines.length && lines[i].startsWith("|"); i++) {
        if (/^\|[\s:|-]+\|$/.test(lines[i])) continue;                 // |---|---| separator
        rows.push(lines[i].replace(/^\|/, "").replace(/\|\s*$/, "").split("|").map((c) => c.trim()));
      }
      out.push(...table(caption, label, rows, widths));
      continue;
    }
    if (/^(- |\d+\. )/.test(line)) {
      const ordered = /^\d+\. /.test(line);
      const re = ordered ? /^\d+\. / : /^- /;
      while (i < lines.length && re.test(lines[i])) {
        let text = lines[i].replace(re, "");
        for (i++; i < lines.length && /^ {2,}\S/.test(lines[i]); i++) text += " " + lines[i].trim();
        out.push(new Paragraph({ children: inline(text), alignment: AlignmentType.JUSTIFIED,
          numbering: { reference: ordered ? "numbers" : "bullets", level: 0 }, spacing: { before: 40, after: 40 } }));
      }
      continue;
    }
    let text = line;                                                      // ordinary paragraph
    for (i++; i < lines.length && lines[i].trim() && !isBlockStart(lines[i]); i++) text += " " + lines[i].trim();
    out.push(para(text));
  }
  return out;
}

/* ------------------------------------------------------------------ cover and title page */
const white = (text, size, opts = {}) => new TextRun({ text, color: "FFFFFF", size, font: "Arial", ...opts });
const centred = (children, after = 0, before = 0) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before, after }, children });
const none = { style: BorderStyle.NONE, size: 0, color: "auto" };
const noBorders = { top: none, bottom: none, left: none, right: none };
const noTableBorders = { ...noBorders, insideHorizontal: none, insideVertical: none };
const plainCell = (children, width) => new TableCell({ width: { size: width, type: WidthType.DXA }, borders: noBorders, children });

function coverPage() {
  const logo = fs.readFileSync(path.join(HERE, "figures", "seeu_logo.png"));
  const names = (lines, align) => lines.map((t) => new Paragraph({ alignment: align, spacing: { before: 60, after: 60 }, children: [white(t, 13)] }));
  const header = new Table({
    width: { size: 10800, type: WidthType.DXA }, columnWidths: [4300, 1400, 5100], alignment: AlignmentType.CENTER, borders: noTableBorders,
    rows: [new TableRow({ children: [
      plainCell(names(["UNIVERSITETI I EVROPËS JUGLINDORE", "УНИВЕРЗИТЕТ НА ЈУГОИСТОЧНА ЕВРОПА", "SOUTH EAST EUROPEAN UNIVERSITY"], AlignmentType.CENTER), 4300),
      plainCell([centred([new ImageRun({ data: logo, transformation: { width: 58, height: 58 }, type: "png" })])], 1400),
      plainCell(names(["FAKULTETI I SHKENCAVE DHE TEKNOLOGJIVE BASHKËKOHORE", "ФАКУЛТЕТ ЗА СОВРЕМЕНИ НАУКИ И ТЕХНОЛОГИИ", "FACULTY OF CONTEMPORARY SCIENCES AND TECHNOLOGIES"], AlignmentType.LEFT), 5100),
    ] })],
  });
  const who = (label, name) => [
    new Paragraph({ spacing: { before: 0, after: 80 }, children: [white(label, 26, { font: FONT })] }),
    new Paragraph({ spacing: { before: 0, after: 0 }, children: [white(name, 26, { font: FONT })] }),
  ];
  const people = new Table({
    width: { size: 9600, type: WidthType.DXA }, columnWidths: [5400, 4200], alignment: AlignmentType.CENTER, borders: noTableBorders,
    rows: [new TableRow({ children: [plainCell(who("CANDIDATE:", META.candidate), 5400), plainCell(who("MENTOR:", META.mentor), 4200)] })],
  });
  const page = new Table({
    width: { size: 11906, type: WidthType.DXA }, columnWidths: [11906], borders: noTableBorders,
    rows: [new TableRow({ height: { value: 16780, rule: HeightRule.EXACT }, children: [new TableCell({
      width: { size: 11906, type: WidthType.DXA }, borders: noBorders, verticalAlign: VerticalAlign.TOP,
      shading: { type: ShadingType.CLEAR, color: "auto", fill: COVER_BLUE },
      margins: { top: 500, bottom: 0, left: 500, right: 500 },
      children: [
        header,
        centred([white("POSTGRADUATE STUDIES – SECOND CYCLE", 32)], 0, 3300),
        centred([white("THESIS:", 36, { font: FONT })], 160, 2700),
        centred([white(META.title, 44, { font: FONT })], 1300),
        people,
      ],
    })] })],
  });
  return [page, new Paragraph({ spacing: { before: 0, after: 0, line: 20, lineRule: "exact" }, children: [new TextRun({ text: "", size: 2 })] })];
}

function titlePage() {
  const grey = (t) => centred([new TextRun({ text: t, size: 24, color: "595959", characterSpacing: 30 })], 500);
  return [
    centred([new TextRun({ text: META.title, size: 44 })], 900, 600),
    centred([new TextRun({ text: "Master Thesis", size: 40 })], 1500),
    centred([new TextRun({ text: META.candidate, size: 32 })], 1900),
    grey("Faculty of Contemporary Sciences and Technologies"),
    grey("South East European University"),
    grey(META.place),
    grey(META.date),
  ];
}

/* ------------------------------------------------------------------ assemble */
// Rendered in reading order, so that citation numbers follow first use.
const front = [], main = [], appendix = [];
for (const f of CHAPTERS) {
  const target = f.startsWith("00") ? front : f.startsWith("9") ? appendix : main;
  target.push(...renderMarkdown(readChapter(f)));
}

const listHeading = (t) => new Paragraph({ pageBreakBefore: true, spacing: { before: 0, after: 200 },
  children: [new TextRun({ text: t, size: 40, color: BLUE })] });
const lists = [
  listHeading("Table of Contents"),
  new TableOfContents("Update this field in Word (right-click → Update Field).", { hyperlink: true, headingStyleRange: "1-3" }),
  listHeading("List of Figures"),
  new TableOfContents("Update this field in Word.", { hyperlink: true, stylesWithLevels: [new StyleLevel("FigureCaption", 1)] }),
  listHeading("List of Tables"),
  new TableOfContents("Update this field in Word.", { hyperlink: true, stylesWithLevels: [new StyleLevel("TableCaption", 1)] }),
];

const bibliography = [heading("Bibliography", 1), ...citeOrder.map((key, i) => new Paragraph({
  alignment: AlignmentType.LEFT, indent: { left: 560, hanging: 560 }, spacing: { before: 60, after: 60 },
  tabStops: [{ type: TabStopType.LEFT, position: 560 }],
  children: [new TextRun({ text: `[${i + 1}]\t` }), ...inline(refs[key])],
}))];
const unused = Object.keys(refs).filter((k) => !citeOrder.includes(k));
if (unused.length) console.warn("references never cited (left out):", unused.join(", "));

const footer = () => new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
  children: [new TextRun({ children: [PageNumber.CURRENT], color: "2E74B5", size: 20 })] })] });
const A4 = { width: 11906, height: 16838 };
const pageOf = (margin, pageNumbers) => ({ page: { size: A4, margin: { top: margin, bottom: margin, left: margin, right: margin }, pageNumbers } });

const doc = new Document({
  creator: META.candidate, title: META.title, description: "Master thesis draft",
  features: { updateFields: true },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 260 } } } }] },
    { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 300 } } } }] },
  ] },
  styles: {
    default: { document: { run: { font: FONT, size: 22 }, paragraph: { spacing: { before: 120, after: 120, line: 240 } } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { size: 40, color: BLUE }, paragraph: { spacing: { before: 0, after: 200 }, keepNext: true } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { size: 32, color: BLUE }, paragraph: { spacing: { before: 280, after: 100 }, keepNext: true } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { size: 28, color: BLUE }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true } },
      { id: "FigureCaption", name: "FigureCaption", basedOn: "Normal", next: "Normal", paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 0, after: 200 } } },
      { id: "TableCaption", name: "TableCaption", basedOn: "Normal", next: "Normal", paragraph: { alignment: AlignmentType.LEFT, spacing: { before: 160, after: 60 } } },
    ],
  },
  sections: [
    { properties: pageOf(0), children: coverPage() },
    { properties: pageOf(1440, { start: 1, formatType: NumberFormat.LOWER_ROMAN }), footers: { default: footer() },
      children: [...titlePage(), ...front, ...lists] },
    { properties: pageOf(1440, { start: 1, formatType: NumberFormat.DECIMAL }), footers: { default: footer() },
      children: [...main, ...bibliography, ...appendix] },
  ],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(process.argv[2], buf);
  console.log(`wrote ${process.argv[2]} (${buf.length} bytes): ${counters.fig} figures, ${counters.tab} tables, ${citeOrder.length} references`);
});

// docx_olustur.js - rapor_verisi.json (bloklar) -> .docx
// Kullanım: node rapor/docx_olustur.js rapor/rapor_verisi.json IP2_GMM_EM_Teknik_Rapor.docx
// Gerekli: npm paketi "docx" (npm install docx)
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType,
  ShadingType, AlignmentType, ImageRun, LevelFormat, Footer, PageNumber, BorderStyle,
  TableOfContents, PageBreak,
} = require("docx");

const [, , girdi, cikti] = process.argv;
const veri = JSON.parse(fs.readFileSync(girdi, "utf8"));
const kok = path.resolve(path.dirname(girdi), "..");

const FONT = "Calibri";
const SAYFA_GENISLIK = 11906, KENAR = 1134; // A4, 2 cm
const ICERIK = SAYFA_GENISLIK - 2 * KENAR;   // 9638 DXA
const KENARLIK = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };

// **kalın** işaretini koşulara çevirir (alt çizgi dosya adlarında geçtiği için italik desteklenmez)
function kosular(metin, temel = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*)/g;
  let son = 0, m;
  while ((m = re.exec(metin)) !== null) {
    if (m.index > son) out.push(new TextRun({ text: metin.slice(son, m.index), ...temel }));
    const t = m[0];
    out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...temel }));
    son = m.index + t.length;
  }
  if (son < metin.length) out.push(new TextRun({ text: metin.slice(son), ...temel }));
  return out;
}

function tablo(b) {
  const n = b.basliklar.length;
  const oran = b.genislikler || Array(n).fill(1);
  const top = oran.reduce((a, c) => a + c, 0);
  const gen = oran.map((o) => Math.floor((ICERIK * o) / top));
  gen[n - 1] += ICERIK - gen.reduce((a, c) => a + c, 0);
  const hucre = (metin, i, baslik) => new TableCell({
    width: { size: gen[i], type: WidthType.DXA },
    shading: baslik ? { type: ShadingType.CLEAR, color: "auto", fill: "DCE8F7" } : undefined,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    borders: { top: KENARLIK, bottom: KENARLIK, left: KENARLIK, right: KENARLIK },
    children: [new Paragraph({
      spacing: { before: 0, after: 0 },
      alignment: i > 0 && b.sayisal ? AlignmentType.RIGHT : AlignmentType.LEFT,
      children: kosular(String(metin), { size: 18, bold: baslik || undefined }),
    })],
  });
  return new Table({
    width: { size: ICERIK, type: WidthType.DXA },
    columnWidths: gen,
    rows: [
      new TableRow({ tableHeader: true, children: b.basliklar.map((h, i) => hucre(h, i, true)) }),
      ...b.satirlar.map((s) => new TableRow({ children: s.map((h, i) => hucre(h, i, false)) })),
    ],
  });
}

const cocuklar = [];
for (const b of veri.bloklar) {
  switch (b.tur) {
    case "baslik":
      cocuklar.push(new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun(b.metin)] }));
      break;
    case "altbaslik":
      cocuklar.push(new Paragraph({ alignment: AlignmentType.LEFT, spacing: { after: 60 },
        children: kosular(b.metin, { color: "595959", size: 22 }) }));
      break;
    case "h1":
      cocuklar.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(b.metin)] }));
      break;
    case "h2":
      cocuklar.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(b.metin)] }));
      break;
    case "p":
      cocuklar.push(new Paragraph({ children: kosular(b.metin) }));
      break;
    case "denklem":
      cocuklar.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 60 },
        children: [new TextRun({ text: b.metin, font: "Cambria Math", size: 21 })] }));
      break;
    case "kod":
      for (const satir of b.satirlar)
        cocuklar.push(new Paragraph({ spacing: { before: 0, after: 0 }, indent: { left: 360 },
          children: [new TextRun({ text: satir, font: "Consolas", size: 18 })] }));
      cocuklar.push(new Paragraph({ spacing: { after: 60 }, children: [] }));
      break;
    case "madde":
      for (const m of b.maddeler)
        cocuklar.push(new Paragraph({ numbering: { reference: "madde", level: 0 }, children: kosular(m) }));
      break;
    case "tablo":
      if (b.baslik) cocuklar.push(new Paragraph({ keepNext: true, spacing: { before: 120, after: 60 },
        children: kosular(b.baslik, { bold: true, size: 20 }) }));
      cocuklar.push(tablo(b));
      if (b.not) cocuklar.push(new Paragraph({ spacing: { before: 40, after: 160 },
        children: kosular(b.not, { size: 17, color: "595959" }) }));
      else cocuklar.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
      break;
    case "sekil": {
      const dosya = path.join(kok, b.dosya);
      const buf = fs.readFileSync(dosya);
      const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
      const gen = Math.round((b.genislik_oran || 1) * 640);
      cocuklar.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true,
        children: [new ImageRun({ type: "png", data: buf, transformation: { width: gen, height: Math.round(gen * h / w) } })] }));
      cocuklar.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
        children: kosular(b.aciklama, { size: 18, color: "404040" }) }));
      break;
    }
    case "sayfa_sonu":
      cocuklar.push(new Paragraph({ children: [new PageBreak()] }));
      break;
    case "icindekiler":
      cocuklar.push(new TableOfContents("İçindekiler", { hyperlink: true, headingStyleRange: "1-2" }));
      break;
    default:
      throw new Error("bilinmeyen blok: " + b.tur);
  }
}

const doc = new Document({
  creator: veri.yazar || "",
  title: veri.baslik || "",
  styles: {
    default: { document: { run: { font: FONT, size: 22 }, paragraph: { spacing: { after: 120, line: 276 } } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal",
        run: { font: FONT, size: 36, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 0, after: 120 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true, color: "1F3864" },
        paragraph: { spacing: { before: 300, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, color: "2F5496" },
        paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "madde", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  features: { updateFields: true },
  sections: [{
    properties: { page: { size: { width: SAYFA_GENISLIK, height: 16838 },
      margin: { top: KENAR, bottom: KENAR, left: KENAR, right: KENAR } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "808080" })] })] }) },
    children: cocuklar,
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(cikti, buf); console.log("yazıldı:", cikti); });

import fs from "node:fs/promises";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const [input, output] = process.argv.slice(2);
const { sheet: name, columns, rows } = JSON.parse(await fs.readFile(input, "utf8"));
const book = Workbook.create({ defaultFont: "Helvetica Neue" });
const sheet = book.worksheets.add(name);
sheet.showGridLines = false;

const grid = sheet.getRangeByIndexes(0, 0, rows.length + 1, columns.length);
grid.writeValues([columns, ...rows]);
grid.format.font = { size: 10, color: "#24374B" };
grid.format.verticalAlignment = "center";
if (rows.length) {
  const table = sheet.tables.add(grid.address.split("!").at(-1), true, "ApplicantRanking");
  table.style = "TableStyleLight1";
  table.showFilterButton = true;
  table.showBandedRows = false;
}

const header = sheet.getRangeByIndexes(0, 0, 1, columns.length);
header.format.fill = "#173753";
header.format.font = { size: 10, bold: true, color: "#FFFFFF" };
header.format.horizontalAlignment = "center";
header.format.wrapText = true;
header.format.rowHeight = 31;
columns.forEach((column, index) => {
  const width = column === "代理机构" ? 54 : Math.max(11, column.length * 2 + 3);
  sheet.getRangeByIndexes(0, index, rows.length + 1, 1).format.columnWidth = width;
  if (!rows.length) return;
  const body = sheet.getRangeByIndexes(1, index, rows.length, 1);
  if (column === "综合分") body.setNumberFormat("0.00");
  if (["收缩调整差", "最大客户占比"].includes(column)) body.setNumberFormat("0.0%");
  if (column === "客户分散度") body.setNumberFormat("0.00");
  if (column.endsWith("升降") || column === "案量变化") body.setNumberFormat("+0;-0;0");
});
sheet.freezePanes.freezeRows(1);

const result = await SpreadsheetFile.exportXlsx(book);
await result.save(output);
if (process.env.RANKING_PREVIEW) {
  const preview = await book.render({ sheetName: name, range: "A1:I12", scale: 1, format: "png" });
  await fs.writeFile(process.env.RANKING_PREVIEW, new Uint8Array(await preview.arrayBuffer()));
}

// Render the report to PDF: node docs/report/build_pdf.js "$PWD/docs/report/phase3_report.html" "$PWD/docs/report/phase3_report.pdf"
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage();
  await p.goto('file://' + process.argv[2]);
  await p.pdf({ path: process.argv[3], format: 'A4', preferCSSPageSize: true, printBackground: true });
  await b.close();
})();

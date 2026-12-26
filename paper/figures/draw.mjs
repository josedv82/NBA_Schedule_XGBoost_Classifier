// Draws figure1.jsx to figure15.jsx as SVG files, in the light colours of the PDF.
import fs from 'fs';
import React from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {transformSync} from 'esbuild';

const colour = {'text-primary': '#1d2422', 'text-secondary': '#5d6762', 'chart-categorical-1': '#1f5f95', 'chart-status-critical': '#b83a2a',
  'chart-muted': '#a8aaa2', 'chart-grid': '#e8e7e1', 'chart-axis': '#a7aaa3', 'surface-1': '#ffffff'};
const claude = {Visualize: ({sources, children}) => children({
  ...Object.fromEntries(Object.entries(sources).map(([k, v]) => [k, v.data])), datum: () => ({})})};

for (let n = 1; n <= 15; n++) {
  const source = fs.readFileSync(`figure${n}.jsx`, 'utf8').replace('export default', 'return');
  const js = transformSync(`(function () { ${source} })`, {loader: 'jsx'}).code;
  const Figure = new Function('React', 'claude', `return ${js.trim().replace(/;$/, '')}`)(React, claude)();
  const svg = renderToStaticMarkup(React.createElement(Figure))
    .replace(/var\(--cds-([a-z0-9-]+)\)/g, (_, name) => colour[name])
    .replace('<svg ', '<svg xmlns="http://www.w3.org/2000/svg" font-family="Inter, Helvetica, Arial, sans-serif" ');
  fs.writeFileSync(`figure${n}.svg`, svg);
}
console.log('figure1.svg to figure15.svg written');

// Lucide v1.8.0 icon data (ISC). Attribution: icons/LUCIDE-LICENSE.txt.
const icons = {
  'key-round': [['circle', {cx: '16.5', cy: '7.5', r: '5.5'}], ['path', {d: 'm21 2-2 2M12.6 11.4 2 22v-4l3-3h3v-3h3'}]],
  'chevron-left': [['path', {d: 'm15 18-6-6 6-6'}]],
  'chevron-right': [['path', {d: 'm9 18 6-6-6-6'}]],
  'refresh-cw': [['path', {d: 'M21 12a9 9 0 1 1-2.6-6.4M21 3v6h-6'}]],
  copy: [['rect', {width: '14', height: '14', x: '8', y: '8', rx: '2'}], ['path', {d: 'M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2'}]],
  'messages-square': [['path', {d: 'M16 10a2 2 0 0 1-2 2H6.828a2 2 0 0 0-1.414.586l-2.202 2.202A.71.71 0 0 1 2 14.286V4a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z'}], ['path', {d: 'M20 9a2 2 0 0 1 2 2v10.286a.71.71 0 0 1-1.212.502l-2.202-2.202A2 2 0 0 0 17.172 19H10a2 2 0 0 1-2-2v-1'}]],
  'list-checks': [['path', {d: 'M13 5h8'}], ['path', {d: 'M13 12h8'}], ['path', {d: 'M13 19h8'}], ['path', {d: 'm3 17 2 2 4-4'}], ['path', {d: 'm3 7 2 2 4-4'}]],
  'file-text': [['path', {d: 'M6 22a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h8a2.4 2.4 0 0 1 1.704.706l3.588 3.588A2.4 2.4 0 0 1 20 8v12a2 2 0 0 1-2 2z'}], ['path', {d: 'M14 2v5a1 1 0 0 0 1 1h5'}], ['path', {d: 'M10 9H8'}], ['path', {d: 'M16 13H8'}], ['path', {d: 'M16 17H8'}]],
  'arrow-down': [['path', {d: 'M12 5v14'}], ['path', {d: 'm19 12-7 7-7-7'}]],
  activity: [['path', {d: 'M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 2.18a.25.25 0 0 0-.48 0l-2.35 8.36A2 2 0 0 1 4.49 12H2'}]],
  square: [['rect', {width: '18', height: '18', x: '3', y: '3', rx: '2'}]],
  monitor: [['rect', {width: '20', height: '14', x: '2', y: '3', rx: '2'}], ['path', {d: 'M8 21h8'}], ['path', {d: 'M12 17v4'}]],
  'rotate-ccw': [['path', {d: 'M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8'}], ['path', {d: 'M3 3v5h5'}]],
  'book-open': [['path', {d: 'M12 7v14'}], ['path', {d: 'M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4 4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3z'}]],
  'external-link': [['path', {d: 'M15 3h6v6'}], ['path', {d: 'M10 14 21 3'}], ['path', {d: 'M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6'}]],
};

export function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  for (const [key, value] of Object.entries({width: 18, height: 18, viewBox: '0 0 24 24', fill: 'none',
    stroke: 'currentColor', 'stroke-width': 1.8, 'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'aria-hidden': 'true'})) svg.setAttribute(key, value);
  for (const [tag, attrs] of icons[name] ?? []) {
    const node = document.createElementNS(svg.namespaceURI, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    svg.append(node);
  }
  return svg;
}

export function mountIcons() {
  for (const el of document.querySelectorAll('[data-icon]')) el.replaceChildren(icon(el.dataset.icon));
}

(() => {
  "use strict";
  const SAFE_URL = /^(https?:|mailto:)/i;

  function appendInline(parent, source) {
    const pattern = /(\*\*[^*]+\*\*|~~[^~]+~~|\*[^*\n]+\*|_[^_\n]+_|\x60[^`\n]+\x60|!?\[[^\]]+\]\([^)]+\))/g;
    let cursor = 0, match;
    while ((match = pattern.exec(source))) {
      if (match.index > cursor) parent.append(document.createTextNode(source.slice(cursor, match.index)));
      const token = match[0];
      let node = null;
      if (token.startsWith("`")) {
        node = document.createElement("code");
        node.textContent = token.slice(1, -1);
      } else if (token.startsWith("**")) {
        node = document.createElement("strong"); node.textContent = token.slice(2, -2);
      } else if (token.startsWith("~~")) {
        node = document.createElement("del"); node.textContent = token.slice(2, -2);
      } else if (token.startsWith("*") || token.startsWith("_")) {
        node = document.createElement("em"); node.textContent = token.slice(1, -1);
      } else {
        const link = token.match(/^(!?)\[([^\]]+)\]\(([^)]+)\)$/);
        if (link && !link[1]) {
          let url;
          try { url = new URL(link[3], window.location.href); } catch { url = null; }
          if (url && SAFE_URL.test(url.protocol)) {
            node = document.createElement("a");
            node.href = url.href; node.textContent = link[2];
            node.target = "_blank"; node.rel = "noopener noreferrer";
          }
        }
      }
      parent.append(node || document.createTextNode(token));
      cursor = pattern.lastIndex;
    }
    if (cursor < source.length) parent.append(document.createTextNode(source.slice(cursor)));
  }

  function addCode(parent, code, language) {
    const shell = document.createElement("div"); shell.className = "code-shell";
    const head = document.createElement("div"); head.className = "code-head";
    const label = document.createElement("span"); label.textContent = language || "code";
    const copy = document.createElement("button"); copy.type = "button"; copy.className = "code-copy"; copy.textContent = "コピー";
    copy.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(code); copy.textContent = "コピーしました"; }
      catch { copy.textContent = "コピーできません"; }
      window.setTimeout(() => { copy.textContent = "コピー"; }, 1500);
    });
    head.append(label, copy);
    const pre = document.createElement("pre");
    const codeNode = document.createElement("code");
    if (language) codeNode.dataset.language = language;
    codeNode.textContent = code;
    pre.append(codeNode); shell.append(head, pre); parent.append(shell);
  }

  function renderMarkdown(target, markdown) {
    target.replaceChildren();
    const lines = String(markdown).replace(/\r\n?/g, "\n").split("\n");
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }
      const fence = line.match(/^\s*```\s*([\w.+-]*)\s*$/);
      if (fence) {
        const language = fence[1].slice(0, 24);
        i++; const code = [];
        while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) code.push(lines[i++]);
        if (i < lines.length) i++;
        addCode(target, code.join("\n"), language); continue;
      }
      if (/^\s*([-*_])\1\1+\s*$/.test(line)) { target.append(document.createElement("hr")); i++; continue; }
      const heading = line.match(/^\s{0,3}(#{1,6})\s+(.+)$/);
      if (heading) {
        const h = document.createElement("h" + heading[1].length); appendInline(h, heading[2].replace(/\s+#+\s*$/, "")); target.append(h); i++; continue;
      }
      if (/^\s*>/.test(line)) {
        const quote = document.createElement("blockquote");
        while (i < lines.length && /^\s*>/.test(lines[i])) {
          const p = document.createElement("p"); appendInline(p, lines[i++].replace(/^\s*>\s?/, "")); quote.append(p);
        }
        target.append(quote); continue;
      }
      if (/^\s*[-+*]\s+/.test(line) || /^\s*\d+[.)]\s+/.test(line)) {
        const ordered = /^\s*\d+[.)]\s+/.test(line);
        const list = document.createElement(ordered ? "ol" : "ul");
        while (i < lines.length && (ordered ? /^\s*\d+[.)]\s+/ : /^\s*[-+*]\s+/).test(lines[i])) {
          const li = document.createElement("li"); appendInline(li, lines[i++].replace(ordered ? /^\s*\d+[.)]\s+/ : /^\s*[-+*]\s+/, "")); list.append(li);
        }
        target.append(list); continue;
      }
      if (line.includes("|") && i + 1 < lines.length && /^\s*\|?\s*:?-{3,}/.test(lines[i + 1])) {
        const table = document.createElement("table");
        const parseCells = value => value.trim().replace(/^\||\|$/g, "").split("|").map(cell => cell.trim());
        const header = document.createElement("thead"), hr = document.createElement("tr");
        for (const cell of parseCells(line)) { const th = document.createElement("th"); appendInline(th, cell); hr.append(th); }
        header.append(hr); table.append(header); i += 2;
        const body = document.createElement("tbody");
        while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
          const tr = document.createElement("tr");
          for (const cell of parseCells(lines[i++])) { const td = document.createElement("td"); appendInline(td, cell); tr.append(td); }
          body.append(tr);
        }
        table.append(body); const wrap = document.createElement("div"); wrap.className = "table-wrap"; wrap.append(table); target.append(wrap); continue;
      }
      const paragraph = document.createElement("p");
      const parts = [];
      while (i < lines.length && lines[i].trim() && !/^\s*```/.test(lines[i]) && !/^\s{0,3}#{1,6}\s/.test(lines[i]) && !/^\s*>/.test(lines[i]) && !/^\s*([-+*]\s+|\d+[.)]\s+)/.test(lines[i])) parts.push(lines[i++]);
      appendInline(paragraph, parts.join("\n")); target.append(paragraph);
    }
  }

  window.AOI = window.AOI || {};
  window.AOI.renderMarkdown = renderMarkdown;
})();
"use strict";
(() => {
  const printButton = document.getElementById("print");
  printButton.hidden = false;
  printButton.addEventListener("click", () => window.print());
  for (const list of document.querySelectorAll(".listing")) {
    const tools = list.querySelector(".toolbar");
    const find = tools.querySelector("input");
    const select = tools.querySelector("select");
    const status = tools.querySelector("output");
    const notice = list.querySelector(".filter-state");
    const rows = [...list.querySelectorAll(".items > li")];
    const empty = list.querySelector(".none");
    const normalized = value => value.normalize("NFC").toLowerCase();
    const keys = new Map();
    function refresh() {
      const term = normalized(find.value.trim());
      let total = 0;
      for (const row of rows) {
        if (term && !keys.has(row)) {
          keys.set(row, normalized([row.dataset.tags, row.dataset.kind, row.textContent].join(" ")));
        }
        const visible = (!select.value || select.value === row.dataset.kind) &&
          (!term || keys.get(row).includes(term));
        row.hidden = !visible;
        if (visible) total += 1;
      }
      empty.hidden = total !== 0;
      status.textContent = total + " of " + rows.length + (rows.length === 1 ? " row" : " rows");
      notice.hidden = !term && !select.value;
      notice.textContent = "Filtered display · " + status.textContent + " · " +
        [find.value.trim(), select.value].filter(Boolean).join(" · ") +
        ". Totals refer to the full record.";
    }
    tools.hidden = false;
    find.addEventListener("input", refresh);
    select.addEventListener("change", refresh);
    tools.querySelector(".reset").addEventListener("click", () => {
      find.value = "";
      select.value = "";
      refresh();
      find.focus();
    });
    refresh();
  }
})();

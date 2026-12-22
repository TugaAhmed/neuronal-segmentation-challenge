const CSV_URL = "leaderboard.csv";

async function loadCSV() {
  const response = await fetch(CSV_URL, { cache: "no-store" });
  if (!response.ok) throw new Error("Failed to load leaderboard.csv");
  return parseCSV(await response.text());
}

// RFC-4180-compatible enough for quoted commas, escaped quotes and CRLF.
function parseCSV(text) {
  const rows = [];
  let row = [], field = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    if (quoted) {
      if (char === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (char === '"') quoted = false;
      else field += char;
    } else if (char === '"') quoted = true;
    else if (char === ",") { row.push(field); field = ""; }
    else if (char === "\n") {
      row.push(field); rows.push(row); row = []; field = "";
    } else if (char !== "\r") field += char;
  }
  if (field.length || row.length) { row.push(field); rows.push(row); }
  if (!rows.length) return [];
  const headers = rows.shift().map(value => value.trim());
  return rows.filter(values => values.some(value => value !== "")).map(values => {
    const item = {};
    headers.forEach((header, index) => item[header] = values[index] ?? "");
    return item;
  });
}

function renderTable(rows) {
  const tbody = document.querySelector("#leaderboard tbody");
  tbody.replaceChildren();

  if (!rows.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 6;
    td.className = "empty";
    td.textContent = "No scored submissions yet.";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  rows.forEach(row => {
    const tr = document.createElement("tr");
    const cells = [
      row.rank,
      row.team,
      row.model,
      Number(row.dice_loss).toFixed(4),
      row.submission_date,
    ];
    cells.forEach(value => {
      const td = document.createElement("td");
      td.textContent = value ?? "";
      tr.appendChild(td);
    });

    const submitterCell = document.createElement("td");
    if (row.submitter) {
      const link = document.createElement("a");
      link.href = `https://github.com/${encodeURIComponent(row.submitter)}`;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = row.submitter;
      submitterCell.appendChild(link);
    }
    tr.appendChild(submitterCell);
    tbody.appendChild(tr);
  });
}

function applyFilters(allRows) {
  const query = document.querySelector("#search").value.trim().toLowerCase();
  const sortBy = document.querySelector("#sortBy").value;

  const rows = allRows.filter(row =>
    `${row.team} ${row.model} ${row.description} ${row.submitter}`
      .toLowerCase().includes(query)
  );

  rows.sort((a, b) => {
    if (sortBy === "submission_date") {
      return (b.submission_date || "").localeCompare(a.submission_date || "");
    }
    if (sortBy === "team") return (a.team || "").localeCompare(b.team || "");
    return Number(a.dice_loss) - Number(b.dice_loss);
  });
  renderTable(rows);
}

(async function init() {
  const status = document.querySelector("#status");
  try {
    const rows = await loadCSV();
    // Initial CSV ranks reflect official score ordering. Recompute display ranks
    // after sorting/filtering so the visible rank is consistent with the view.
    document.querySelector("#search").addEventListener("input", () => applyFilters(rows));
    document.querySelector("#sortBy").addEventListener("change", () => applyFilters(rows));
    applyFilters(rows);
    status.textContent = `${rows.length} scored submission(s)`;
  } catch (error) {
    console.error(error);
    status.textContent = "Leaderboard could not be loaded.";
  }
})();

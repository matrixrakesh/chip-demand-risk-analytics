(function () {
  function initSliceChart(sliceData, selectId, svgId) {
    const selectEl = document.getElementById(selectId || "sliceSelect");
    const svg = document.getElementById(svgId || "sliceChart");
    if (!selectEl || !svg || !sliceData) return;

    function renderSlice(key) {
      const d = sliceData[key];
      if (!d) return;
      const W = 640, H = 310, padL = 58, padR = 18, padT = 22, padB = 34;
      const allVals = [...d.actual, ...d.champion, ...d.naive, ...d.random_forest];
      const minY = Math.min(...allVals) * 0.96;
      const maxY = Math.max(...allVals) * 1.04;
      const n = d.dates.length;
      const xPos = (i) => padL + (i / Math.max(n - 1, 1)) * (W - padL - padR);
      const yPos = (v) => H - padB - ((v - minY) / Math.max(maxY - minY, 1)) * (H - padT - padB);

      const makePath = (arr) =>
        arr.map((v, i) => `${i === 0 ? "M" : "L"}${xPos(i).toFixed(1)},${yPos(v).toFixed(1)}`).join(" ");

      let gridHtml = "";
      for (let k = 0; k <= 4; k++) {
        const val = minY + (k / 4) * (maxY - minY);
        const y = yPos(val).toFixed(1);
        gridHtml += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#223044" stroke-dasharray="3,3"/>`;
        gridHtml += `<text x="${padL - 8}" y="${Number(y) + 4}" fill="#94a3b8" font-size="11" text-anchor="end">${Math.round(val).toLocaleString()}</text>`;
      }
      const tickIdxs = [0, Math.floor((n - 1) / 2), n - 1];
      tickIdxs.forEach((idx) => {
        if (d.dates[idx]) {
          gridHtml += `<text x="${xPos(idx).toFixed(1)}" y="${H - 10}" fill="#94a3b8" font-size="11" text-anchor="middle">${d.dates[idx]}</text>`;
        }
      });

      svg.innerHTML =
        gridHtml +
        `<path d="${makePath(d.random_forest)}" fill="none" stroke="#f59e0b" stroke-width="1.8" opacity="0.85"/>` +
        `<path d="${makePath(d.naive)}" fill="none" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="4,3" opacity="0.85"/>` +
        `<path d="${makePath(d.champion)}" fill="none" stroke="#76b900" stroke-width="2.4"/>` +
        `<path d="${makePath(d.actual)}" fill="none" stroke="#ffffff" stroke-width="2.4"/>`;
    }

    selectEl.addEventListener("change", () => renderSlice(selectEl.value));
    renderSlice(selectEl.value);
  }

  window.initSliceChart = initSliceChart;
})();

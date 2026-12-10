/* Interactive widgets for the MPDD collab manual.
   Plain ES2019, no dependencies, works from file:// . */
(function () {
  "use strict";

  var D = window.MANUAL_DATA || {};
  var $ = function (sel, root) { return (root || document).querySelector(sel); };
  var $$ = function (sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); };

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function fmt(v, digits) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    return Number(v).toFixed(digits === undefined ? 2 : digits);
  }

  function pct(v) { return fmt(v, 2) + "%"; }

  /* ------------------------------------------------------------ theme */
  function initTheme() {
    var root = document.documentElement;
    var stored = null;
    try { stored = localStorage.getItem("mpdd-manual-theme"); } catch (err) { stored = null; }
    if (stored === "dark" || stored === "light") root.setAttribute("data-theme", stored);
    var button = $("#theme-toggle");
    if (button) {
      button.addEventListener("click", function () {
        var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
        root.setAttribute("data-theme", next);
        try { localStorage.setItem("mpdd-manual-theme", next); } catch (err) { /* file:// may block */ }
      });
    }
    var print = $("#print-button");
    if (print) print.addEventListener("click", function () { window.print(); });
  }

  /* ------------------------------------------------------------ toc / code */
  function initTocHighlight() {
    var links = $$(".toc-panel a[href^='#']");
    if (!links.length || !("IntersectionObserver" in window)) return;
    var map = {};
    links.forEach(function (link) {
      var id = decodeURIComponent(link.getAttribute("href").slice(1));
      var target = document.getElementById(id);
      if (target) map[id] = link;
    });
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        links.forEach(function (l) { l.classList.remove("is-current"); });
        var link = map[entry.target.id];
        if (link) link.classList.add("is-current");
      });
    }, { rootMargin: "-15% 0px -70% 0px", threshold: 0 });
    Object.keys(map).forEach(function (id) { observer.observe(document.getElementById(id)); });
  }

  function initCodeCopy() {
    $$("pre").forEach(function (pre) {
      var button = el("button", "copy-code", "复制");
      button.type = "button";
      button.addEventListener("click", function () {
        var code = pre.querySelector("code");
        var text = code ? code.innerText : pre.innerText;
        var done = function () {
          button.textContent = "已复制";
          window.setTimeout(function () { button.textContent = "复制"; }, 1400);
        };
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(done, function () { fallbackCopy(text, done); });
        } else {
          fallbackCopy(text, done);
        }
      });
      pre.appendChild(button);
    });
  }

  function fallbackCopy(text, done) {
    var area = el("textarea");
    area.value = text;
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    try { document.execCommand("copy"); done(); } catch (err) { /* ignore */ }
    document.body.removeChild(area);
  }

  /* ------------------------------------------------------------ accuracy */
  function initAccuracyTool() {
    var root = $("#accuracy-tool");
    if (!root || !D.accuracy) return;
    var classes = D.accuracy.classes;
    var models = D.accuracy.models;
    var settings = D.accuracy.settings.filter(function (s) { return s.main; });
    var state = { model: "all", prompt: "all", metric: "macro", selected: null };

    var modelSelect = $("#acc-model");
    var promptSelect = $("#acc-prompt");
    var metricButtons = $$("[data-metric]", root);

    models.forEach(function (m) {
      var option = el("option", null, m.label);
      option.value = m.key;
      modelSelect.appendChild(option);
    });
    modelSelect.value = "all";

    function filtered() {
      return settings.filter(function (s) {
        return (state.model === "all" || s.model === state.model) &&
          (state.prompt === "all" || s.prompt === state.prompt);
      });
    }

    function promptLabel(p) { return p === "direct" ? "直接提示" : "推理提示"; }

    function colorFor(value, scaleMax) {
      if (value === null || value === undefined) return "";
      if (value < 60) return "rgba(176,58,58,0.20)";
      var t = Math.max(0, Math.min(1, (value - 60) / (scaleMax - 60)));
      return "rgba(14,138,138," + (0.08 + t * 0.42).toFixed(3) + ")";
    }

    function renderMacro(rows) {
      var wrap = el("div");
      var table = el("table", "heat-table");
      var thead = el("thead");
      var hr = el("tr");
      hr.appendChild(el("th", null, "模型"));
      ["direct", "reasoning"].forEach(function (p) {
        if (state.prompt === "all" || state.prompt === p) hr.appendChild(el("th", null, promptLabel(p)));
      });
      thead.appendChild(hr);
      table.appendChild(thead);
      var tbody = el("tbody");
      var byKey = {};
      settings.forEach(function (s) { byKey[s.model + "|" + s.prompt] = s; });
      var shownModels = models.filter(function (m) { return state.model === "all" || m.key === state.model; });
      shownModels.forEach(function (m) {
        var tr = el("tr");
        var th = el("th", null, m.label);
        th.title = m.sub;
        tr.appendChild(th);
        ["direct", "reasoning"].forEach(function (p) {
          if (!(state.prompt === "all" || state.prompt === p)) return;
          var s = byKey[m.key + "|" + p];
          var td = el("td", "heat-cell");
          if (!s) { td.textContent = "—"; }
          else {
            var value = state.metric === "strict" ? s.strict_average : s.average;
            td.textContent = value === null || value === undefined ? "—" : fmt(value, 2);
            td.style.background = colorFor(value, 100);
            td.title = s.label + " · " + (state.metric === "strict" ? "strict 宏平均" : "宏平均");
            td.addEventListener("click", function () {
              $$(".heat-cell", root).forEach(function (c) { c.classList.remove("is-selected"); });
              td.classList.add("is-selected");
              showDetail(s);
            });
          }
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });
      table.appendChild(tbody);
      wrap.appendChild(table);
      return wrap;
    }

    function renderClass(rows) {
      var wrap = el("div");
      var table = el("table", "heat-table");
      var thead = el("thead");
      var hr = el("tr");
      hr.appendChild(el("th", null, "类别"));
      rows.forEach(function (s) {
        var th = el("th", null, s.label.replace(" / ", " · "));
        th.title = s.label;
        hr.appendChild(th);
      });
      thead.appendChild(hr);
      table.appendChild(thead);
      var tbody = el("tbody");
      classes.forEach(function (cls) {
        var tr = el("tr");
        tr.appendChild(el("th", null, cls));
        rows.forEach(function (s) {
          var row = s.classes[cls];
          var td = el("td", "heat-cell");
          td.textContent = fmt(row.anomaly, 1);
          td.style.background = colorFor(row.anomaly, 100);
          td.title = cls + " · " + s.label + "\n正常 " + fmt(row.normal_accuracy, 1) +
            "% (n=" + row.normal_n + ") / 异常 " + fmt(row.abnormal_accuracy, 1) +
            "% (n=" + row.abnormal_n + ")";
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });
      table.appendChild(tbody);
      wrap.appendChild(table);
      var note = el("p", "small muted",
        "单元格为该类「均衡准确率」=(正常准确率 + 异常准确率)/2；悬停看两半与样本数。");
      wrap.appendChild(note);
      return wrap;
    }

    function render() {
      var rows = filtered();
      var host = $("#acc-table");
      host.innerHTML = "";
      if (!rows.length) {
        host.appendChild(el("p", "muted", "当前筛选没有结果。"));
        return;
      }
      host.appendChild(state.metric === "class" ? renderClass(rows) : renderMacro(rows));
      $("#acc-detail").innerHTML = "";
      if (state.metric !== "class" && rows.length === 1) showDetail(rows[0]);
    }

    function showDetail(setting) {
      var host = $("#acc-detail");
      host.innerHTML = "";
      var head = el("p", "small");
      head.innerHTML = "<strong>" + setting.label + "</strong>　<span class='muted'>" +
        setting.max_pixels.toLocaleString() + " 像素 · 宏平均 " + fmt(setting.average, 2) +
        "% · strict " + (setting.strict_average === null ? "—" : fmt(setting.strict_average, 2) + "%") +
        "</span>";
      host.appendChild(head);
      var table = el("table");
      var thead = el("thead");
      var hr = el("tr");
      ["类别", "正常 n", "异常 n", "正常准确率", "异常准确率", "均衡准确率", "strict"].forEach(function (h) {
        hr.appendChild(el("th", null, h));
      });
      thead.appendChild(hr);
      table.appendChild(thead);
      var tbody = el("tbody");
      classes.forEach(function (cls) {
        var row = setting.classes[cls];
        var tr = el("tr");
        [cls, row.normal_n, row.abnormal_n, fmt(row.normal_accuracy, 1), fmt(row.abnormal_accuracy, 1),
          fmt(row.anomaly, 2), row.strict === null ? "—" : fmt(row.strict, 2)].forEach(function (v) {
          tr.appendChild(el("td", null, String(v)));
        });
        tbody.appendChild(tr);
      });
      table.appendChild(tbody);
      host.appendChild(table);
    }

    modelSelect.addEventListener("change", function () { state.model = modelSelect.value; render(); });
    promptSelect.addEventListener("change", function () { state.prompt = promptSelect.value; render(); });
    metricButtons.forEach(function (button) {
      button.addEventListener("click", function () {
        state.metric = button.getAttribute("data-metric");
        metricButtons.forEach(function (b) { b.classList.toggle("is-active", b === button); });
        render();
      });
    });
    render();
  }

  /* ------------------------------------------------------------ lora */
  function initLoraTool() {
    var root = $("#lora-tool");
    if (!root || !D.lora) return;
    var base = D.lora;
    var rank = $("#lora-rank");
    var target = $("#lora-target");
    var hidden = $("#lora-hidden");
    var inter = $("#lora-inter");
    var layers = $("#lora-layers");
    var rankValue = $("#lora-rank-value");

    rank.value = base.rank;
    hidden.value = base.hidden;
    inter.value = base.intermediate;
    layers.value = base.layers;
    target.value = "all";

    function compute() {
      var r = Number(rank.value);
      var H = Math.max(64, Number(hidden.value) || base.hidden);
      var I = Math.max(64, Number(inter.value) || base.intermediate);
      var L = Math.max(1, Number(layers.value) || base.layers);
      var kind = target.value;
      var perLayer = kind === "all" ? 11 * H + 3 * I : kind === "attn" ? 8 * H : 4 * H;
      var params = r * perLayer * L;
      var ratio = params / base.total_approx;
      var exact = kind === "all" && r === 16 && H === base.hidden && I === base.intermediate && L === base.layers;
      return { r: r, H: H, I: I, L: L, kind: kind, perLayer: r * perLayer, params: params, ratio: ratio, exact: exact };
    }

    function render() {
      var c = compute();
      rankValue.textContent = "r = " + c.r;
      $("#lora-params").textContent = c.params.toLocaleString("en-US");
      $("#lora-ratio").textContent = (c.ratio * 100).toFixed(2) + "%";
      $("#lora-perlayer").textContent = c.perLayer.toLocaleString("en-US");
      $("#lora-check").textContent = c.exact
        ? "✓ 与报告实测 33,030,144（0.74%）一致"
        : "≠ 报告锚点（r=16、all、H=2560、I=9728、L=36）";
      $("#lora-check").className = "status-line " + (c.exact ? "ok" : "");
    }

    [rank, target, hidden, inter, layers].forEach(function (node) {
      node.addEventListener("input", render);
      node.addEventListener("change", render);
    });
    render();
  }

  /* ------------------------------------------------------------ vram */
  function initVramTool() {
    var root = $("#vram-tool");
    if (!root || !D.vram) return;
    var data = D.vram;
    var slider = $("#vram-pixels");
    var label = $("#vram-pixels-value");
    var measured = data.measured.slice().sort(function (a, b) { return a.pixels - b.pixels; });

    function interpolate(x) {
      if (x <= measured[0].pixels) {
        return { point: measured[0], exact: x === measured[0].pixels, clamped: x !== measured[0].pixels };
      }
      if (x >= measured[measured.length - 1].pixels) {
        return { point: measured[measured.length - 1], exact: x === measured[measured.length - 1].pixels, clamped: x !== measured[measured.length - 1].pixels };
      }
      for (var i = 0; i < measured.length - 1; i++) {
        var a = measured[i], b = measured[i + 1];
        if (x >= a.pixels && x <= b.pixels) {
          var t = (x - a.pixels) / (b.pixels - a.pixels);
          return {
            point: {
              pixels: x,
              total: a.total + t * (b.total - a.total),
              alloc: a.alloc + t * (b.alloc - a.alloc),
              reserved: a.reserved + t * (b.reserved - a.reserved)
            },
            exact: false,
            clamped: false
          };
        }
      }
      return { point: measured[0], exact: false, clamped: false };
    }

    function render() {
      var x = Number(slider.value);
      label.textContent = x.toLocaleString("en-US") + " px";
      var result = interpolate(x);
      var p = result.point;
      $("#vram-total").textContent = Math.round(p.total).toLocaleString("en-US");
      $("#vram-alloc").textContent = Math.round(p.alloc).toLocaleString("en-US");
      $("#vram-reserved").textContent = Math.round(p.reserved).toLocaleString("en-US");
      var headroom = data.card_mib - p.total;
      $("#vram-headroom").textContent = Math.round(headroom).toLocaleString("en-US");
      var status = $("#vram-status");
      if (result.exact) {
        status.textContent = "该点是实测值（" + p.pixels.toLocaleString("en-US") + " 像素）。";
        status.className = "status-line ok";
      } else if (result.clamped) {
        status.textContent = "超出实测区间，显示最近的实测点，不是该像素数的测量结果。";
        status.className = "status-line bad";
      } else {
        status.textContent = "该点未实测：按两个实测点线性插值，仅用于理解趋势。";
        status.className = "status-line";
      }
    }

    slider.addEventListener("input", render);
    render();
  }

  /* ------------------------------------------------------------ grpo */
  function initGrpoTool() {
    var root = $("#grpo-tool");
    if (!root) return;
    var input = $("#grpo-rewards");
    var presets = $$("[data-preset]", root);
    var error = $("#grpo-error");

    function parse() {
      var parts = input.value.split(/[\s,;，；]+/).filter(Boolean);
      var values = parts.map(Number);
      if (!values.length || values.some(function (v) { return !Number.isFinite(v); })) return null;
      return values;
    }

    function render() {
      var values = parse();
      var host = $("#grpo-output");
      host.innerHTML = "";
      if (!values) {
        error.textContent = "请输入逗号分隔的数字，例如 1, 1, 0, 1。";
        return;
      }
      error.textContent = "";
      var G = values.length;
      var mean = values.reduce(function (a, b) { return a + b; }, 0) / G;
      var variance = values.reduce(function (a, b) { return a + (b - mean) * (b - mean); }, 0) / G;
      var std = Math.sqrt(variance);
      var eps = 1e-6;
      var advantages = values.map(function (v) { return std < 1e-8 ? 0 : (v - mean) / (std + eps); });

      var readout = el("div", "readout");
      [["组大小 G", String(G), ""], ["均值 mean(r)", fmt(mean, 3), ""],
        ["总体标准差 std(r)", fmt(std, 3), ""], ["有效（std>0）", std < 1e-8 ? "否" : "是", ""]]
        .forEach(function (pair) {
          var cell = el("div", "cell");
          cell.appendChild(el("span", "k", pair[0]));
          var v = el("span", "v", pair[1]);
          cell.appendChild(v);
          readout.appendChild(cell);
        });
      host.appendChild(readout);

      var bars = el("div", "bar-list");
      advantages.forEach(function (a, i) {
        var row = el("div", "bar-row");
        row.appendChild(el("span", "bar-label", "r" + (i + 1) + " " + fmt(values[i], 2)));
        var track = el("div", "bar-track");
        var fill = el("div", "bar-fill" + (a < 0 ? " neg" : ""));
        fill.style.width = Math.min(100, Math.abs(a) * 50) + "%";
        if (a < 0) fill.style.marginLeft = "auto";
        track.appendChild(fill);
        row.appendChild(track);
        row.appendChild(el("span", "bar-value", (a >= 0 ? "+" : "") + fmt(a, 2)));
        bars.appendChild(row);
      });
      host.appendChild(bars);

      var status = el("p", "status-line " + (std < 1e-8 ? "bad" : "ok"));
      status.textContent = std < 1e-8
        ? "零方差：整组奖励相同（全对或全错），所有优势为 0，这一组不产生梯度。DAPO 的做法是过滤或重采样。"
        : "优势 = (r_i − mean(r)) / (std(r) + eps)。上图中的条长为相对大小。";
      host.appendChild(status);
    }

    presets.forEach(function (button) {
      button.addEventListener("click", function () {
        input.value = button.getAttribute("data-preset");
        presets.forEach(function (b) { b.classList.toggle("is-active", b === button); });
        render();
      });
    });
    input.addEventListener("input", render);
    render();
  }

  /* ------------------------------------------------------------ reward */
  function initRewardTool() {
    var root = $("#reward-tool");
    if (!root || !D.samples) return;
    var samples = D.samples;
    var controls = {
      format: $("#w-format"),
      correct: $("#w-correct"),
      reason: $("#w-reason"),
      length: $("#w-length")
    };

    var DEFECT_CUE = /\b(bend|bends|bending|screw|screws|hole|holes|scratch|scratches|drip|drips|uneven|misalign|misaligned|missing|extra|defect|defects)\b/i;
    var NO_DEFECT = /no (clear |visible )?defect|no defects|appears identical|no visible|structurally intact/i;

    var FREE_TOKENS = 128;

    function tokens(text) {
      return Math.max(1, Math.round(text.trim().length / 4));
    }

    function extraTokens(item) {
      return Math.max(0, tokens(item.response || "") - FREE_TOKENS);
    }

    function reasonScore(item) {
      var text = item.response || "";
      var verdict = 0;
      if (DEFECT_CUE.test(text)) verdict += 1;
      if (NO_DEFECT.test(text)) {
        verdict += (item.correct && item.answer === "B") ? 1 : -1.5;
      }
      return verdict;
    }

    function render() {
      var wf = Number(controls.format.value);
      var wc = Number(controls.correct.value);
      var wr = Number(controls.reason.value);
      var wl = Number(controls.length.value);
      ["format", "correct", "reason", "length"].forEach(function (k) {
        $("#w-" + k + "-value").textContent = Number(controls[k].value).toFixed(3);
      });
      var scored = samples.items.map(function (item, index) {
        var formatPart = item.format_valid ? wf : 0;
        var correctPart = item.correct ? wc : -wc;
        var reasonPart = wr * reasonScore(item);
        var lengthPart = wl * extraTokens(item);
        return {
          index: index, item: item,
          parts: { format: formatPart, correct: correctPart, reason: reasonPart, length: lengthPart },
          score: formatPart + correctPart + reasonPart + lengthPart
        };
      });
      scored.sort(function (a, b) { return b.score - a.score; });
      var winner = scored[0];
      var anyCorrect = scored.some(function (s) { return s.item.correct; });
      var correctCount = scored.filter(function (s) { return s.item.correct; }).length;

      $("#reward-summary").textContent =
        "best-of-8 选中：" + winner.item.label +
        "（答案 " + (winner.item.answer || "未解析") + "，" + (winner.item.correct ? "正确" : "错误") +
        "，得分 " + fmt(winner.score, 3) + "）";
      $("#reward-agreement").textContent = winner.item.correct
        ? "奖励选择与标签一致。"
        : "奖励选择与标签不一致——当前权重下，奖励函数选中了错误回答。";
      $("#reward-agreement").className = "status-line " + (winner.item.correct ? "ok" : "bad");
      $("#reward-oracle").textContent = "8 条中" + (anyCorrect ? "存在" : "不存在") +
        "正确答案；固定取 1 条的单样本上限为 " + (correctCount ? "1/1" : "0/1") +
        "，oracle pass@8 为 " + (anyCorrect ? "1/1" : "0/1") + "（仅对这一题）。";

      var host = $("#reward-list");
      host.innerHTML = "";
      scored.forEach(function (row, rank) {
        var card = el("div", "answer-item" + (rank === 0 ? " is-winner" : ""));
        var top = el("div", "answer-top");
        top.appendChild(el("span", "who", row.item.label));
        var verdict = el("span", "verdict " + (row.item.correct ? "ok" : "bad"),
          row.item.correct ? "正确" : (row.item.answer ? "错误" : "未解析"));
        top.appendChild(verdict);
        top.appendChild(el("span", "tag", "格式 " + (row.item.format_valid ? "合格" : "不合格")));
        top.appendChild(el("span", "score", "得分 " + fmt(row.score, 3)));
        card.appendChild(top);
        var parts = el("div", "small muted",
          "格式 " + fmt(row.parts.format, 2) + " · 正确 " + fmt(row.parts.correct, 2) +
          " · 推理 " + fmt(row.parts.reason, 2) + " · 长度 " + fmt(row.parts.length, 3) +
          " · 约 " + tokens(row.item.response) + " token（超出 128 的 " + extraTokens(row.item) + "）");
        card.appendChild(parts);
        var text = el("div", "answer-text", row.item.response);
        card.appendChild(text);
        host.appendChild(card);
      });
    }

    Object.keys(controls).forEach(function (key) {
      controls[key].addEventListener("input", render);
    });
    render();
  }

  function init() {
    initTheme();
    initTocHighlight();
    initCodeCopy();
    initAccuracyTool();
    initLoraTool();
    initVramTool();
    initGrpoTool();
    initRewardTool();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();

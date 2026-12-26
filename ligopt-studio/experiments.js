// This view is mounted only on the loopback companion. The browser never supplies file paths.
const api = "./api/experiments"
const headers = { "X-LigOpt-Experiment": "1" }
const idPattern = /^[0-9a-f]{32}$/
const MB = 1024 * 1024

async function request(path, body, csv = false) {
  const response = await fetch(api + path, {
    method: body ? "POST" : "GET",
    headers: body ? { ...headers, "Content-Type": "application/json" } : headers,
    body: body ? JSON.stringify(body) : undefined,
  })
  if (!response.ok) throw Error((await response.json()).error || "input")
  return csv ? response.blob() : response.json()
}

function encoded(file, limit) {
  if (!file?.size || file.size > limit * MB) throw Error("size")
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onerror = () => reject(Error("size"))
    reader.onload = () => resolve(reader.result.split(",")[1])
    reader.readAsDataURL(file)
  })
}

export function experimentPage(app, key, { t, esc, icon, download }) {
  const label = (status) => ({
    threshold_met: t("Paired cutoff met", "配对达标"),
    threshold_not_met: t("Paired cutoff missed", "配对未达标"),
    inconclusive: t("QC failed", "质控未通过"),
    awaiting_measurements: t("Awaiting results", "等待结果"),
    invalid: t("Record mismatch", "记录不一致"),
  })[status]
  const types = [
    ["guided", t("Guided · 5", "逐步编辑 · 5")], ["funnel", t("Short screen · 9", "精简筛选 · 9")],
    ["wide", t("Screen · 17", "分阶段筛选 · 17")], ["iterative", t("Iterative · 17", "多轮迭代 · 17")],
  ]
  const mode = `<label>${t("Local search · docking budget", "本地搜索 · 首轮对接预算")}
    <select name="mode">${types.map(([v, title]) => `<option value="${v}">${title}</option>`).join("")}</select></label>`
  const stamp = iso => esc(new Date(iso).toLocaleString(document.documentElement.lang))
  const sim = `<span class="badge exp-sim">${t("Simulation only", "仅模拟反馈")}</span>`
  const route = key ? "/" + key : ""
  const open = id => { if (page.isConnected && idPattern.test(id)) location.hash = "#experiments/" + id }
  app.innerHTML = `<div class="exp-page">
    <div class="exp-header"><div><a href="${key ? "#experiments" : "#"}">← ${key ? t("All searches","所有搜索") : t("Workspace","工作台")}</a>
    <h1>${t("Ligand design & assay feedback","配体设计与实验反馈")}</h1></div>
    <span class="badge">${t("Local workspace", "本机工作台")}</span></div>
    <div id="exp-content" role="region">${t("Loading…","正在读取…")}</div></div>`
  const page = app.querySelector(".exp-page")
  const content = page.querySelector("#exp-content")
  function message(e) {
    return ({
      busy: t("Another calculation is running. Retry when it finishes.", "已有计算正在运行，结束后可重试。"),
      changed: t("Record changed. Reload and check the original files.", "记录已变化，请刷新并核对原始文件。"),
      missing: t("No matching local run. Check the server and run ID.", "本机没有相应任务，请核对服务和编号。"),
      size: t("Choose a CSV up to 2 MB and a separate source up to 10 MB.", "请提供不超过 2 MB 的 CSV 和不超过 10 MB 的独立原始记录。"),
      qc: t("QC failed. No follow-up started.", "质控未通过，已暂停下一轮。"),
      measurements: t("Check template, group IDs, unique sample IDs, units, QC and independent source.", "请核对模板、分组编号、唯一样品记录号、测量单位、质控标记及独立原件。"),
      input: t("Check the run and inputs. Assay IDs must start with a letter or number.", "请核对归档和输入。测定编号须以文字或数字开头。"),
    })[e.message] || t("Cannot reach the local companion. Check the server version and connection.", "未连接到本机实验服务，请检查服务版本和连接。")
  }
  function list(all, running, ready) {
    const glue = all.filter(r=>r.ternary), rows = all.filter(r=>!r.ternary)
    const screen = ready || glue.length ? `<section class="card pad exp-summary">
      <div class="head"><h2>CRBN–X–YY1</h2><span class="badge">${t("Ternary screen","三元复合物筛选")}</span></div>
      <p>${t("The local agent chooses tools, reviews failures and updates the Memory Bank between rounds. Open an experiment to compare X with LWK and no ligand.",
        "本地 Agent 自主选择工具，每轮复盘并更新 Memory Bank。打开已提交的候选，可回填 X、LWK、无配体三组测量。")}</p>
      ${ready ? `<form class="exp-form" data-action="glue"><button class="primary">${t("Run up to 5 rounds with local Qwen","用本地 Qwen 运行最多 5 轮")}</button><output></output></form>` : ""}
      <div class="exp-runs">${glue.map(r=>`<a href="#experiments/${esc(r.id)}"><div><strong>X = ${esc(r.name)}</strong> · ${esc(r.candidate)}
        <small>${stamp(r.started)} · ${esc(r.id.slice(0,8))}</small></div><span>${t("3D & assays","结构与实验")} →</span></a>`).join("")}</div>
      </section>` : ""
    return screen + `<div class="exp-layout">
      <section class="card pad"><h2>${icon("play")}${t("Start a ligand search","新建配体搜索")}</h2>
      <p>${t("Choose one target. Studio will dock the starting molecule and edits, then repeat the locked comparison.", "输入一个靶点。系统对起点和编辑候选进行对接，锁定选择后再复核。")}</p>
      <form data-action="start" class="exp-form">
        <label>${t("PDB, UniProt or library ID","PDB、UniProt 或本机库编号")}<input name="target" maxlength="10" pattern="[a-zA-Z0-9]{2,10}" placeholder="1IEP"></label>
        <label>${t("Or a local PDB / ENT file · 10 MB", "或选择本地 PDB / ENT 文件 · 10 MB")}<input type="file" name="structure" accept=".pdb,.ent"></label>
        ${mode}
        <button type="submit" class="primary">${t("Start local search","开始本地搜索")}</button><output></output>
      </form><small>${t("Unknown public IDs may require a structure download. Repeat checks use additional dockings.", "本机未匹配的公开编号可能需要下载结构。复核会额外执行对接。")}</small></section>
      <section class="card pad"><div class="head"><h2>${t("Completed searches","已完成的搜索")}</h2><span class="badge">${rows.length}</span></div>
      <p>${t("Open a run to check scores, prepare a sheet or resume from measurements.","选择任务，查看分数、生成交接表或从测量记录继续。")}</p>
      ${idPattern.test(running) ? `<a href="#experiments/${running}">${t("Watch running search","查看运行中的搜索")} →</a>` : ""}
      <div class="exp-runs">${rows.map(r => `<a href="#experiments/${esc(r.id)}"><div><strong>${esc(r.target)}</strong> ${r.simulated ? sim : ""}
        <small>${stamp(r.started)} · ${esc(r.method)} · ${esc(r.id.slice(0,8))}</small></div>
        <span>${r.candidate === "c0000" ? t("Kept start","保留起点") : esc(r.candidate)} →</span></a>`).join("") ||
        t("Your first completed search will appear here.","完成搜索后，任务会显示在这里。")}</div></section></div>`
  }
  function ternaryResult(r) {
    const link = (id,ext,title) => `<a class="accent" download href="./api/research/${esc(key)}/${esc(id)}.${ext}">${title}</a>`
    const c = r.challenge
    const controls = !c ? "" : c.invalid ? `<p>${t("Control files do not match this screen.","补充对照记录与本轮筛选不符。")}</p>` :
      `<p><b>${t("No template or pocket hints","去掉模板和口袋提示")} · Boltz-2 · ${c.seed}</b><br>
      ${t("Valid ligand contacts with both proteins","几何合格且配体同时接触两种蛋白")}　${esc(r.options[0].name)} ${c.x.bridges}/3 · LWK ${c.parent.bridges}/3<br>
      ${t("YY1 zinc finger 2 within 4 Å of CRBN","YY1 第二锌指距 CRBN 不超过 4 Å")}　${esc(r.options[0].name)} ${c.x.zf2}/3 · LWK ${c.parent.zf2}/3 · ${t("No ligand","无配体")} ${c.apo.zf2}/3</p>`
    return `<section class="card pad exp-summary">
      <div class="head"><h2>CRBN–X–YY1 · X = ${esc(r.options[0].name)}</h2>
      <a href="#research/${esc(key)}">${r.adaptive?t("Decisions & reflection","决策与复盘"):t("Full screen and 3D viewer","筛选详情与三维报告")} →</a></div>
      <p>CRBN Q96SW2 (69–442) · YY1 P25490 (1–414) · ${stamp(r.started)} · ${esc(r.method)}</p>
      ${r.adaptive?`<div class="scroll" tabindex="0"><table><thead><tr><th>X</th><th>${t("Observed tests","实际测试")}</th><th>${t("3D files","三维文件")}</th></tr></thead>
        <tbody>${r.options.map(x=>`<tr><td>${esc(x.name)} · ${esc(x.candidate_id)}</td>
        <td>${r.observations.filter(o=>o.candidate_id===x.candidate_id).map(o=>esc([o.method,o.condition,o.hits!=null?o.hits+"/"+o.total:o.binary_vina].join(" · "))).join("<br>")}</td>
        <td>${link(x.candidate_id,"cif","CIF")} · ${link(x.candidate_id,"sdf","SDF")}</td></tr>`).join("")}</tbody></table></div>`:
      `<div class="scroll" tabindex="0"><table><thead><tr><th>X</th><th>Boltz-2</th><th>${t("Holdout","补充种子")}</th>
      <th>OpenFold3</th><th>${t("Local","局部复核")}</th><th>${t("3D files","三维文件")}</th></tr></thead>
      <tbody>${r.options.map(x=>`<tr><td>${esc(x.name)} · ${esc(x.candidate_id)}</td>
        <td>${x["valid_4.0A_seed_17"]+x["valid_4.0A_seed_101"]}/6</td><td>${x.holdout}/3</td>
        <td>${x.openfold3}/5</td><td>${x.local}/6</td><td>${link(x.candidate_id,"cif","CIF")} · ${link(x.candidate_id,"sdf","SDF")}</td></tr>`).join("")}</tbody></table></div>`}
      <details><summary>SMILES · ${r.adaptive ? link("results","json",t("Agent record","Agent 记录")) : link("report","html",t("Interactive 3D report","三维交互报告"))} · ${link("comparison","csv",t("Observations","观测记录"))}</summary>
        ${r.options.map(x=>`<div>${esc(x.name)}<code>${esc(x.smiles)}</code></div>`).join("")}
        <div>LWK<code>${esc(r.parent)}</code></div></details>
      ${controls}
      <small>${t("Compare against both LWK and the no-ligand control. Predicted contacts cannot establish stability or recruitment.",esc(r.context)+" 这些次数仅表示模型几何接触，不能确认稳定性。")}</small>
      </section>`
  }
  function result(r) {
    if (r.ternary) return ternaryResult(r)
    const newLigand = r.candidate !== "c0000"
    const score = n => Number.isFinite(n) ? n.toFixed(3) : "—"
    const rows = [{ ...r.search, seed:r.seed }, ...r.comparisons]
    return `<section class="card pad exp-summary"><div class="head"><h2>${esc(r.target)} ${r.simulated ? sim : ""}</h2>
      <small>${stamp(r.started)} · ${esc(r.method)} · ${esc(r.id.slice(0,8))}</small></div>
      ${r.feedback && idPattern.test(r.feedback.run) ? `<a class="exp-back" href="#experiments/${r.feedback.run}">← ${t("Previous decision","上轮决定")} · ${esc(r.feedback.candidate)} → c0000</a>` : ""}
      <p>${esc([r.pdb,r.uniprot,r.scoring].filter(Boolean).join(" · "))} · ${t("Search dockings","搜索对接")} ${r.dockings} · ${t("Selected","已提交")} <b>${esc(r.candidate)}</b></p>
      <div class="scroll" tabindex="0"><table class="${newLigand ? "" : "exp-baseline"}"><thead><tr><th>${t("Step","阶段")}</th><th>${t("Seed","种子")}</th><th>c0000</th>
      ${newLigand ? `<th>${esc(r.candidate)}</th><th>Δ (kcal/mol)</th><th>Δ ≥ ${score(r.threshold)}</th>` : ""}</tr></thead>
      <tbody>${rows.map((row,i) => `<tr><td>${i ? t("Repeat ","复核 ")+i : t("Search","搜索")}</td><td>${esc(row.seed)}</td>
        <td>${score(row.baseline)}</td>${newLigand ? `<td>${score(row.selected)}</td><td>${score(row.baseline-row.selected)}</td><td>${row.passed ? t("Met","达标") : t("Missed","未达标")}</td>` : ""}</tr>`).join("")}</tbody></table></div>
      <small>${newLigand ? t("Docking scores are computational estimates. Assay decisions below use only the submitted measurements.","对接分数是计算估计。下方实验判定只使用回填的配对测量数据。") : t("The starting molecule was retained. There is no new candidate to compare.","本次保留起点，没有可配对的新候选。")}</small></section>`
  }
  function newPlan(r) {
    const tri = r.ternary
    return `<section class="card pad"><h2>${tri ? t("Three-arm assay","三组对照实验") : t("Create paired plan","新建配对计划")}</h2>
      <p>${tri ? t("Use one reference for retained CRBN–YY1 complex at a fixed time. Each matched set must meet the absolute cutoff and beat both LWK and no ligand by the chosen margin.",
        "在同一时间点，用统一参照归一化保留的 CRBN–YY1 复合物信号。每组 X 都需达到最低值，并分别超过 LWK 和无配体至少指定的百分点。") :
        `c0000 ↔ ${esc(r.candidate)} · ${t("Lower is better. Every pair must meet the selected fold change.", "适用于数值越低越好的任务。每对的母体值除以候选值均须达到阈值。")}`}</p>
      <form data-action="plan" class="exp-form">
        ${tri ? `<label>X<select name="candidate">${r.options.map(x=>`<option value="${esc(x.candidate_id)}">${esc(x.name)} · ${esc(x.candidate_id)}</option>`).join("")}</select></label>` : ""}
        <label>${t("Data source","数据来源")}<select name="origin" required>
          ${r.simulated ? "" : `<option value="">${t("Choose a source","选择来源")}</option><option value="external">${t("Externally measured","外部实测")}</option>`}
          <option value="simulation">${t("Simulation · test only","模拟数据 · 仅作测试")}</option>
        </select></label>
        <label>${t("Assay ID","测定编号")}<input name="assay_id" required maxlength="100" placeholder="Assay-01"></label>
        ${tri ? `<div class="exp-grid">
          <label>${t("Matched sets","重复组数")}<input type="number" name="pairs" min="1" max="1000" required></label>
          <label>${t("Time (s)","时间点（秒）")}<input type="number" name="time_s" min="1" required></label>
          </div><label>${t("Minimum retained signal (%)","最低保留信号（%）")}<input type="number" name="min_pct" step="any" min="0" max="100" required></label>
          <label>${t("Minimum gain (percentage points)","最低增幅（百分点）")}<input type="number" name="margin_pp" step="any" min="0" max="100" required></label>` :
        `<div class="exp-grid">
          <label>${t("Endpoint","终点")}<select name="endpoint"><option>IC50</option><option>Kd</option><option>Ki</option><option>EC50</option></select></label>
          <label>${t("Pairs","配对数")}<input type="number" name="pairs" min="1" max="1000" required placeholder="3"></label>
        </div>
        <label>${t("Minimum fold change (> 1)","最低改善倍数（大于 1）")}<input type="number" name="min_fold" step="any" min="1" required placeholder="2"></label>`}
        <button class="primary">${t("Create sheet","生成交接表")}</button><output></output>
      </form></section>`
  }
  function plan(p) {
    if (p.status === "invalid") return `<section class="card pad">${label(p.status)} · ${esc(p.id.slice(0,8))}</section>`
    const waiting = p.status === "awaiting_measurements"
    const tri = p.format === "ligopt-ternary-1"
    const continuation = tri && active.plans.find(item=>item.previous?.id===p.id)
    const nextName = tri && active.options.find(x=>x.candidate_id===p.next_candidate)?.name
    return `<section class="card pad exp-plan" data-id="${esc(p.id)}">
      <div class="head"><h2>${esc(p.assay_id)} ${p.simulated ? sim : ""}</h2><span class="badge">${label(p.status)}</span></div>
      ${tri ? `<small>${p.previous ? esc(p.previous.id.slice(0,8))+" → " : ""}${esc(p.id.slice(0,8))}</small>` : ""}
      <p>${tri ? `${esc(p.name)} · LWK · apo · ${p.pairs} ${t("sets","组")} · ${p.time_s} s · ≥ ${p.min_pct}% · Δ ≥ ${p.margin_pp} ${t("pp","个百分点")}` :
        `${esc(p.target)} · ${esc(p.endpoint)} (nM) · ${p.pairs} ${t("pairs","对")} · ≥ ${p.min_fold}×`}</p>
      <details><summary>${t("Compounds and record hashes","分子与记录校验值")}</summary>
        ${Object.entries(p.compounds).map(([id,smiles])=>`<div>${esc(id)} <code>${esc(smiles)}</code></div>`).join("")}
        ${["plan_sha256","measurements_sha256","source_sha256","report_sha256"].filter(k=>p[k]).map(k=>`<div>${k} <code>${esc(p[k])}</code></div>`).join("")}
      </details>
      ${waiting ? `<form data-action="upload" class="exp-form">
        <button type="button" data-sheet>${icon("download",16)}${t("Download CSV template","下载 CSV 模板")}</button>
        <small>${tri ? t("Fill sample_id (unique), value_pct (0–100) and qc (pass or fail). Keep all three arms in every set. Check common reference and conditions manually.",
          "只填 sample_id（唯一）、value_pct（0–100）和 qc（pass 或 fail）。每组保留三行，人工核对统一参照和条件。") :
          t("Fill only sample_id (unique), value_nM (positive, exact) and qc (pass or fail). Keep failed rows. Check sample identity, conditions and source manually.", "只填写 sample_id（唯一）、value_nM（精确正数）和 qc（pass 或 fail）。保留质控失败行。需人工核对样品身份、条件和原始记录。")}</small>
        <label>${t("Completed CSV · 2 MB","回填 CSV · 2 MB")}<input type="file" name="csv" accept=".csv" required></label>
        <label>${t("Separate source record · 10 MB","独立原始记录 · 10 MB")}<input type="file" name="source" required></label>
        <small>${t("Both files are saved on this local server. A reviewed plan cannot be overwritten.", "两个文件都保存在本机服务器，已核验的计划不能覆盖。")}</small>
        <button class="primary">${t("Check paired results","核验配对结果")}</button><output></output></form>` :
        `<div class="exp-decision">${tri && p.comparisons.length ?
          `<strong>${t("Retained signal and gain vs LWK / no ligand (pp)","保留信号及较 LWK / 无配体的增幅（百分点）")}</strong>
           ${p.comparisons.map(x=>`<p>#${x.pair} · ${x.value_pct}% · ${x.vs_lwk_pp} / ${x.vs_apo_pp} · ${x.passed?t("Met","达标"):t("Missed","未达标")}</p>`).join("")}` :
          p.next_parent ? `<p>${t("Paired ratios","各对改善倍数")} · ${p.paired_folds.map(x=>Number(x.toPrecision(6))+"×").join(" / ")}</p>
          <strong>${t("Next starting molecule","下一轮母体")} · ${esc(p.next_parent)}</strong>` :
          `<p>${t("Failed measurements","质控失败记录")} · ${esc(p.failed_samples.join(", "))}</p>
          <strong>${t("No follow-up. Create a new plan for a new comparison.","已暂停下一轮。重新比较时请新建计划。")}</strong>`}
          <small>${p.simulated ? t("Synthetic inputs. No experimental conclusion.","模拟回填，不支持实验结论。") : t("Reported values only. Review the source and comparability before proceeding.","判定基于提交值。继续前请人工核对原件和可比性。")}</small>
          <button type="button" data-report>${t("Export decision JSON","导出判定 JSON")}</button></div>
          ${continuation ? `<p>${t("Next sheet","下轮交接表")} · ${esc(continuation.id.slice(0,8))}</p>` :
            nextName ? `<form data-action="repeat" class="exp-form"><button class="primary">${p.candidate===p.next_candidate ?
              t("Repeat under the same criteria","按原条件复测") : t("Test next under the same criteria","按原条件改测")} · ${esc(nextName)}</button><output></output></form>` :
            tri && p.status==="threshold_not_met" ? t("No further shortlisted candidates.","已无后续入围候选。") : ""}
          ${p.retry ? `<p>${t("The previous attempt stopped. You can retry below.","上次续跑已停止，可在下方重试。")}</p>` : ""}
          ${p.next && !p.retry ? `<a href="#experiments/${esc(p.next)}" data-next>${t("Open follow-up","打开下一轮")} →</a>` :
          p.next_parent ? `<form data-action="next" class="exp-form">${mode}<button class="primary">${t("Start follow-up","启动下一轮")}</button><output></output></form>` : ""}`}
      </section>`
  }
  let active
  async function refresh() {
    if (!page.isConnected) return
    try {
      const data = await request(route)
      if (!page.isConnected) return
      if (!key) { content.innerHTML = list(data.runs, data.active, data.glue_ready); return }
      if (data.status === "running") {
        content.innerHTML = `<section class="card pad" role="status"><h2>${t("Running local search","本地搜索进行中")}</h2>
          <p>${esc(data.stage)} · ${t("Completed dockings","已完成对接")} ${data.dockings}</p><progress></progress>
          <small>${t("This link reopens the run.","可用当前链接重新打开本次任务。")}</small></section>`
        setTimeout(refresh, 2000)
        return
      }
      if (data.status === "failed") {
        content.textContent = t("Search stopped. Check the target and local run log.", "搜索停止，请检查靶点和本地运行日志。") + " · " + data.reason
        return
      }
      active = data
      content.innerHTML = result(data) + (data.candidate === "c0000" ? "" :
        `<div class="exp-layout">${newPlan(data)}<div class="exp-plans">${data.plans.map(plan).join("") ||
          `<section class="card pad"><h2>${t("Return measurements","回填测量记录")}</h2>
          <p>${t("Create a plan to download a CSV, enter results, then upload the completed file and a separate source record.", "生成交接表后，在这里下载模板，回填测量值并提交独立原始记录。")}</p>
          <small>${t("The original search and training split are preserved.","原始计算结果与训练划分保持不变。")}</small></section>`}</div></div>`)
    } catch (e) { content.textContent = message(e) }
  }
  const current = el => active.plans.find(p => p.id === el.closest("[data-id]")?.dataset.id)
  content.addEventListener("click", async event => {
    const button = event.target.closest("[data-sheet], [data-report]")
    if (!button) return
    const p = current(button)
    if (button.hasAttribute("data-report")) return download(p, "decision-" + p.id + ".json")
    try {
      const file = await request(route+"/"+p.id+"/measurements.csv", null, true)
      const a = document.createElement("a")
      a.download = (p.simulated ? "SIMULATED-" : "")+"measurements-"+p.id+".csv"
      a.href = URL.createObjectURL(file)
      a.click()
      setTimeout(() => URL.revokeObjectURL(a.href), 2000)
    } catch (e) { button.form.querySelector("output").textContent = message(e) }
  })
  content.addEventListener("submit", async event => {
    event.preventDefault()
    const form = event.target, fields = new FormData(form), button = form.querySelector(".primary")
    const action = form.dataset.action, output = form.querySelector("output")
    if (button.disabled) return
    button.disabled = true
    output.textContent = t("Checking…","正在核对…")
    try {
      if (action === "glue") {
        const response = await fetch("./api/research/glue",{method:"POST",headers:{"X-LigOpt-Research":"1"}})
        const job = await response.json()
        if (!response.ok || !idPattern.test(job.id)) throw Error(job.error || "input")
        if (page.isConnected) location.hash = "#research/"+job.id
        return
      }
      if (action === "start") {
        const file = fields.get("structure"), target = fields.get("target").trim()
        if (!!file.size === !!target || file.size > 10*MB) {
          output.textContent=t("Provide one ID or one PDB / ENT file up to 10 MB.","请提供一个编号或一份不超过 10 MB 的 PDB / ENT 文件。")
          return
        }
        const resp = await fetch("./api/design", {
          method:"POST", headers:{"Content-Type":file.size ? "application/octet-stream" : "application/json","X-LigOpt-Design":"1","X-LigOpt-Search":fields.get("mode")},
          body:file.size ? file : JSON.stringify({target}),
        })
        const job = await resp.json()
        if (!resp.ok) throw Error(job.error)
        return open(job.id)
      }
      if (action === "plan") {
        const settings = active.ternary ?
          {candidate:fields.get("candidate"), time_s:Number(fields.get("time_s")), min_pct:Number(fields.get("min_pct")), margin_pp:Number(fields.get("margin_pp"))} :
          {endpoint:fields.get("endpoint"), min_fold:Number(fields.get("min_fold"))}
        await request(route, { action, assay_id:fields.get("assay_id").trim(), ...settings,
          pairs:Number(fields.get("pairs")), simulated:fields.get("origin")==="simulation" })
      } else {
        const p = current(form), ref = { plan:p.id, digest:p.plan_sha256 }
        if (action === "repeat") {
          await request(route,{ action,...ref,report:p.report_sha256 })
          return refresh()
        }
        if (action === "next") {
          const job = await request(route,{ action,...ref,report:p.report_sha256,mode:fields.get("mode") })
          return open(job.id)
        }
        const csv = await encoded(fields.get("csv"),2), source = await encoded(fields.get("source"),10)
        await request(route,{ action:"review",...ref,csv,source })
      }
      await refresh()
      content.querySelector(".exp-plan")?.scrollIntoView({block:"nearest"})
    } catch (e) { output.textContent = message(e) }
    finally { button.disabled = false }
  })
  refresh()
}

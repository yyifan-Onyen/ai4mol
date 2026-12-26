import { cloudInput, submitReview, recentReviews, observeReview, stopReview, exportReview } from "./cloud.js"
import { parsePDB, viewer } from "./viewer.js"
import { pose, readDesign } from "./design.js"
import { toolInfo } from "./tools.js"

const validID = /^[a-f0-9]{32}$/
const api = "./api/research"
const local = ["localhost", "127.0.0.1"].includes(location.hostname)
const hosted = location.origin === "https://yyifan-onyen.github.io"
const units = {
  agent_round:["Agent experiment","Agent 自主实验"],memory_saved:["Memory Bank updated","已写入 Memory Bank"],
  reflection:["Reflection","复盘与改进"],boltz2:["Boltz-2","Boltz-2"],openfold3:["OpenFold3","OpenFold3"],
  parent:["Parent control","母体对照"], prescreen:["Fixed-pose screen","固定姿势初筛"],
  molecular_panel:["Edit and dock against CRBN","编辑配体与 CRBN 对接"],
  ternary:["Boltz-2 ternary models","Boltz-2 三元建模"], assessed:["Contact checks","接触核验"],
  holdout:["Boltz-2 • extra seed 307","Boltz-2 补充种子 307"],
  local_check:["Local docking","局部对接复查"], paired_vina:["Paired redocking","配对重新对接"],
  report_html:["Interactive report","生成交互报告"],report_pdf:["Two-page PDF","生成两页 PDF"],
  api_unavailable:["Could not reach OpenAI.","无法连接 OpenAI。"], api_invalid_request:["OpenAI rejected the request.","OpenAI 拒绝了请求。"],
  repeated_tool_error:["Repeated tool rejections. Check the run log.","工具请求重复被拒，已停止。请查看本次调用记录。"],
  no_evaluated_edit:["No edited candidate completed evaluation.","没有新候选完成评估。"],
  no_feasible_candidate:["No feasible candidate for submission.","暂无可提交的合格候选。"],
  tool_call_budget:["Tool call limit reached.","已达到工具调用上限。"],
  unregistered_tool:["The tool is unavailable at this step.","当前步骤不可调用此工具。"],
  parallel_tool_calls:["Only one tool may run per turn.","每轮只允许调用一个工具。"],
  codex_model_unavailable:["The archived model was unavailable.","历史任务所用的模型当时不可用。"],
  codex_login_required:["Authentication failed in the archived run.","历史任务的身份验证未通过。"],
  codex_not_installed:["The local MCP dependencies are missing.","本机缺少 MCP 依赖。"],
  glue_failed:["Calculation interrupted. Check the local run log.","计算中断，请检查本机运行日志。"],
  browser:["Browser","浏览器"], identity_lookup:["Check public record","核对公开记录"],
  "review.started":["GPT-5.4 nano is planning checks","GPT-5.4 nano 正在规划核查"],
  "review.reassessing":["GPT-5.4 nano is reviewing the results","GPT-5.4 nano 正在复核查询结果"],
  "report.started":["GPT-5.4 nano is assessing the evidence","GPT-5.4 nano 正在评估证据"],
  "report.generated":["Evidence assessment","证据评估"],
  partial:["Partial evidence","证据尚不完整"],
  supported:["Supported","有证据支持"], limited:["Limited evidence","支持有限"], unresolved:["Unresolved","尚无定论"],
  pubmed_abstract:["PubMed abstract","PubMed 摘要"], europe_pmc:["Europe PMC article","Europe PMC 论文"],
  crossref:["Crossref DOI","Crossref 出版信息"], citation_compare:["Compare citations","核对重复文献"],
  abstract_found:["The index returned an abstract.","已取得数据库收录的摘要。"],
  abstract_missing:["This record has no abstract.","本条记录未提供摘要。"],
  doi_found:["The publisher metadata matches the DOI.","出版题录与 DOI 一致。"],
  read_pdb_entry:["RCSB entry metadata","RCSB 条目核对"],
  read_uniprot_record:["UniProt identity","UniProt 身份核对"],
  doi_pmid_match:["The DOI and PMID identify the same record.","DOI 与 PMID 指向同一条记录。"],
  doi_pmid_conflict:["The DOI maps to a different PMID.","DOI 对应的 PMID 与输入不一致。"],
  doi_link_unchecked:["The DOI and PMID have not been compared.","尚未核对 DOI 与 PMID 的关联。"],
  doi_unchecked:["The DOI has not been verified.","尚未验证 DOI。"],
  invalid_doi:["Supply a valid DOI.","请提供有效的 DOI。"],
  ambiguous_doi:["Use one consistent DOI in the question and materials.","问题与材料中请只保留同一个 DOI。"],
  same_citation:["Matching publication identifiers refer to one study.","多处题录指向同一篇论文。"],
  different_citations:["The publication identifiers differ. Check attribution.","论文编号不同，请核对引用归属。"],
  no_common_id:["The records have no shared type of identifier.","这些记录缺少可对照的同类编号。"],
  incomplete_sources:["Some source requests failed. Inspect the individual calls below.","部分来源查询失败，详见下方的调用记录。"],
  materials_required:["Include a PDB ID, UniProt accession, PMID, DOI or file to review.","请提供 PDB 编号、UniProt 编号、PMID、DOI 或待核查文件。"],
  review_scope:["Ask about a public record, a published finding or file statistics. Include a record ID or attach a file.","可核查公开记录、论文结论和文件统计。请附上记录编号或文件。"],
  abstract_unavailable:["No abstract was retrieved. The available records cannot answer every experimental question.","未取得论文摘要，现有记录无法回答全部实验问题。"],
  model_incomplete:["The model did not complete its response.","模型未能完成本轮回答。"],
  model_timeout:["The model request timed out.","模型请求超时。"],
  invalid_action:["The proposed check could not be verified.","模型提出的检查不在可执行范围内。"],
  invalid_evidence:["The report cited an unverified event and was withheld.","报告引用了未核实的事件，已停止展示。"],
  public_record_found:["The returned public record matches the identifier.","返回的公开记录与编号一致。"],
  no_shared_ids:["No shared ID found in the reported groups.","上报的分组统计未见跨组重复编号。"],
  public_pmid_required:["Enter a PMID under research materials.","请在研究材料中填写 PMID。"],
  provider_failed:["The database did not return a verified record.","数据库未返回可核实的记录。"],
  review_limit:["Review limit reached. Try later. Up to 2 starts per minute per network and 30 per UTC day across the site.","请稍后再试。每个来源每分钟最多开始 2 个任务，全站每天共 30 个任务，按 UTC 计。"],
  service_unavailable:["Review service unavailable. Please try later.","核查服务暂不可用，请稍后再试。"],
  invalid_request:["Check the public ID, PMID and question. Do not include credentials.","请核对公开编号、PMID 和问题。请勿填写密钥。"],
  review_failed:["The review could not finish. Please try later.","本次核查未完成，请稍后再试。"],
  client_stop:["You stopped watching. A request already sent may still finish.","你已停止接收。已提交的请求可能仍会完成。"],
  stream_lost:["The connection closed before the final report.","连接中断，未收到最终报告。"],
  understand:["Understand the question","理解问题"], plan:["Plan checks","规划核查"], report:["Report","报告"],
  review:["Review past results","复核历史结果"], dataset:["Check a dataset","审查数据集"], citation:["Look up a citation","查询题录"],
  identity:["Verify identity","核对身份"], evidence:["Assess evidence","评估证据"], scope:["Clarify scope","明确范围"],
  archive_review:["Verify saved results","核查历史结果"], snapshot_lookup:["Read archived records","查阅数据库快照"],
  table_audit:["Audit table and splits","检查表格与划分"], structure_inventory:["Inspect PDB file","检查结构文件"],
  binder_inventory:["Inspect binder PDB","检查 Binder 文件"], binder_snapshot:["Read binder record","查阅 Binder 快照"],
  pdb_publication:["RCSB primary citation","RCSB 原始论文题录"],
  duplicate_structure:["Both roles received the same file. Verify the attachments.","两个角色收到的是同一份文件，请核对附件。"],
  publication_found:["Retrieved the primary citation.","已取得原始论文题录。"],
  citation_match:["The primary citation matches the supplied PMID.","原始论文与所给 PMID 一致。"],
  citation_conflict:["The primary citation has a different PMID.","原始论文的 PMID 与所给编号不一致。"],
  citation_id_missing:["The primary citation has no verifiable PMID.","原始题录中没有可核实的 PMID。"],
  citation_absent:["RCSB did not supply a primary citation.","RCSB 未提供原始论文题录。"],
  citation_input_required:["Supply a PDB ID, DOI or PMID to look up a citation.","请提供 PDB 编号、DOI 或 PMID 以查询题录。"],
  ambiguous_pmid:["Use one consistent PMID in the question and materials.","问题和材料中请只保留同一个 PMID。"],
  target_conflict:["The target ID differs from the ID in the question. Confirm the reference.","靶点编号与问题中的编号不同，请核对所指记录。"],
  publication_unchecked:["The link to the PDB publication was not checked.","未核对 PDB 与原始论文的关联。"],
  pmid_unchecked:["The supplied PMID was not checked independently.","未单独核查所给 PMID。"],
  identity_review_incomplete:["Some supplied records or PDB files remain unchecked.","部分编号或结构文件尚未核查。"],
  provider_error:["The citation service did not respond successfully.","题录服务请求失败。"],
  invalid_record:["The returned record could not be verified.","未能验证返回的记录。"],
  pubmed:["PubMed citation","PubMed 题录"], "semantic-scholar":["Semantic Scholar citation","Semantic Scholar 题录"],
  user:["User","用户"], model:["Model","模型"], rule:["Rule","规则"], replay:["Archive","历史回放"], snapshot:["Snapshot","快照"],
  harness:["Protein Harness","Protein Harness"], tool:["Tool","工具"], unconfirmed:["No final result","尚无最终结果"],
  "agent.checking":["Checking model access","检查模型权限"], "agent.started":["OpenAI connected","已连接 OpenAI"],
  "agent.submitted":["Evidence cited","模型已引用证据"], "agent.completed":["OpenAI call finished","OpenAI 调用已结束"],
  api_key_missing:["Set OPENAI_API_KEY in the project .env.","请在项目 .env 中配置 OPENAI_API_KEY。"],
  api_model_unavailable:["Could not verify API access to this model.","无法确认项目 API 对该模型的访问权限。"],
  api_access_denied:["API access denied.","API 拒绝访问。"],
  api_limit:["API rate or spending limit reached.","API 遇到限流或额度限制。"],
  codex_model_changed:["Stopped because the provider changed the model.","服务端改变了模型，任务已停止。"],
  codex_failed:["Could not complete the OpenAI request.","OpenAI 请求未完成。"],
  codex_timeout:["OpenAI timed out.","OpenAI 请求超时。"], codex_budget:["Tool limit reached.","已达到工具调用上限。"],
  codex_no_submission:["No verified evidence was submitted.","模型未提交可核实的证据。"],
  requested_check_missing:["The main check is still missing.","本次核查尚未覆盖主要问题。"],
  live:["Live","实时"], running:["Running","执行中"], completed:["Completed","已完成"], failed:["Failed","失败"],
  interrupted:["Interrupted","已中断"], cancelled:["Stopped","已停止"], needs_input:["Review needed","待补充"],
  "policy.decision":["Local policy decision","本地规则决策"],
  model_unavailable:["Local classifier unavailable. Used rules.","本机分类模型不可用，改用规则。"],
  server_restart:["Worker stopped before the task finished.","服务中断，任务未完成。"],
  user_stop:["Stopped by user.","用户已停止任务。"],
  "task.created":["Question received","收到问题"], "model.started":["Classifying locally","正在本机识别意图"],
  "model.completed":["Model classification","模型分类"], "model.failed":["Model unavailable","模型不可用"],
  "question.parsed":["Task and missing inputs","任务和信息缺口"], "plan.created":["Execution plan","执行计划"],
  "plan.revised":["Updated plan","计划调整"], "decision.recorded":["Decision","判断"], "feedback.recorded":["Review findings","核对发现"],
  "tool.started":["Started","开始"], "tool.completed":["Returned","已返回"], "tool.failed":["Failed","失败"],
  "stage.started":["Stage started","阶段开始"],
  checks_passed:["The saved search and repeat checks passed.","归档的搜索与重复评分检查均通过。"],
  checks_failed:["The saved scores did not meet every check.","归档评分未通过全部检查。"],
  baseline_retained:["The run retained the starting molecule.","该任务保留了起始分子。"],
  record_found:["The local snapshot contains this identifier.","本地快照有对应编号的记录。"],
  record_missing:["No matching local record. Check the identifier or supply an archive.","未找到对应快照，请核对编号或提供归档。"],
  file_inventoried:["Counted PDB atoms and chains. Structural quality was not evaluated.","已统计 PDB 原子和链，尚未评估结构质量。"],
  citation_found:["The returned citation matches the requested PMID.","题录编号与请求的 PMID 一致。"],
  overlap_detected:["An ID appears in more than one split.","发现跨数据划分重复的编号。"],
  ids_disjoint:["No shared ID detected across the supplied splits. Other leakage is still possible.","所提供的划分间未见重复编号，仍可能有其他泄漏。"],
  split_unverified:["Need an ID column and a split column to check overlap.","需要 ID 列和 split 列才能检查划分重叠。"],
  incomplete_table:["Some cells or split labels need review.","存在缺失值或无效划分。"],
  archive_missing:["Select a saved run for this review.","请为复核选择一份已有任务。"],
  choose_archive:["Multiple matching runs. Choose one under Materials.","有多条匹配记录，请在材料中选择一份。"],
  ambiguous_id:["Multiple identifiers found. Specify one target.","找到多个编号，请指定一个靶点。"],
  identity_conflict:["The ID and archive disagree. No link was made.","编号和归档不符，未关联。"],
  table_missing:["Attach a CSV table to check its contents.","请上传 CSV 表格以检查内容。"],
  identifier_missing:["Provide a record ID or PDB file.","请提供编号或 PDB 文件。"],
  experimental_evidence_required:["The available record alone does not establish functional activity.","仅凭当前记录无法确认功能活性。"],
  source_id_conflict:["Linked records contain conflicting identifiers. Verify the source before drawing a conclusion.","关联记录中的编号有冲突，请先核对出处。"],
  pmid_required:["Enter a PMID and select a provider to request a citation.","如需查询题录，请填写 PMID 并选择文献服务。"],
  context_only:["Names without a linked file or ID are saved as context only.","缺少对应文件或编号的名称仅作为研究背景记录。"],
  scope_required:["This workspace can verify records, citations, saved results and files. Editing and optimization are unavailable here.","此入口可核查记录、题录、归档和文件，无法执行编辑或优化。"],
  constraints_for_review:["Review free-text constraints manually. Only offline restrictions are enforced automatically.","文字约束需人工核对，当前只自动执行离线限制。"],
  offline:["External lookup skipped under the offline restriction.","按离线要求跳过外部查询。"],
  rate_limited:["The provider rate limit was reached.","上游服务已限流。"],
  not_found:["No matching record.","无匹配记录。"], verification_failed:["The saved data failed verification.","归档数据校验失败。"],
  invalid_csv:["Invalid CSV or row limit exceeded.","CSV 格式有误或行数超限。"],
  invalid_pdb:["No readable atom records.","未读取到有效原子记录。"],
  review_missing:["The saved run lacks a repeat check.","归档缺少复核记录。"],
}

export function researchView({ t, esc, icon, download, open }) {
  const $ = s => document.querySelector(s)
  const label = k => Object.hasOwn(units,k) ? t(...units[k]) : String(k ?? "").replaceAll("_"," ")
  const actorLabel = actor => actor==="harness" && hosted && current!=="public" ? t("Review service","云端核查") : label(actor)
  const stamp = time => new Date(time).toLocaleTimeString([], {hour12:false})
  const json = value => `<pre>${esc(JSON.stringify(value,null,2))}</pre>`
  const button = (id,text,cls="bare") => `<button type="button" id="${id}" class="${cls}">${text}</button>`
  let pending = {}, stream, controller, handle, token = 0, current = "", info = null, preview
  let events = [], focus = null, timer, unsubscribe, replay=false
  const dispose = () => {
    token++
    clearTimeout(timer)
    unsubscribe?.()
    unsubscribe=null
    stream?.close()
    controller?.abort()
    handle?.dispose()
    handle = null
  }
  function projectDraft() {
    const fields = $("#ask")?.elements
    if(fields && (fields.question.value.length>3000 || fields.constraints.value.length>1000)) {
      $("#problem").textContent=t(
        "Saved briefs allow 3,000 characters for the question and 1,000 for constraints. Shorten them to open a project, or run the review directly.",
        "项目文件最多保存 3000 字的问题和 1000 字的约束。请缩短后打开项目，或直接运行核查。",
      )
      return null
    }
    return {
      notes: fields?.question.value ?? "",
      constraints: fields?.constraints.value ?? "",
      criteria: fields?.criteria.value ?? "",
    }
  }
  function clearDraft() { pending = {} }
  function enableLocalChecks(fields, checks) {
    fields.provider.disabled=fields.provider.closest("label").hidden=true
    fields.target.placeholder="PDB / UniProt"
    fields.binder.placeholder=t("ID or name for context","编号或名称备注")
    const file=fields.structure.closest("label")
    file.firstChild.textContent=t("Target or reference · PDB","靶点或参考文件 · PDB")
    const binder=file.cloneNode(true)
    binder.firstChild.textContent="Binder · PDB"
    binder.querySelector("input").name="binder_structure"
    file.after(binder)
    if(checks.includes("crossref")) {
      const doi=document.createElement("label")
      doi.className="full"
      doi.innerHTML='DOI<input name="doi" maxlength="194" placeholder="10.1038/nsmb.1727">'
      fields.pmid.closest("label").after(doi)
      fields.doi.value=pending.doi||""
      fields.doi.oninput=()=>{ pending.doi=fields.doi.value }
    }
    $(".ask-wrap > p").textContent=t("Describe what you want to verify. The Harness selects checks from the materials you provide.","描述你想核实的问题，Harness 会根据问题和材料选择核查工具。")
    $("#agent-note").textContent=t(
      "GPT-5.4 nano receives the question, criteria, constraints and check verdicts. Public IDs may go to RCSB, UniProt and citation services. Files stay local. Write “offline” for local checks only.",
      "GPT-5.4 nano 会收到问题、成功标准、约束与核查判读。公开编号可能提交给 RCSB、UniProt 和题录服务。文件留在本机。填写“离线”仅执行本地核查。")
    const catalog=document.createElement("details")
    catalog.className="review-catalog"
    catalog.innerHTML="<summary>"+t("Available read-only checks","已接入的只读核查")+" · "+checks.length+"</summary>"+
      "<ul>"+checks.map(k=>"<li>"+esc(label(k))+"</li>").join("")+"</ul>"+
      "<small>"+t("These checks cover records and files. They cannot establish binding or edit proteins.","可核对记录和文件，无法据此确认结合或编辑蛋白质。")+"</small>"
    $("#materials").after(catalog)
    $("#ask-identity").insertAdjacentHTML("beforebegin",button("ask-citation",t("Trace a PDB citation","追溯 PDB 题录")))
    $("#ask-citation").onclick=()=>{
      fields.question.value=t("Does the primary citation for PDB 3K1K match PMID 20010839? Verify the PMID independently.","PDB 3K1K 的原始论文编号是否为 PMID 20010839？请独立核对题录。")
      fields.question.dispatchEvent(new Event("input",{bubbles:true}))
      fields.question.focus()
    }
  }
  function gluePreset(form,notify) {
    const preset=document.createElement("details")
    preset.className="review-catalog glue-preset"
    preset.innerHTML='<summary>'+t("Molecular Harness · CRBN–X–YY1","分子 Harness · CRBN–X–YY1")+'</summary>'+
      '<p>'+t("Start from LWK for up to 5 rounds. After each new design evaluation the agent reviews the evidence and chooses whether to continue or stop. Each round allows up to 10 calls and 2 new predictions.",
        "以 LWK 为起点，最多运行 5 轮。每次获得新的候选评估后，Agent 复盘并决定继续或停止。每轮最多调用 10 次工具，新增 2 组结构预测。")+'</p>'+
      '<p>'+t("Local Qwen runs offline. The metered OpenAI option sends the task, tool feedback and memory summary to OpenAI.","本地 Qwen 离线运行。OpenAI 选项会发送任务、工具反馈和记忆摘要，按量计费。")+'</p>'+
      button("run-glue",t("Run local agent","运行本地 Agent"),"primary")+
      button("run-glue-openai",t("Run with OpenAI GPT-5.4 nano","使用 OpenAI GPT-5.4 nano 运行"),"bare")
    form.querySelector(".ask-controls").before(preset)
    const fields=form.elements, review=form.querySelector('[type="submit"]')
    const original=review.innerHTML
    let suggested=false
    function suggest() {
      const q=[fields.question, fields.target, fields.binder, fields.ligand].map(f=>f.value).join(" ")
      const match=/CRBN|Q96SW2|7U8F/i.test(q) && /YY1|P25490/i.test(q) &&
        /编辑|设计|筛选|分子胶|优化|三元|小分子|复合物|稳定|edit|design|glue|optimi[sz]e|molecule|stable|complex|ternary|[-–—]\s*x\s*[-–—]/i.test(q)
      if(match===suggested) return
      suggested=match
      preset.open=match
      review.innerHTML=match?t("Review evidence only","仅核查证据"):original
      review.classList.toggle("primary",!match)
      review.classList.toggle("bare",match)
    }
    form.addEventListener("input",suggest)
    for(const example of ["#ask-identity","#ask-example"]) $(example).addEventListener("click",suggest)
    suggest()
    const starts=preset.querySelectorAll("button")
    for(const start of starts) start.onclick=async()=>{
      starts.forEach(btn=>btn.disabled=true)
      notify("")
      try {
        const res=await fetch(api+(start.id==="run-glue-openai"?"/glue/openai":"/glue"),{method:"POST",headers:{"X-LigOpt-Research":"1"}})
        const data=await res.json()
        if(!res.ok || !validID.test(data.id)) {
          notify(data.error==="busy" ? t("Design already running.","已有设计任务在运行。") : label(data.error))
          return
        }
        if(form.isConnected) open(data.id)
      } catch { notify(t("Local server unavailable.","本机服务不可用。")) }
      finally { starts.forEach(btn=>btn.disabled=false) }
    }
  }
  function agentOutcome(r) {
    const link=(name,text)=>`<a class="accent" href="${api}/${current}/${esc(name)}" download="${esc(name)}">${esc(text)}</a>`
    const category={case:t("Case evidence","案例证据"),agent_choice:t("Agent choice","工具选择"),workflow:t("Workflow","工作流"),uncertain:t("Unresolved","证据不足")}
    const reason={
      incomplete_support:t("Incomplete support for this design","该候选部分测试未达标"),
      missing_comparison:t("Missing control","缺少对照"),
      untested_proposal:t("No direct measurement of the objective","尚未针对目标做直接测量"),
      no_committed_decision:t("No final decision","缺少最终决策"),
      selected_without_support:t("Submitted despite zero passing tests","所选分子没有达标的测试"),
      no_new_measurement:t("No new molecule tested","没有测量新分子"),
      docking_cutoff_missed:t("Docking cutoff missed","对接改善未达阈值"),
      prior_assay_cutoff_missed:t("Prior reported assay below target","上次回填的实验读数未达阈值"),
      cached_replay:t("Replayed prediction, no independent replicate","复用已有预测，未增加独立重复"),
      unexplained_tie:t("Same result as the lead, omitted from rationale","与首选在同一条件下结果相同，提交理由未提及"),
      no_pair_measurement:t("No ternary evidence","缺少三元结构证据"),
      background_without_ligand:t("Background contact without ligand","无配体也存在接触"),
      action_rejected:t("Action rejected","调用被拒绝"),tool_unavailable:t("Unavailable tool","工具不可用"),
      no_observed_failure:t("No clear failure recorded","未记录到明确失败"),
    }
    const why={
      added_group_misses_YY1:t("Added group outside YY1 contact range","新增基团离 YY1 超过 4 Å"),
      PredictionBudgetExceeded:t("Fresh prediction budget exhausted","新预测额度已用完"),
      PredictionMemoryError:t("Predictor ran out of GPU memory","结构预测时显存不足"),
    }
    const role={measure_control:t("Control","对照"),propose_design:t("Proposal","提案"),
      secondary_diagnostic:t("Secondary test","辅助测试"),investigate:t("Inspection","查询")}
    const target=k=>({control:t("Control","对照"),any_new:t("New design","新设计")})[k]||k
    const evidence=f=>[category[f.category],reason[f.reason]||f.reason,f.design,f.method,f.condition,f.tool,f.choice,why[f.detail]||f.detail,
      f.hits!=null?f.hits+"/"+f.total:f.contacts!=null?f.contacts+"/"+f.total:null,f.controls?.join(", "),
      f.problems?.map(p=>why[p]||p).join(", "),f.available?.join(", ")].filter(Boolean).map(esc).join(" · ")
    const lead=r.candidates.find(x=>x.candidate_id===r.review.recommended)
    const stopLabel={
      model_stop:t("Agent chose to stop","Agent 主动停止"),
      round_limit:t("Round limit reached","已达轮数上限"),
      call_limit:t("Call limit reached","已达调用上限"),
    }
    const files=lead?`<p><strong>X = ${esc(lead.name)}</strong> · ${link(lead.candidate_id+".cif","3D CIF")} · ${link(lead.candidate_id+".sdf","SDF")} ·
      <a class="accent" href="#experiments/${current}">${t("Experimental feedback","实验反馈")} →</a></p>` :
      `<p>${t("No candidate submitted for experimental follow-up.","本轮没有提交实验候选。")}</p>`
    const structures=r.candidates.filter(c=>c.structure&&c!==lead).map(c=>
      `<p>${esc(c.name)} · ${link(c.candidate_id+".cif","3D CIF")} · ${link(c.candidate_id+".sdf","SDF")}</p>`).join("")
    return `<div class="agent-outcome"><h2>CRBN–X–YY1 · ${esc(r.execution)}</h2>${files}
      ${r.round_limit?`<p>${t("Rounds","实际轮数")} · ${r.rounds.length} / ${esc(r.round_limit)} · ${esc(stopLabel[r.stop_reason]||r.stop_reason)}</p>`:""}
      ${structures?`<details><summary>${t("Other structures","其他结构")}</summary>${structures}</details>`:""}
      <small>${t("Predictions only. Molecular stability remains unverified.","计算预测尚未证实复合物稳定性。")}</small>
      <div class="agent-rounds">${r.rounds.map((trial,i)=>{
        const ref=trial.reflection, prev=trial.follow_through
        const continuing=trial.decision?.decision==="continue"
        const findings=trial.diagnostics||ref?.findings
        return `<section><h3>${t("Round ","第 ")}${i+1}${t(""," 轮")} · ${continuing?t("Continue","继续下一轮"):esc(trial.selected.join(", ")||t("No selection","暂不提交"))}</h3>
          <small>Memory Bank · ${t("Read","读取")} ${trial.memory_read} · ${t("Saved","存入")} ${esc(trial.episode_id.slice(0,10))}</small>
          <p>${trial.actions.map(a=>`<span class="agent-action">${esc(a.tool)} · ${esc(a.choice)}</span>`).join(" ")}</p>
          ${prev?`<p>${t("Previous suggestion","上轮建议")} · ${esc(prev.suggested)} · ${prev.tool_used?t("Tool used","本轮已调用"):t("Tool skipped","本轮未调用")}
            ${prev.target?`<br>${esc(target(prev.target))} · ${prev.target_measured?t("Target measured","目标已测量"):t("Target unmeasured","目标未测量")} · ${esc(prev.matched_tests.map(x=>x.join(" / ")).join(", ")||"—")}`:""}
            <br>${t("Different tests vs previous round (can include cache)","与上轮不同的测试（可能含缓存）")} · ${esc(prev.new_tests_vs_previous.map(x=>x.join(" / ")).join(", ")||"—")}</p>`:""}
          ${ref?`<div class="agent-reflection"><strong>${t("Reflection","失败复盘")}</strong><p>${evidence(ref.focus)}</p>
            <p>${t("Unverified next hypothesis","待检验的改进假设")} · ${esc(ref.next_tool)} · ${esc(target(ref.target)||"")} · ${ref.conflicts?.length?t("Conflicting free-text suggestion excluded","文字与所选工具或分子冲突，已排除该段文字"):esc(ref.proposed_change||"")}</p></div>
            <details><summary>${t("All findings","全部诊断")} · ${findings.length}</summary>${findings.map(f=>`<p>${evidence(f)}</p>`).join("")}</details>`:""}
          ${trial.decision?`<p><strong>${continuing?t("Continue","继续"):t("Stop","停止")}</strong> · ${esc(trial.decision.reason)}</p>`:""}
          <details><summary>${t("Measurements and policy updates","观测与策略更新")}</summary>
          ${trial.observations.map(o=>`<p>${esc([o.design,o.method,o.condition,o.hits!=null?t("Hits ","命中 ")+o.hits+"/"+o.total:o.binary_vina,
            o.bridges!=null?t("Bridges ","配体接触 ")+o.bridges+"/"+o.total:"",
            o.protein_contacts!=null?t("Protein proximity ","蛋白接近 ")+o.protein_contacts+"/"+o.total:"",
            o.cached?t("cache","缓存"):o.cached===false?t("new prediction","新预测"):""].filter(Boolean).join(" · "))}</p>`).join("")}
          ${Object.keys(trial.repetition_without_measurement||{}).length?`<p>${t("Repeated actions in prior rounds with no design measurement","过去未测新分子的轮次中，各类动作重复次数")} · ${esc(Object.entries(trial.repetition_without_measurement).map(([k,n])=>(role[k]||k)+" × "+n).join(", "))}</p>`:""}
          <small>${t("Feedback by tool, from −1 to 1","分工具反馈，范围 −1 至 1")}</small>
          ${trial.advice.map(a=>`<p>${esc([a.design,a.method,a.credit].join(" · "))}</p>`).join("")}</details></section>`
      }).join("")}</div>
      <p>${link("comparison.csv",t("Observations CSV","观测 CSV"))} · ${link("results.json",t("Full record JSON","完整记录 JSON"))}</p></div>`
  }
  function glueOutcome(row) {
    if(row.status!=="completed") return "<p>"+esc(label(row.data.reason||row.status))+"</p>"
    const r=row.data
    if(r.protocol==="ligopt-agent-1") return agentOutcome(r)
    const title=t("CRBN–X–YY1 geometry screen","CRBN–X–YY1 三元几何筛选")
    const baseline=r.candidates.find(c=>c.panel==="parent")
    const controls=["F@25","F@24","Me@24","Cl@17","F@9","Me@9"]
    const missing=controls.filter(name=>!r.candidates.some(c=>c.name===name))
    const coverage=r.protocol==="crbn-yy1-2"?'<p>'+t("Reference edits","预设对照")+' '+
      (controls.length-missing.length)+'/'+controls.length+(missing.length?
        ' · '+t("Absent from this run","本次未纳入")+' '+esc(missing.join(", ")):"")+'</p>':""
    const link=(name,text)=>'<a class="accent" href="'+api+'/'+current+'/'+esc(name)+'" download="'+esc(name)+'">'+esc(text)+'</a>'
    const nameOf=id=>r.candidates.find(c=>c.candidate_id===id)?.name||t("None","暂无")
    const lead=r.review?.recommended
    const assay=lead && r.protocol==="crbn-yy1-2" ? '<p><b>X = '+esc(nameOf(lead))+'</b> · '+
      link(lead+".cif",t("Predicted ternary structure (CIF)","三元预测结构 CIF"))+' · '+link(lead+".sdf",t("Ligand X (SDF)","小分子 X 的 SDF"))+
      ' · <a class="accent" href="#experiments/'+current+'">'+t("Compare X, LWK and no ligand","实验比较 X、LWK 和无配体")+' →</a></p><p>'+
      t("Parent poses contacting YY1","母体接触 YY1 的模型数")+' '+esc(baseline.poses_with_YY1)+'/6 · '+
      t("OpenFold3 without ligand, YY1 zinc finger 2 within 4 Å of CRBN","无配体 OpenFold3 中 YY1 第二锌指距 CRBN 不超过 4 Å")+' '+esc(r.review.apo_openfold3)+'/5</p>':""
    const review=r.review?assay+'<p><b>'+esc(r.execution)+'</b> · '+t("Primary leader","三元初筛首位")+' '+esc(nameOf(r.ternary_selected))+
      ' · '+t("CRBN-only docking","仅 CRBN 对接")+' '+esc(nameOf(r.binary_submitted))+
      '</p><p>'+esc(r.review.conclusion)+'</p><p>'+link("report.html",t("Interactive HTML","交互报告 HTML"))+' · '+
      link("CRBN_YY1.pdf",t("Two-page PDF","两页 PDF"))+' · '+link("comparison.csv",t("All checks CSV","复核对比 CSV"))+
      (r.passed.length?' · '+link("shortlist.sdf",t("Shortlist SDF","入选 SDF")):'')+' · '+link("results.json",t("Results JSON","结果 JSON"))+'</p>':""
    const items=r.candidates.slice().sort((a,b)=>(a.rank??999)-(b.rank??999)).map(c=>{
      const id=c.candidate_id
      const counts=[c["valid_4.0A_seed_17"],c["valid_4.0A_seed_101"]]
      const score=c.panel==="parent" ? t("Parent","母体") : counts.map(n=>n+"/3").join(" · ")
      return '<details><summary>'+esc([c.rank?"#"+c.rank:"", c.name, id, score].filter(Boolean).join(" · "))+'</summary>'+
        (c.local!=null?'<p>307 · '+esc(c.holdout)+'/3　OpenFold3 · '+esc(c.openfold3)+'/5　'+t("Local","局部")+' · '+esc(c.local)+'/6</p>':"")+
        '<p><code>'+esc(c.smiles)+'</code></p>'+
        (c.valid_poses ? link(id+".sdf","SDF")+" · "+link(id+".cif","mmCIF") : "")+
        '<p>'+t("Median anchor RMSD","锚定部分 RMSD 中位数")+" "+esc(c.median_anchor_rmsd_A)+" Å</p></details>"
    }).join("")
    return '<h2>'+title+' · '+esc(r.passed.length)+t(" passed"," 个通过")+'</h2>'+review+coverage+
      '<p>edit_ligand × '+esc(r.tool_calls_by_name.edit_ligand)+' · evaluate_candidate × '+esc(r.tool_calls_by_name.evaluate_candidate)+' · submit_candidate × '+esc(r.tool_calls_by_name.submit_candidate)+'</p>'+
      '<p>'+t("Valid added-group contacts within 4 Å, by seed (17 and 101). Each seed needs ≥2/3. Vina is a separate CRBN-only check.",
        "新增基团在 4 Å 内接触 YY1 且几何合格的次数，按种子 17 和 101 分列。每组至少 2/3 才通过。Vina 仅用于 CRBN 单受体检查。")+'</p>'+
      '<p>'+link("candidates.csv",t("Download comparison","下载对比表"))+' · '+link("candidates.sdf",t("Ligand set (SDF)","配体合集 SDF"))+'</p>'+
      '<small>'+t("The models cannot establish stability, recruitment or degradation.","结构预测不能证明稳定性、招募或降解。")+'</small>'+items
  }
  function readyForReview(data) {
    return data?.format==="ligopt-research-1" && data.harness?.provider==="openai" && data.harness.model==="gpt-5.4-nano" &&
      data.harness.authentication?.includes("api_key")
  }
  async function localInfo() {
    const res = await fetch(api,{signal:AbortSignal.timeout(5000)})
    if(!res.ok) throw Error("unavailable")
    return res.json()
  }
  async function registeredChecks() {
    if(!local) return []
    const data=await localInfo()
    return readyForReview(data) && Array.isArray(data.harness.review_checks) ?
      data.harness.review_checks.map(name=>({name,title:label(name)})) : []
  }
  function composer() {
    return `<div class="ask-wrap">
      <h1>${t("Ask a <em>research</em><br>question", "从<em>科研问题</em>开始")}</h1>
      <p>${hosted?t("Trace a PDB record to its paper and assess what the evidence supports.","从 PDB 记录追溯原始论文，评估研究证据能支持哪些结论。"):t("Review a saved run or trace a source.", "核查历史结果或追溯资料来源。")}</p>
      <form id="ask" class="ask">
        <textarea name="question" aria-label="${t("Question","研究问题")}" placeholder="${t("What does the evidence support?", "你想了解什么？")}" rows="3" maxlength="2400" required></textarea>
        <div class="material-grid brief-options">
          <label>${t("Constraints","研究约束")}<input name="constraints" maxlength="800" placeholder="${t("Optional","可选")}"></label>
          <label>${t("Success criteria","成功标准")}<input name="criteria" maxlength="1000" placeholder="${t("Optional","可选")}"></label>
        </div>
        <details id="materials"><summary>${t("Attach IDs or files","添加编号或文件")}</summary>
          <div class="material-grid">
            <label class="full">${t("Local archive","本机归档")}<select name="archive"><option value="">${t("Auto-match a single ID","按编号唯一匹配")}</option></select></label>
            ${[["target",t("Target ID","靶点编号")],["binder","Binder"],["ligand","Ligand"],["pmid","PMID"]].map(([k,v])=>`<label>${v}<input name="${k}" maxlength="${k==="pmid"?9:k==="target"?80:120}"></label>`).join("")}
            <label class="full">${t("Citation service · sends only the PMID","题录服务 · 仅发送 PMID")}<select name="provider"><option value="">${t("No citation lookup","不查询题录")}</option><option value="pubmed">PubMed</option><option value="semantic-scholar">Semantic Scholar</option></select></label>
            <label>PDB / ENT<input type="file" name="structure" accept=".pdb,.ent"></label>
            <label>CSV<input type="file" name="table" accept=".csv"></label>
          </div>
          <small>${t("Files stay local. History stores the question, labels, checksums and summaries. Reattach files for a new check.", "文件留在本机。历史保留问题、名称、文件摘要和检查结果。重新检查时请再次选择附件。")}</small>
        </details>
        <div class="ask-controls">
          <div id="ask-model" hidden><strong>GPT-5.4 nano</strong><small>${t("Metered API","API 按量计费")}</small></div>
          <button type="submit" class="primary" disabled>${icon("play",15)}${t("Run workflow","运行工作流")}</button>
        </div>
        <small id="agent-note" hidden>${t("GPT-5.4 nano reviews your question, constraints, criteria and check results. Files stay local.","GPT-5.4 nano 将核查问题、约束、成功标准和工具结果。附件留在本机。")}</small>
        <div id="ask-error" role="status"></div>
      </form>
      <div class="ask-examples">${local ? `<a href="#experiments" class="experiment-open">${t("Ligand design & assays","配体设计与实验反馈")}</a>` : ""}<a href="#harness" id="show-harness">Protein Harness</a>${button("ask-example",t("Try a saved run","试用归档复核"))}${button("ask-identity",t("Check P00520","核对 P00520"))}${button("show-history",t("History","任务历史"))}</div>
      <div id="history-list" hidden></div>
      </div>`
  }
  function bindComposer() {
    const form = $("#ask"), fields = form.elements, submit = form.querySelector('[type="submit"]')
    const notify = msg => { if(form.isConnected) $("#ask-error").textContent=msg }
    fields.question.value = pending.question || ""
    for (const k of ["target","binder","ligand","constraints","criteria","provider","pmid"]) fields[k].value = pending[k] || ""
    $("#materials").open = !!pending.previous
    $("#ask-identity").onclick = () => { fields.question.value=t("Which organism does P00520 refer to?", "P00520 的物种和记录来源是什么？"); fields.question.focus() }
    $("#show-history").onclick=()=>{ $("#history-list").hidden=!$("#history-list").hidden }
    $("#ask-example").onclick=()=>{
      const r=info?.archives.find(x=>x.method==="iterative") || info?.archives[0]
      if(!r) return notify(t("No saved runs here yet.","暂无本机归档。"))
      fields.archive.value=r.id
      fields.target.value=r.uniprot||r.pdb||""
      fields.question.value=t("Did the archived results pass the repeat checks?","这份历史结果通过重复计算检查了吗？")
      $("#materials").open=true
      fields.question.focus()
    }
    const unavailable=()=>{
      if(!form.isConnected) return
      $("#materials").hidden=true
      $("#show-history").hidden=$("#ask-example").hidden=true
      $("#ask-model").hidden=$("#agent-note").hidden=true
      submit.textContent=t("Create a project","创建项目")
      submit.disabled=false
      notify(t("Open the local Protein Harness to run checks. This page only saves a project brief.","此页可整理项目问题。运行核查请打开本机 Protein Harness。"))
      form.onsubmit=e=>{
        e.preventDefault()
        document.querySelector('[data-act="question"]').click()
      }
    }
    if(hosted) {
      fields.question.maxLength=4800
      fields.constraints.maxLength=1200
      fields.question.placeholder=t("Ask about a public record. Include a PDB ID, UniProt accession, PMID or DOI.","请输入科研问题，可直接写入 PDB 编号、UniProt 编号、PMID 或 DOI。")
      fields.target.maxLength=10
      fields.target.placeholder="P00520 / 1IEP"
      fields.pmid.placeholder="PubMed"
      for(const k of ["archive","binder","ligand","provider"]) {
        fields[k].disabled=true
        fields[k].closest("label").hidden=true
      }
      $("#materials small").textContent=t("Only counts leave this browser for CSV and PDB files. Public IDs may go to UniProt, RCSB, PubMed, Europe PMC or Crossref. History stays in this tab.","CSV 和 PDB 只发送统计值。公开编号可能发送至 UniProt、RCSB、PubMed、Europe PMC 或 Crossref。历史仅保存在本标签页。")
      $("#ask-model").hidden=$("#agent-note").hidden=false
      $("#ask-model small").textContent=t("Evidence review","证据核查")
      $("#agent-note").textContent=t("Use public information only. GPT-5.4 nano receives the brief and evidence. File contents stay in your browser.","GPT-5.4 nano 将核查问题、约束、成功标准和证据。请仅填写公开信息，附件原文留在浏览器。")
      const example=document.createElement("button")
      example.type="button"
      example.className="bare"
      example.id="ask-evidence"
      example.textContent=t("Try 3K1K","试用 3K1K")
      example.onclick=()=>{
        fields.target.value=fields.pmid.value=""
        fields.question.value=t("What evidence do PDB 3K1K and its primary paper provide for direct GFP binding and a change in fluorescence? Do they establish suitability for quantitative detection?","请结合 PDB 3K1K 及其原始论文，评估 GFP 与纳米抗体直接结合和荧光变化的证据。现有证据足以支持定量检测吗？")
        fields.question.dispatchEvent(new Event("input",{bubbles:true}))
        fields.question.focus()
      }
      $("#ask-identity").before(example)
      $("#ask-example").textContent=t("View a saved review","查看核查回放")
      $("#ask-example").onclick=()=>{location.hash="#research/public"}
      $("#ask-identity").onclick=()=>{
        fields.question.value=t("Which organism does P00520 refer to?", "P00520 的物种和记录来源是什么？")
        fields.target.value=""
        fields.question.focus()
      }
      $("#history-list").innerHTML=recentReviews().map(r=>`<a href="#research/${esc(r.id)}"><span>${esc(r.question)}</span><small>${stamp(r.started)} · ${esc(label(r.status))}</small></a>`).join("")||t("No reviews in this tab.","本标签页暂无核查记录。")
      submit.disabled=false
    } else if (!local) { unavailable(); return }
    else localInfo().then(data=>{
      if (!form.isConnected || data.format!=="ligopt-research-1") return unavailable()
      info=data
      if(data.harness?.review_checks?.includes("binder_inventory")) enableLocalChecks(fields,data.harness.review_checks)
      const ready=readyForReview(data)
      if(data.harness?.crbn_yy1) gluePreset(form,notify)
      $("#ask-model").hidden=$("#agent-note").hidden=false
      if(!ready) notify(t("GPT-5.4 nano is unavailable. Check the local Harness configuration.","GPT-5.4 nano 暂不可用，请检查本机 Harness 配置。"))
      for(const r of data.archives) {
        const name=[r.pdb,r.uniprot,r.method,r.id.slice(0,7)].filter(Boolean).join(" · ")
        fields.archive.add(new Option(name,r.id))
      }
      fields.archive.value=pending.archive || ""
      $("#history-list").innerHTML=data.history.map(r=>`<a href="#research/${esc(r.id)}"><span>${esc(r.question)}</span><small>${r.requested_model?esc(r.requested_model)+" · ":""}${stamp(r.started)} · ${esc(label(r.status))}</small></a>`).join("") || t("No recorded tasks.","暂无任务记录。")
      submit.disabled=!ready
    }).catch(unavailable)
    form.oninput=()=>{
      for (const k of ["question","archive","target","binder","ligand","constraints","criteria","provider","pmid"]) pending[k]=fields[k].value
    }
    form.onsubmit=e=>{
      e.preventDefault()
      const payload=Object.fromEntries(new FormData(form))
      payload.previous=pending.previous||""
      runWorkflow(form,submit,notify,payload,{structure:fields.structure.files[0],binder_structure:fields.binder_structure?.files[0],table:fields.table.files[0]})
    }
  }

  function bindProjectWorkflow(target, file) {
    const form = $("#project-workflow"), submit = form.querySelector('[type="submit"]')
    const note = $("#project-note"), question = $("#notes")
    const notify = msg => { if(form.isConnected) $("#project-error").textContent=msg }
    question.required=true
    const unavailable=()=>{
      note.textContent=t("Open Protein Harness locally to run a review. You can still save this brief.","请打开本机 Protein Harness 运行核查。当前仍可保存研究需求。")
    }
    if(hosted) {
      note.textContent=t("GPT-5.4 nano checks the evidence. Use public data only. Only counts are sent for local files. Linked reports stay local.","GPT-5.4 nano 将核查证据。请仅填写公开信息。本地文件仅发送统计值，关联报告留在本机。")
      submit.disabled=false
    } else if(local) {
      note.textContent=t("Checking the local Harness…","正在连接本机 Harness…")
      localInfo().then(data=>{
        if(!readyForReview(data)) return unavailable()
        note.textContent=t("GPT-5.4 nano reviews the brief and check results via the metered API. Files and linked reports stay local.","GPT-5.4 nano 将通过按量计费的 API 核查需求和工具结果。文件和关联报告留在本机。")
        submit.disabled=false
      }).catch(unavailable)
    } else unavailable()

    form.onsubmit=e=>{
      e.preventDefault()
      // Only forward the visible brief and reference, never optional project records.
      runWorkflow(form,submit,notify,{
        question:question.value, constraints:$("#constraints").value, criteria:$("#criteria").value,
        target:target.pdb||target.uniprot||"", pmid:"",
      },{structure:file})
    }
  }

  async function runWorkflow(form,submit,notify,payload,files) {
    if(submit.disabled) return
    const criteria=payload.criteria.trim()
    delete payload.criteria
    payload.question=payload.question.trim()
    if(!payload.question) return notify(t("Enter a research question.","请输入研究问题。"))
    // Both review APIs accept free text for the question and a separate constraints field.
    if(criteria) payload.question+="\n\n"+t("Success criteria","成功标准")+"\n"+criteria
    const limit=hosted?4800:2400
    if([...payload.question].length>limit) return notify(t(
      `Shorten the question and success criteria to ${limit} characters combined, including the heading.`,
      `请缩短研究问题和成功标准，含标题最多 ${limit} 个字符。`))
    if([...payload.constraints].length>(hosted?1200:800)) return notify(t(
      "Shorten the constraints to fit this review service.","研究约束超出当前服务的长度限制，请缩短。"))
    payload.engine="codex_api"
    submit.disabled=true
    notify("")
    try {
      for(const k of ["structure","table","binder_structure"]) {
        if(k==="binder_structure" && !(k in payload)) continue
        const file=files[k]
        if(file && file.size>(k==="table"?2000000:10000000)) throw Error("size")
        payload[k]=file?await file.text():""
      }
      if(!form.isConnected) return
      if(hosted) {
        const input=cloudInput(payload)
        await submitReview(input,id=>{
          preview=payload.structure?{id,text:payload.structure}:null
          pending={}
          if(form.isConnected) open(id)
        })
        return
      }
      const res=await fetch(api,{method:"POST",headers:{"Content-Type":"application/json","X-LigOpt-Research":"1"},body:JSON.stringify(payload)})
      if(!res.ok) throw Error()
      const {id}=await res.json()
      if(!validID.test(id)) throw Error()
      preview=payload.structure||payload.binder_structure?{id,text:payload.structure,binder:payload.binder_structure}:null
      pending={}
      if(form.isConnected) open(id)
    } catch(err) {
      if(hosted && err.message!=="size") return notify(label(Object.hasOwn(units,err.message)?err.message:"review_failed"))
      notify(err.message==="size"?t("Limit CSV to 2 MB and PDB to 10 MB.","CSV 上限 2 MB，PDB 上限 10 MB。"):t("Could not start. Check the fields and local server.","无法启动，请核对输入和本机服务。"))
    } finally { submit.disabled=false }
  }
  function page() {
    return `<section class="run-desk" aria-label="${t("Research results","研究结果")}">
      <div class="run-heading"><div><small id="run-meta"></small></div>
        <div class="actions">${button("ask-again",t("Follow up","补充问题"))}${button("get-log",t("Export trajectory","导出轨迹"),"dark")}${button("stop-review",t("Stop","停止"),"primary")}</div>
      </div>
      <div class="review-grid">
        <aside class="card"><h2>${icon("workflow")}${t("Workflow","工作流程")}</h2><ol id="run-plan"></ol><div id="review-sources"></div><div id="structure-panel"></div></aside>
        <section class="card"><h2>${icon("layers")}${t("Agent activity","执行动态")}<small id="stream-state" role="status"></small></h2>
          <div id="event-log"></div></section>
      </div>
      <section class="card" id="review-outcome" hidden></section>
    </section>`
  }
  function entryName(row) {
    const data=row.data
    if(row.event==="plan.revised"&&!data.steps?.length&&data.round) return t("Ready to assess the evidence","准备评估已有证据")
    if (row.event.startsWith("task.") && row.seq>1) return label(row.status)
    if (row.event==="stage.started") return [label(row.stage),data.name,data.seed].filter(Boolean).join(" · ")
    if (row.event==="policy.decision") return label(row.event)+" · "+label(data.decision)
    if (row.event==="decision.recorded") return label(data.verdict)
    if (row.event.startsWith("tool.")) {
      const name=Object.hasOwn(units,data.tool)?label(data.tool):t(toolInfo(data.tool).en,toolInfo(data.tool).zh)
      return name+" · "+label(row.event)
    }
    return label(row.event)
  }
  function drawStructure(info, uploaded, role="") {
    const panel=$("#structure-panel")
    const draw=c=>{
      handle?.dispose()
      const canvas=panel.querySelector("canvas")
      const model=parsePDB(uploaded || info.backbone)
      handle=viewer(canvas,c?{...model,...pose(c.sdf)}:model)
    }
    try {
      panel.innerHTML=`<h3>${role?esc(role):uploaded?t("Attached PDB","所附 PDB"):t("Saved structure","归档结构")}</h3>
        <canvas tabindex="0" aria-label="${t("Structure preview","结构预览")}"></canvas>
        ${info?`<select aria-label="${t("Saved candidate","历史候选")}">${info.candidates.map(c=>`<option value="${c.id}" ${c.id===info.report.selected?"selected":""}>${c.id} · ${c.score}</option>`).join("")}</select>`:""}`
      const select=panel.querySelector("select")
      if (select) {
        select.onchange=()=>draw(info.candidates.find(c=>c.id===select.value))
        select.onchange()
      } else draw()
    } catch { panel.textContent=t("No structure preview available.","暂无可用结构预览。") }
  }
  function showAttachments(active) {
    const roles=[
      ["structure_inventory",t("Target / reference","靶点或参考文件"),preview.text],
      ["binder_inventory","Binder",preview.binder],
    ].filter(([tool,,text])=>text && events.some(e=>e.event==="tool.completed" && e.data.tool===tool))
    const selected=roles.find(([tool])=>tool===active)||roles[0]
    if(!selected) return
    drawStructure(null,selected[2],selected[1]+" · PDB")
    if(roles.length<2) return
    const tabs=document.createElement("div")
    tabs.className="file-roles"
    for(const [tool,name] of roles) {
      const tab=document.createElement("button")
      tab.type="button"
      tab.textContent=name
      tab.setAttribute("aria-pressed",String(selected[0]===tool))
      tab.onclick=()=>showAttachments(tool)
      tabs.append(tab)
    }
    $("#structure-panel").prepend(tabs)
  }
  async function loadStructure(row,generation) {
    const id=row.data.observation?.archive
    if(local && ["structure_inventory","binder_inventory"].includes(row.data.tool)) {
      if(preview?.id===current) showAttachments("structure_inventory")
      else if(!$("#structure-panel canvas")) $("#structure-panel").textContent=t("History keeps file summaries. Reattach files for a preview.","历史记录只保留文件摘要。重新附上文件即可预览。")
    } else if (preview?.id===current && row.data.tool==="structure_inventory") drawStructure(null,preview.text)
    if(!validID.test(id) || preview?.id===current) return
    try {
      const res=await fetch("./api/design/"+id,{signal:controller.signal})
      const result=readDesign((await res.json()).result)
      const value=row.data.observation
      if(result.report.selected!==value.selected || result.report.pdb!==value.pdb || result.report.uniprot!==value.uniprot) throw Error()
      if(generation===token) drawStructure(result)
    } catch { if(generation===token) $("#structure-panel").textContent=t("Structure unavailable.","结构不可用。") }
  }
  function verdict(finding) {
    const v = events[finding.evidence-1]?.data.observation
    const result = label(finding.verdict)
    if(!v) return result
    if(local && v.doi) return ["DOI "+v.doi,v.pmid&&"PMID "+v.pmid,v.title,result].filter(Boolean).join(" · ")
    if(finding.tool==="pdb_publication") return [v.identifier,v.pmid&&"PMID "+v.pmid,v.title,result].filter(Boolean).join(" · ")
    if(v.record) return [v.identifier,v.record.entry||v.record.title,v.record.organism].filter(Boolean).join(" · ")
    if(v.archive) {
      const title = [v.uniprot||v.pdb,v.selected].filter(Boolean).join(" · ")
      const passed = v.repeats.filter(r=>r.passed).length
      const counts = v.repeats.length && v.selected!==v.baseline ? t("Repeat checks","复核通过")+" "+passed+"/"+v.repeats.length : ""
      return [title,counts,result].filter(Boolean).join(" · ")
    }
    if(v.pmid) return ["PMID "+v.pmid,v.title,v.date].filter(Boolean).join(" · ")
    if(v.rows) return [v.rows+t(" rows"," 行"), v.missing_cells+t(" missing cells"," 个缺失单元格"),
      v.cross_split_ids==null?null:v.cross_split_ids+t(" shared IDs"," 个跨组编号"),result].filter(Boolean).join(" · ")
    if(v.atom_records) return [v.atom_records+t(" atom records"," 条原子记录"),(v.chain_count??v.chains?.length??0)+t(" chains"," 条链"),result].join(" · ")
    return result
  }
  function showRounds(row) {
    const items=[]
    const step=(name,mark,seq)=>items.push('<li><b class="'+(mark==="!"||mark==="?"?"attention":"")+'">'+mark+'</b>'+
      (seq?'<button type="button" class="bare" data-jump="'+seq+'">'+esc(name)+'</button>':esc(name))+'</li>')
    const mark=done=>done?"✓":row.status==="running"?"●":"!"
    step(label("understand"),mark(events.some(r=>r.event==="plan.created")),1)
    for(const entry of events) {
      if(!["review.started","review.reassessing"].includes(entry.event)) continue
      const n=entry.data.round
      const plan=events.find(r=>r.actor==="model"&&r.stage==="plan"&&r.data.round===n)
      step(t("Round ","第 ")+n+t(" · "," 轮 · ")+(n===1?label("plan"):t("Reassess","复核结果")),mark(plan),plan?.seq||entry.seq)
      if(!plan) continue
      const starts=events.filter(r=>r.parent===plan.seq&&r.event==="tool.started")
      plan.data.steps.forEach((tool,i)=>{
        const start=starts[i]
        const result=start&&events.find(r=>r.parent===start.seq&&r.event.startsWith("tool."))
        step(label(tool),!start?"·":result?.event==="tool.failed"?"!":mark(result),result?.seq||start?.seq)
      })
    }
    const done=events.find(r=>r.event==="report.generated")
    step(label("report"),row.status==="partial"||row.status==="needs_input"?"?":
      done?"✓":row.stage==="report"?mark(false):"·",done?.seq)
    $("#run-plan").innerHTML=items.join("")
    const calls=events.filter(r=>r.actor==="model"&&r.data.resolved_model)
    const sum=field=>calls.reduce((n,r)=>n+(r.data.usage?.[field]||0),0)
    const actions=events.filter(r=>r.event==="tool.started").length
    $("#review-sources").innerHTML='<h3>GPT-5.4 nano</h3><small>'+
      [esc(calls.at(-1)?.data.resolved_model),calls.length+t(" model responses"," 次模型返回")+" · "+actions+t(" tool calls"," 次工具调用"),
        sum("input_tokens")?t("Tokens in / out","输入 / 输出 token")+" · "+sum("input_tokens")+" / "+sum("output_tokens"):""
      ].filter(Boolean).join("<br>")+"</small>"
  }
  function evidenceLink(n) {
    if(!Number.isInteger(n)||!events[n-1]) return ""
    return '<button class="bare accent" data-jump="'+n+'">'+t("Evidence","证据")+" #"+n+"</button>"
  }
  function evidenceReport(row) {
    const {assessment=[],report_event,findings=[],gaps=[],reason}=row.data
    const title=assessment.length?t("Evidence assessment","证据评估"):t("Review status","核查状态")
    const generated=events[report_event-1]?.event==="report.generated"
    const sourceList=findings.map(f=>{
      const source=events[f.evidence-1]
      const title=source?.event==="tool.failed"?label(f.verdict):verdict(f)
      return '<p><strong>'+esc(label(f.tool))+'</strong> · '+esc(title)+' '+evidenceLink(f.evidence)+'</p>'
    }).join("")
    return '<h2>'+title+' · '+esc(label(row.status))+'</h2>'+
      (generated&&assessment.length?'<small>GPT-5.4 nano · '+t("Based on the records below","基于下方记录")+'</small>':"")+
      assessment.map(c=>'<div class="review-claim"><strong class="'+(c.support==="supported"?"":"attention")+'">'+
        esc(label(c.support))+'</strong><p>'+esc(c.conclusion)+'</p>'+c.evidence.map(evidenceLink).join(" ")+'</div>').join("")+
      (reason?'<p>'+esc(label(reason))+'</p>':"")+
      gaps.map(g=>'<p>'+esc(label(g))+'</p>').join("")+
      (findings.length?'<details open><summary>'+t("Source records and checks","来源与核查记录")+' · '+findings.length+'</summary>'+sourceList+'</details>':"")+
      '<small>'+t("A review of retrieved records only. No new experiments or training approval.","仅评估本次取得的记录。未进行新实验，未获训练授权。")+'</small>'
  }
  function checkList(checks, last) {
    const calls=events.filter(r=>r.event==="tool.started")
    const count=new Set(calls.map(r=>r.data.tool)).size
    const rows=checks.map(name=>{
      const start=calls.find(r=>r.data.tool===name)
      const end=start && events.find(r=>r.parent===start.seq && ["tool.failed","tool.completed"].includes(r.event))
      if(!start) return '<li><span>'+esc(label(name))+'</span><small>'+t(last?"Unused":"Available",last?"未调用":"可用")+'</small></li>'
      const state=end?label(end.event):last?label("unconfirmed"):label("running")
      return '<li><button class="bare" data-jump="'+(end||start).seq+'">'+esc(label(name))+'</button><small>'+esc(state)+'</small></li>'
    }).join("")
    return '<div class="review-checks"><h3>'+t("Checks used","实际调用")+' · '+count+' / '+checks.length+'</h3><ul>'+rows+'</ul></div>'
  }
  function localEvidenceSummary(summary) {
    if(!summary) return ""
    const unresolved=summary.claim_status==="unresolved"
    const records=summary.citations.reduce((n,g)=>n+g.evidence.length,summary.unlinked.length)
    if(!records && !unresolved && !summary.failed) return ""
    const totals=[t("Checks returned","成功返回")+" "+summary.returned]
    if(summary.failed) totals.push(t("Failed","失败")+" "+summary.failed)
    if(records) totals.push(t("Citation records","题录")+" "+records)
    if(summary.citations.length) totals.push(t("Groups by identifier","按编号归组")+" "+summary.citations.length)
    const groups=summary.citations.map(g=>{
      const ids=g.identifiers.map(esc).join(" · ")
      const note=g.conflict?t("Conflicting identifiers","编号有冲突"):g.evidence.length>1?
        t("Multiple records for one publication","多条记录指向同一篇文献"):""
      return "<div>"+ids+" "+g.evidence.map(evidenceLink).join(" ")+"<small>"+note+"</small></div>"
    })
    if(summary.unlinked.length) groups.push("<div>"+t("No common identifier","缺少可归组编号")+" "+summary.unlinked.map(evidenceLink).join(" ")+"</div>")
    return '<div class="evidence-summary">'+
      (unresolved?'<strong class="attention">'+t("This review cannot establish the claimed effect.","本次核查不足以确认所问的生物学效应。")+'</strong>':"")+
      '<small>'+totals.join(" · ")+'</small>'+groups.join("")+
      (records?'<small>'+t("Record counts do not measure independent experimental support.","题录数量不能用来推断独立实验的数量。")+'</small>':"")+'</div>'
  }
  function renderState() {
    const row=events.at(-1), first=events[0], last=row.status!=="running"
    const parsed=local && events.find(r=>r.event==="question.parsed")?.data
    const scoped=Array.isArray(parsed?.available_checks)
    const skipped=first.data.requested_model?t(" · No model call to "," · 未调用 ")+first.data.requested_model:""
    const mode=parsed?.planner==="rule"?t("Local rules","本地规则")+skipped:parsed?.planner==="none"?t("No checks started","未启动核查")+skipped:
      first.data.harness_id ? t("Verified saved panel","复核已保存面板") :
      row.data.protocol==="ligopt-agent-1" ? row.data.execution :
      first.data.requested_model ? t("Requested ","指定模型 ")+first.data.requested_model :
      events.find(r=>r.event==="model.completed")?.data.name || label("rule")
    $("#run-meta").textContent=[current.slice(0,8),mode,stamp(first.time),label(row.status)].join(" · ")
    $("#stop-review").hidden=!!first.data.workflow || last
    $("#ask-again").hidden=!last || first.data.workflow==="crbn_yy1"
    if(first.data.review_version===2) showRounds(row)
    else {
      const plan=events.findLast(r=>r.event==="plan.created"||r.event==="plan.revised")
      const visited=[...new Set(events.map(r=>r.stage))]
      const stages=plan?["understand","plan",...plan.data.steps,"report"]:visited
      $("#run-plan").innerHTML=stages.map(s=>{
        const failed=events.some(r=>r.stage===s && r.event==="tool.failed")
        const status=scoped && s==="report" && row.status==="needs_input" ? "?" :
          failed || (s===row.stage && ["failed","cancelled","interrupted"].includes(row.status)) ? "!" :
          row.stage===s && !last?"●":visited.includes(s)?"✓":"·"
        return `<li><b>${status}</b> ${esc(label(s))}</li>`
      }).join("")
      const sources=new Set(events.filter(r=>r.event.startsWith("tool.")).map(r=>r.origin))
      const sourceNames=[...sources].map(x=>scoped && replay && x==="live"?t("Recorded result","已保存的结果"):label(x))
      $("#review-sources").innerHTML=`<small>${sourceNames.map(esc).join(" · ")}</small>`
      const agent=events.find(r=>r.event==="agent.completed")?.data
      if(agent) {
        const auth=events.find(r=>r.event==="agent.started")?.data.authentication
        $("#review-sources").innerHTML+=`<h3>${esc(agent.model)} · ${auth==="api_key"?"API":"ChatGPT"}</h3>
          <small>${esc(agent.calls)} ${t("MCP calls including plan and submission","次 MCP 调用，含规划和提交")}</small>
          ${agent.usage?.input_tokens!=null?`<br><small>${t("Tokens in / out","输入 / 输出 token")} · ${esc(agent.usage.input_tokens)} / ${esc(agent.usage.output_tokens)}</small>`:""}`
      }
      const cloudPlan=plan?.data.resolved_model
      if(cloudPlan) $("#review-sources").innerHTML+=`<h3>GPT-5.4 nano</h3><small>${esc(cloudPlan)} · ${t("Model plan","模型规划")}</small>`
      if(scoped && parsed.available_checks.length) $("#review-sources").innerHTML+=checkList(parsed.available_checks,last)
    }
    if (!last) return
    const panel=$("#review-outcome")
    panel.hidden=false
    if(first.data.workflow==="crbn_yy1") {
      const id=first.data.harness_id
      panel.innerHTML=glueOutcome(row)+(local && validID.test(id)?
        '<p><a class="accent" href="#harness/'+esc(id)+'">'+t("Open original tool calls","查看原始工具调用")+'</a></p>':"")
      return
    }
    if(first.data.workflow==="design" && local && validID.test(current) && row.status==="completed") {
      panel.innerHTML=`<h2>${t("Local design complete","本地设计已完成")}</h2>
        <p>${first.data.simulated ? t("This search used simulated feedback.","本次搜索使用了模拟反馈。") : ""}</p>
        <a href="#experiments/${current}">${t("Review scores and assay feedback","查看评分与实验反馈")} →</a>`
      return
    }
    if(first.data.review_version===2){panel.innerHTML=evidenceReport(row);return}
    const findings=row.data.findings||[], gaps=row.data.gaps||[]
    const summary=scoped && row.data.evidence_summary
    const outcome=summary?.claim_status==="unresolved"?t("Insufficient evidence","证据不足"):label(row.status)
    panel.innerHTML=`<h2>${t("Final report","最终报告")} · ${esc(outcome)}</h2>
      ${localEvidenceSummary(summary)}
      ${findings.map(f=>`<p>${scoped?"<strong>"+esc(label(f.tool))+"</strong> · ":""}${esc(verdict(f))} <button class="bare accent" data-jump="${f.evidence}">${scoped && events[f.evidence-1]?.event==="tool.failed"?t("Failed call","失败调用"):t("Evidence","证据")} #${f.evidence}</button></p>`).join("")}
      ${gaps.filter(g=>!findings.some(f=>f.verdict===g)).map(g=>`<p>${esc(label(g))}</p>`).join("")}
      ${row.data.reason?`<p>${esc(label(row.data.reason))}</p>`:""}
      <small>${t("This review establishes neither experimental activity nor permission to train.", "本次核查不提供实验活性证明或训练授权。")}</small>`
  }
  function recordDetails(row) {
    const v=row.data.observation
    if(!local || !v || row.event!=="tool.completed") return ""
    const title=v.title||v.record?.title||v.record?.entry
    if(!title) return ""
    const meta=[v.identifier,v.doi&&"DOI "+v.doi,v.pmid&&"PMID "+v.pmid,v.record?.organism,v.journal,v.date,v.retrieved_at].filter(Boolean)
    const allowed=/^https:\/\/(?:data\.rcsb\.org|rest\.uniprot\.org|api\.crossref\.org|europepmc\.org|pubmed\.ncbi\.nlm\.nih\.gov|www\.semanticscholar\.org)\//
    const source=allowed.test(v.url)?'<a target="_blank" rel="noopener noreferrer" href="'+esc(v.url)+'">'+
      esc(v.source||v.provider)+' ↗</a>':esc(v.source)
    return '<div class="review-record"><strong>'+esc(title)+'</strong><small>'+meta.map(esc).join(" · ")+'</small>'+source+'</div>'
  }
  function append(row,generation) {
    if (row.seq<=events.length) return
    if (row.seq!==events.length+1 || row.run_id!==current) throw Error()
    events.push(row)
    const body=$("#event-log")
    const stick=body.scrollHeight-body.scrollTop-body.clientHeight<50
    const detail=row.data.objective || row.data.reason
    const round=row.data.round?t("Round ","第 ")+row.data.round+t(""," 轮")+" · ":""
    const item=document.createElement("div")
    const expand=local && ["task.created","plan.created","plan.revised","question.parsed","decision.recorded"].includes(row.event)
    item.className="activity-item"
    item.innerHTML=`<div class="event-row" tabindex="-1" data-seq="${row.seq}"><small>#${row.seq} · ${stamp(row.time)} · ${esc(actorLabel(row.actor))}${replay?" · "+esc(label("replay")):row.origin!=="live"?" · "+esc(label(row.origin)):""}</small>
      <strong>${esc(round)}${esc(entryName(row))}${detail?" · "+esc(label(detail)):""}</strong></div>
      ${row.event.startsWith("tool.")||expand?`<details><summary>${expand?t("Event details","事件详情"):esc(row.data.tool)}${row.data.elapsed_ms!=null?" · "+row.data.elapsed_ms+" ms":""}</summary>${recordDetails(row)}${json(row.data)}</details>`:""}`
    body.append(item)
    if(stick && !focus) body.scrollTop=body.scrollHeight
    if(row.event==="tool.completed") loadStructure(row,generation)
  }
  function bind(id) {
    current=id
    const generation=token
    focus=null
    events=[]
    controller=new AbortController()
    const status=$("#stream-state")
    const sample=id==="public"
    replay=sample
    if(!local && !hosted && !sample) {
      status.textContent=t("This review is unavailable here.","此处无法访问该任务。")
      for(const el of document.querySelectorAll(".run-heading .actions button")) el.hidden=true
      return
    }
    status.textContent=t("Connecting","连接中")
    $("#stop-review").hidden=$("#ask-again").hidden=true
    $(".run-desk").onclick=e=>{
      const jump=e.target.closest("[data-jump]")
      if(!jump) return
      const n=Number(jump.dataset.jump)
      const entry=$(`#event-log [data-seq="${n}"]`)
      if(!entry) return
      const tool=events[n-1]?.data.tool
      if(local && preview?.id===current && ["structure_inventory","binder_inventory"].includes(tool) &&
          events[n-1].event==="tool.completed") showAttachments(tool)
      $("#event-log .selected")?.classList.remove("selected")
      focus=n
      entry.classList.add("selected")
      if(local && entry.nextElementSibling?.tagName==="DETAILS") entry.nextElementSibling.open=true
      entry.focus({preventScroll:true})
      entry.scrollIntoView({block:"center"})
    }
    $("#get-log").onclick=async()=>{
      if(hosted && !sample) return download(exportReview(id),"ligopt-review-"+id.slice(0,8)+".json")
      const r=await fetch(api+"/"+id+"/export")
      if(!r.ok) {status.textContent=t("Export failed","导出失败");return}
      download(await r.json(),"trajectory-"+id.slice(0,8)+".json")
    }
    $("#stop-review").onclick=async()=>{
      if(hosted) return stopReview(id)
      await fetch(api+"/"+id+"/cancel",{method:"POST",headers:{"X-LigOpt-Research":"1"}})
    }
    $("#ask-again").onclick=()=>{
      const d=events[0].data
      pending={...d,previous:sample?"":id,question:d.question,archive:d.workflow==="design"?id:d.archive,provider:""}
      open("")
    }
    const paint=()=>{
      if (!events.length) return
      renderState()
    }
    async function connect() {
      if(sample) {
        const res=await fetch("./assets/public-review.json",{signal:controller.signal})
        const data=await res.json()
        if(generation!==token) return
        if(data.format!=="ligopt-public-review-1" || data.run.status!=="completed") throw Error()
        data.events.forEach(row=>append(row,generation))
        paint()
        $("#event-log").scrollTop=0
        $("#get-log").onclick=()=>download(data,"ligopt-public-review.json")
        status.textContent=t("Saved replay","历史回放")
        return
      }
      if(hosted) {
        $("#stop-review").textContent=t("Stop receiving","停止接收")
        unsubscribe=observeReview(id,(rows,state)=>{
          if(generation!==token) return
          replay=state==="replay"
          rows.slice(events.length).forEach(row=>append(row,generation))
          paint()
          status.textContent=state==="replay"?t("Saved replay","历史回放"):state==="done"?t("Stream complete","事件已同步"):label(state)
          if(state==="replay") $("#event-log").scrollTop=0
          if(state==="interrupted") $("#stop-review").hidden=true
        })
        return
      }
      const res=await fetch(api+"/"+id,{signal:controller.signal})
      if(!res.ok) throw Error()
      const data=await res.json()
      if(generation!==token) return
      replay=data.run.status!=="running"
      data.events.forEach(row=>append(row,generation))
      paint()
      if(data.run.status!=="running") {
        status.textContent=t("Saved replay","历史回放")
        $("#event-log").scrollTop=0
        return
      }
      stream=new EventSource(api+"/"+id+"/events?after="+events.length)
      stream.onopen=()=>{status.textContent=t("Live","实时")}
      stream.onmessage=e=>{
        if(generation!==token) return
        append(JSON.parse(e.data),generation)
        paint()
      }
      stream.addEventListener("end",()=>{
        if(generation!==token) return
        stream.close()
        if (!focus && events.length < 30) $("#event-log").scrollTop=0
        status.textContent=t("Stream complete","事件已同步")
      })
      stream.onerror=()=>{status.textContent=t("Reconnecting","重连中")}
    }
    connect().catch(()=>{
      if(generation!==token) return
      $("#get-log").hidden=true
      status.textContent=hosted?t("This review is unavailable in this tab.","当前标签页没有这次核查记录。"):t("Task unavailable or failed integrity check","任务不可用或未通过完整性检查")
    })
  }
  function harnessPage() {
    return `<section class="run-desk harness-desk">
      <div class="run-heading"><div><small id="harness-state" role="status"></small><h1>Protein Harness</h1></div>
        <div class="actions">
        <label class="bare accent" for="read-trace" tabindex="0">${t("Open saved trace","打开轨迹摘要")}</label>
        <input type="file" id="read-trace" accept=".json" hidden>
        ${button("save-trace",t("Export summary","导出摘要"),"dark")}
        <button class="primary" data-act="home">${t("Workspace","工作台")}</button></div></div>
      <div class="review-grid">
        <aside class="card"><div id="harness-rsi"></div><div id="harness-reviews"></div><h2>${t("CLI runs","命令行任务")}</h2><div id="harness-list"></div></aside>
        <section class="card"><h2>${t("Tool calls","工具调用")}<small id="stream-state"></small></h2>
          <div id="harness-info"></div><div id="event-log"></div></section>
        <aside class="card"><h2>${t("Inspector","详情")}</h2><div id="inspect-event"></div></aside>
      </div></section>`
  }
  function bindHarness(id) {
    const generation=token, status=$("#harness-state"), list=$("#harness-list"), save=$("#save-trace")
    let trace, selected, imported=false
    save.hidden=true
    const offline=()=>{
      status.textContent=t("Saved reviews","核查回放")
      $("#harness-list").parentElement.querySelector("h2").textContent=t("Review history","核查历史")
      list.innerHTML=`<a href="#research/public" class="accent">P00520 · ${t("Example","示例")}</a>`+
        recentReviews().map(r=>`<div class="activity-item"><a class="bare" href="#research/${esc(r.id)}">${esc(r.question)}<small>${esc(label(r.status))}</small></a></div>`).join("")
      $("#harness-info").textContent=t("Choose a review or open a saved Harness summary. Imported files stay in this browser.","选择核查记录，或打开已保存的 Harness 摘要。文件仅在浏览器中读取。")
    }
    function inspect(n) {
      const c=trace.calls[n-1]
      selected=n
      for(const el of document.querySelectorAll("[data-call]")) el.classList.toggle("selected",Number(el.dataset.call)===n)
      if(!c) {
        $("#inspect-event").textContent=t("No returned tool calls.","没有工具返回记录。")
        return
      }
      const meta=toolInfo(c.tool)
      $("#inspect-event").innerHTML=`<small>#${n} · MCP</small><h3>${esc(c.tool)}</h3>
        <p>${esc(t(meta.description,meta.explanation))}</p>
        <h3>${t("Input summary","输入摘要")}</h3>${json(c.input)}
        <h3>${t("Result summary","结果摘要")}</h3>${json(c.observation)}
        <small>${t("Only selected fields are shown. The full log stays with the Harness.","仅显示选定字段。原始日志由本机 Harness 保存。")}</small>`
    }
    function panelControl(data) {
      const holder=document.createElement("div"),button=document.createElement("button"),message=document.createElement("p")
      const check=t("Check saved panel","检查已保存面板")
      button.className="bare"
      button.id="panel-plan"
      button.textContent=check
      message.setAttribute("role","status")
      message.textContent=t("Check existing results before computing. No OpenAI requests.","先查已有复核结果和缺失预测。不请求 OpenAI。")
      holder.append(message,button)
      $("#harness-info").append(holder)
      const endpoint=api+"/harness/"+data.id
      let fingerprint=""
      button.onclick=async()=>{
        if(imported || generation!==token || !holder.isConnected || trace.id!==data.id) return
        const launch=!!fingerprint
        button.disabled=true
        message.textContent=launch?t("Starting local review…","正在启动本机复核…"):t("Checking the panel and predictions…","正在核对面板和已有预测…")
        try{
          const res=await fetch(endpoint+(launch?"/panel-review/"+fingerprint:"/panel-plan"),{
            method:launch?"POST":"GET",headers:{"X-LigOpt-Research":"1"},signal:AbortSignal.timeout(90000)})
          const plan=await res.json()
          if(generation!==token || imported || !holder.isConnected) return
          if(!res.ok || plan.api_requests!==0) throw Error(plan.error)
          if(validID.test(plan.id)){location.hash="#research/"+plan.id;return}
          if(launch || !/^[a-f0-9]{64}$/.test(plan.panel_sha256) || plan.format!=="glue-review-plan-1") throw Error()
          const b=plan.boltz2.missing_models,o=plan.openfold3.missing_models
          message.textContent=t("New predictions needed","需补算的结构")+" · Boltz-2 "+b+" · OpenFold3 "+o+
            " · "+plan.local_checks+t(" local checks"," 次局部检查")+" · "+plan.binary_dockings+t(" paired dockings"," 次配对对接")+
            " · "+t("No new model calls","不重新调用语言模型")
          fingerprint=plan.panel_sha256
          button.textContent=t("Review this panel locally","用此面板启动本机复核")
        }catch(error){
          fingerprint=""
          button.textContent=check
          message.textContent=error.message==="busy"?t("Another calculation is running.","已有计算正在运行。"):
            error.message==="integrity"?t("The panel or its report could not be verified. No new job was started. Check the original files.","面板或复核文件未通过校验。未启动新任务，请检查原始文件。"):
            t("Could not confirm panel status. Recheck the record before starting.","暂时无法确认面板状态，请先重新检查记录。")
        }finally{button.disabled=false}
      }
    }
    function display(data,fromFile=false) {
      if(!validID.test(data.id)||!Array.isArray(data.calls)||data.calls.length>1000||
        data.calls.some((c,i)=>c.index!==i+1||typeof c.tool!=="string"||!c.input||!c.observation)) throw Error()
      trace=data
      const incomplete=data.status==="unconfirmed"
      save.hidden=imported
      $("#stream-state").textContent=imported||!incomplete?t("Saved replay","历史回放"):t("Watching log","监看日志")
      $("#harness-info").innerHTML=`<strong>${esc(data.target||data.task)}</strong>
        <p>${esc([data.model,data.authentication==="api_key"?"API Key":data.authentication==="chatgpt"?"ChatGPT":"",label(data.status),data.calls.length+t(" calls"," 次调用")].filter(Boolean).join(" · "))}</p>
        ${data.method==="rsi" ? `<p>${t("Local MCP policy","本地 MCP 策略")} · ${esc(String(data.experience_tasks))}${t(" experience tasks"," 个经验任务")} · ${esc(String(data.observations))}${t(" edit observations"," 条编辑反馈")} · ${t("0 model requests","0 次模型请求")}</p>` : ""}
        <small>${esc(data.task)} · ${esc(new Date(data.started).toLocaleString())}</small>
        ${!incomplete && data.count!==data.calls.length?`<p>${t("Call count differs from the final summary.","工具记录数与最终摘要不一致。")}</p>`:""}`
      if(local && !fromFile && !imported && data.count_matches && data.downloads?.length) {
        const files={"report.html":"HTML","report.pdf":"PDF","candidates.csv":t("Candidates CSV","候选 CSV"),
          "candidates.sdf":t("Search SDF","搜索 SDF"),"review.sdf":t("Review SDF","复核 SDF"),
          "tools.csv":t("Calls CSV","工具 CSV"),"report.json":t("Studio JSON","Studio JSON"),
          "review_trials.csv":t("Paired checks CSV","多种子复核 CSV"),"edit_policy.json":t("Policy JSON","策略 JSON"),
          "advice.csv":t("Model choices CSV","模型编辑与建议 CSV")}
        const links=data.downloads.filter(name=>Object.hasOwn(files,name)).map(name=>
          `<a class="accent" href="${api}/harness/${data.id}/${esc(name)}" download="${esc(name)}">${esc(files[name])}</a>`)
        $("#harness-info").innerHTML+="<p>"+links.join(" · ")+"</p>"
      }
      if(local && !fromFile && !imported && data.glue_panel && data.count_matches) panelControl(data)
      if(local && !fromFile && !imported && !data.glue_panel && data.status==="completed" && data.count_matches && data.downloads?.length) {
        $("#harness-info").innerHTML+=`<a href="#experiments/${data.id}">${t("Open paired assay feedback","打开配对实验反馈")}</a>`
      }
      $("#event-log").innerHTML=data.calls.map(c=>`<div class="activity-item">
        <button class="bare" data-call="${c.index}"><small>#${c.index} · ${esc(c.failed?label("failed"):label("tool.completed"))}</small>
        <strong>${esc(c.tool)}</strong></button></div>`).join("") || t("No returned calls.","无工具返回记录。")
      inspect(selected||1)
    }
    $("#event-log").onclick=e=>{
      const btn=e.target.closest("[data-call]")
      if(btn) {
        inspect(Number(btn.dataset.call))
        if(innerWidth<790) $("#inspect-event").scrollIntoView({block:"start"})
      }
    }
    save.onclick=()=>download({format:"ligopt-harness-summary-1",trace},"harness-"+trace.id.slice(0,8)+".json")
    const input=$("#read-trace")
    input.labels[0].onkeydown=e=>{if(["Enter"," "].includes(e.key)){e.preventDefault();input.click()}}
    input.onchange=async()=>{
      try {
        if(!input.files[0]||input.files[0].size>3000000) throw Error()
        const data=JSON.parse(await input.files[0].text())
        if(generation!==token) return
        if(data.format!=="ligopt-harness-summary-1") throw Error()
        selected=null
        display(data.trace,true)
        imported=true
        clearTimeout(timer)
        save.hidden=true
        status.textContent=t("Imported summary · unverified","导入摘要 · 未核实来源")
        $("#stream-state").textContent=t("Saved replay","历史回放")
      } catch {status.textContent=t("Could not read a Harness summary.","无法读取 Harness 摘要。")}
      finally {input.value=""}
    }
    if(!local) return offline()
    fetch(api+"/rsi",{signal:AbortSignal.timeout(5000)}).then(r=>r.ok?r.json():[]).then(rows=>{
      if(generation!==token||imported||!Array.isArray(rows)||!rows.length) return
      const files={"index.html":t("Interactive HTML","交互 HTML"),"report.pdf":"PDF",
        "comparisons.csv":t("Tasks","任务表"),"review.csv":t("Paired checks","配对复核"),
        "submitted.sdf":"SDF","tool_calls.csv":"MCP","policy.json":t("Policy","策略"),"traces.zip":t("Traces","轨迹"),
        "executions.csv":t("Executions","执行表"),"paired.csv":t("Paired checks","配对表"),
        "poses.sdf":t("All poses","全部姿势"),"lineages.zip":t("Screen and 3D viewer","筛选与三维报告包"),
        "structures.csv":t("Molecular properties","分子性质"),"edits.csv":t("Edit history","编辑关系"),
        "matched.csv":t("Matched efforts","强度对照"),"pools.csv":t("Candidate pools","候选池比较"),
        "abl1.sdf":"ABL1 SDF","glue.sdf":t("Glue SDF","分子胶 SDF")}
      const recent=[...["summary","abl1","holdout","stream"].flatMap(kind=>rows.filter(r=>r.kind===kind).slice(0,1)),
        ...rows.filter(r=>!r.kind).slice(0,3)]
      $("#harness-rsi").innerHTML=recent.filter(r=>validID.test(r.id)).map(r=>{
        const links=r.downloads.filter(n=>Object.hasOwn(files,n)||/^c[0-9]{4,6}\.sdf$/.test(n)).map(n=>
          `<a class="accent" href="${api}/rsi/${r.id}/${n}" download="${n}">${esc(files[n]||n)}</a>`)
        if(r.kind==="summary"){
          return `<section data-summary="${r.id}"><h2>${t("LigOpt · study overview","LigOpt · 本轮总览")}</h2>
            <small>${t("Download the HTML to explore candidates, paired checks and policy comparisons offline.",
              "下载交互 HTML，可离线查看候选、配对复核和策略对照。")}</small>
            <p>${links.join(" · ")}</p></section>`
        }
        if(r.kind==="abl1"){
          const entries=Object.entries(r.counts).filter(([id])=>/^c[0-9]{4,6}$/.test(id))
          return `<section data-stability="${r.id}"><h2>${t("ABL1 · locked candidates","ABL1 · 锁定候选复核")}</h2>
            <small>${t("Original checks · new paired seeds at effort 4","原七项确认 · 强度 4 的新种子复测")}</small>
            <p>${entries.map(([id,s])=>`<span data-cid="${id}">${id}　<strong>${esc(String(s.checks))}/7　·　${esc(String(s.passed))}/16</strong></span>`).join("<br>")}</p>
            <small>${t("Computational results only. The new seeds do not change the original decision.",
              "仅为计算结果。新种子复测不会改写原判定。")}</small>
            <p>${links.join(" · ")}</p></section>`
        }
        if(r.kind==="stream"||r.kind==="holdout"){
          const unseen=r.kind==="holdout"
          const arms=[["cold",t("Cold start","冷启动")],["first",t("First update only","只学第一波")],
            ["fixed",t("Fixed collection","固定采集")],["rolling",t("Rolling collection","滚动采集")]]
          return `<section data-stream="${r.id}"><h2>${unseen?t("RSI on new targets","RSI 新靶点复测"):t("RSI across four waves","RSI 四波连续学习")}</h2>
            <small>${unseen?t("11 targets · frozen policies","11 个靶点 · 策略已冻结"):t("Waves 3 and 4 · development only","第 3、4 波 · 仅限开发评估")}</small>
            <p>${arms.map(([k,title])=>`<span data-arm="${k}">${esc(title)} <strong>${esc(String(r.passes[k]))}/${esc(String(r.tasks))}</strong></span>`).join("<br>")}</p>
            <small>${t("Search and all three checks must pass. This study cannot publish a policy.",
              "搜索和三次复核均达标才计入。该实验不发布策略。")}</small>
            <p>${links.join(" · ")}</p></section>`
        }
        return `<section><h2>${t("RSI comparison","RSI 策略对照")}</h2>
          <small>${r.full_preflight ? t("Full constraint preflight","完整约束预检") : t("Initial study","首轮评测")}</small>
          <p>${t("Validation pick","验证选定")} <strong>v${esc(String(r.version))}</strong> · ${t("Primary holdout","主留出集")}</p>
          <p>${t("No memory","无经验")} ${esc(String(r.baseline))}/${esc(String(r.tasks))} ·
          ${t("Selected","选定版")} ${esc(String(r.passed))}/${esc(String(r.tasks))}</p>
          <small>${t("Search plus all three paired checks","搜索和三次配对复核均达标")}</small>
          <p>${links.join(" · ")}</p></section>`
      }).join("")
    }).catch(()=>{})
    fetch(api,{signal:AbortSignal.timeout(5000)}).then(r=>r.json()).then(data=>{
      if(generation!==token||imported) return
      const recent=data.history.filter(r=>r.requested_model || r.kind==="glue").slice(0,8)
      if(recent.length) $("#harness-reviews").innerHTML=`<h2>${t("Studio reviews","网页核查")}</h2>`+
        recent.map(r=>`<div class="activity-item"><a class="bare" href="#research/${esc(r.id)}"><strong>${esc(r.question)} ↗</strong><small>${esc(r.requested_model||t("Local","本机"))} · ${esc(label(r.status))}</small></a></div>`).join("")
    }).catch(()=>{})
    async function sync() {
      try {
        const res=await fetch(api+"/harness",{signal:AbortSignal.timeout(7000)})
        if(!res.ok&&!trace) return generation===token && !imported && offline()
        if(!res.ok) throw Error()
        const rows=await res.json()
        if(generation!==token||imported) return
        const key=id||rows[0]?.id
        const links=rows.map(r=>`<div class="activity-item"><a class="bare ${r.id===key?"selected":""}" href="#harness/${esc(r.id)}">
          <strong>${esc(r.target||r.task)}</strong><small>${esc(r.model)} · ${esc(label(r.status))}</small>
          <small>${esc(new Date(r.started).toLocaleString())}</small></a></div>`).join("")
        if(list.innerHTML!==links) list.innerHTML=links
        status.textContent=t("Tracking local logs · ","同步本机日志 · ")+rows.length+t(" runs"," 条任务")
        if(!key) {list.textContent=t("No local logs yet.","暂无本机日志。");return}
        if(trace?.id===key && trace.status!=="unconfirmed" && trace.count===trace.calls.length &&
          trace.has_report===rows.find(r=>r.id===key)?.has_report) return
        const response=await fetch(api+"/harness/"+key,{signal:AbortSignal.timeout(7000)})
        if(!response.ok) throw Error()
        const data=await response.json()
        if(generation!==token||imported) return
        if(trace?.id!==key) selected=null
        if(JSON.stringify(data)!==JSON.stringify(trace)) display(data)
      } catch {
        if(generation===token&&!imported) status.textContent=t("Could not sync the log. Retrying…","日志同步失败，正在重试…")
      } finally {
        if(generation===token&&!imported&&!list.querySelector('a[href="#research/public"]')) timer=setTimeout(sync,3000)
      }
    }
    sync()
  }
  return { composer,bindComposer,bindProjectWorkflow,projectDraft,clearDraft,dispose,page,bind,harnessPage,bindHarness,registeredChecks }
}

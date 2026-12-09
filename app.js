let MODEL = null;

const FREE_DOMAINS = ["gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "rediffmail.com", "proton.me", "ymail.com"];

const PRESETS = {
  fee_scam: {
    desc: "URGENT HIRING: Pay Rs 1499 registration and documentation fee to confirm your MNC internship slot immediately. Direct selection without interview!",
    email: "hr.careers.india@gmail.com",
    stipend: 0,
    website: false,
    interview: false
  },
  id_phishing: {
    desc: "Congratulations! Share your Aadhaar card, bank passbook front page, and UPI OTP today for stipend account verification and offer letter release.",
    email: "onboarding.desk@outlook.com",
    stipend: 18000,
    website: false,
    interview: false
  },
  unpaid_vague: {
    desc: "Online virtual business development internship with certificate only. No stipend, no mentor assigned, and candidates must bring 10 paid course referrals.",
    email: "internships.team@gmail.com",
    stipend: 0,
    website: false,
    interview: false
  },
  verified_tech: {
    desc: "Software Engineering Intern selected via 45-minute DSA coding round and technical panel interview. Includes engineering mentorship, GitHub code reviews, and official offer letter with zero fees.",
    email: "university-hiring@zoho.com",
    stipend: 20000,
    website: true,
    interview: true
  }
};

async function init() {
  try {
    const res = await fetch("web_data/internguard_model.json");
    MODEL = await res.json();
    renderMetricsTab();
  } catch (err) {
    console.warn("Model JSON not loaded yet; using heuristic fallback.", err);
  }
  setupEvents();
  runSingleScan();
}

function tokenize(text) {
  const clean = text.toLowerCase().replace(/[^a-z0-9\s]/g, " ");
  const words = clean.split(/\s+/).filter((w) => w.length > 1);
  const tokens = [...words];
  for (let i = 0; i < words.length - 1; i++) {
    tokens.push(`${words[i]} ${words[i + 1]}`);
  }
  return tokens;
}

function extractDomain(emailInput) {
  const val = String(emailInput || "").trim().toLowerCase();
  if (!val) return "";
  return val.includes("@") ? val.split("@").pop() : val;
}

function predictOffer(desc, emailInput, stipend, hasWebsite, hasInterview) {
  const domain = extractDomain(emailInput);
  const isFreeDomain = !domain || FREE_DOMAINS.some((d) => domain.endsWith(d));
  const isOfficial = isFreeDomain ? 0.0 : 1.0;
  const hasStipend = Number(stipend) > 0 ? 1.0 : 0.0;
  const unrealisticStipend = Number(stipend) >= 35000 ? 1.0 : 0.0;
  const logoFlag = hasWebsite ? 1.0 : 0.0;
  const interviewFlag = hasInterview ? 1.0 : 0.0;

  let probs = { legit: 0.33, suspicious: 0.33, scam: 0.34 };

  if (MODEL) {
    const nText = MODEL.num_text_features;
    const vec = new Float64Array(nText + 5);
    const counts = new Map();
    tokenize(desc).forEach((tok) => {
      if (Object.prototype.hasOwnProperty.call(MODEL.vocabulary, tok)) {
        const idx = MODEL.vocabulary[tok];
        counts.set(idx, (counts.get(idx) || 0) + 1);
      }
    });

    let normSq = 0;
    counts.forEach((tf, idx) => {
      const subTf = 1 + Math.log(tf);
      const val = subTf * MODEL.idf[idx];
      vec[idx] = val;
      normSq += val * val;
    });
    if (normSq > 0) {
      const invNorm = 1 / Math.sqrt(normSq);
      counts.forEach((_, idx) => { vec[idx] *= invNorm; });
    }

    vec[nText + 0] = isOfficial;
    vec[nText + 1] = hasStipend;
    vec[nText + 2] = unrealisticStipend;
    vec[nText + 3] = logoFlag;
    vec[nText + 4] = interviewFlag;

    const logits = MODEL.classes.map((_, cIdx) => {
      let sum = MODEL.intercept[cIdx];
      const row = MODEL.coef[cIdx];
      for (let j = 0; j < vec.length; j++) {
        if (vec[j] !== 0) sum += row[j] * vec[j];
      }
      return sum;
    });

    const maxLogit = Math.max(...logits);
    const exps = logits.map((z) => Math.exp(z - maxLogit));
    const sumExp = exps.reduce((a, b) => a + b, 0);
    MODEL.classes.forEach((cls, i) => { probs[cls] = exps[i] / sumExp; });
  }

  // Deterministic fraud & safety explainability signals
  const text = desc.toLowerCase();
  const signals = [];

  const asksFee = /(registration fee|training fee|security deposit|pay rs|pay ₹|upfront payment|processing charge|kit fee|certification fee|via upi)/i.test(text);
  const asksSensitive = /(aadhaar|aadhar|pan card|passbook|bank details|otp|upi pin)/i.test(text);
  const noInterview = /(no interview|without interview|direct joining|direct selection|guaranteed job|guaranteed placement)/i.test(text);
  const referralTrap = /(referral|sell course|buy company product|commission only)/i.test(text);

  if (asksFee) {
    signals.push({ type: "bad", text: "Critical Scam Flag: Requests upfront registration, training, or deposit payment." });
    probs.scam = Math.max(probs.scam, 0.94);
    probs.legit *= 0.1;
  }
  if (asksSensitive) {
    signals.push({ type: "bad", text: "Identity / Financial Phishing: Requests sensitive ID, bank passbook, or OTP prematurely." });
    probs.scam = Math.max(probs.scam, 0.92);
    probs.legit *= 0.1;
  }
  if (noInterview) {
    signals.push({ type: "bad", text: "Hiring Red Flag: Promises direct selection or guaranteed placement without an interview." });
    probs.scam = Math.min(0.98, probs.scam + 0.18);
  }
  if (referralTrap) {
    signals.push({ type: "warn", text: "Suspicious Structure: Unpaid/referral-driven task model instead of genuine mentorship." });
    probs.suspicious = Math.max(probs.suspicious, 0.72);
  }
  if (isFreeDomain) {
    signals.push({ type: "warn", text: `Unverified Recruiter Domain (${domain || "missing"}): Uses a free personal email provider rather than a corporate domain.` });
  } else {
    signals.push({ type: "good", text: `Corporate / Institutional Domain Verified (${domain}).` });
  }
  if (hasInterview && hasWebsite) {
    signals.push({ type: "good", text: "Verified Hiring Process: Formal technical/HR interview and official company presence confirmed." });
  }
  if (Number(stipend) >= 35000 && isFreeDomain) {
    signals.push({ type: "bad", text: `Unrealistic Stipend (₹${Number(stipend).toLocaleString()}): High payout paired with unverified free email domain.` });
    probs.scam = Math.max(probs.scam, 0.88);
  }

  // Re-normalize probabilities
  const total = probs.legit + probs.suspicious + probs.scam;
  probs.legit /= total;
  probs.suspicious /= total;
  probs.scam /= total;

  let label = "legit";
  if (probs.scam >= probs.legit && probs.scam >= probs.suspicious) label = "scam";
  else if (probs.suspicious >= probs.legit) label = "suspicious";

  const riskScore = Math.round((probs.scam * 100) + (probs.suspicious * 45));
  return {
    label,
    riskScore: Math.min(99, Math.max(3, riskScore)),
    probs,
    signals
  };
}

function runSingleScan() {
  const desc = document.getElementById("offerDesc").value;
  const email = document.getElementById("recruiterEmail").value;
  const stipend = Number(document.getElementById("stipendInput").value || 0);
  const website = document.getElementById("hasWebsiteCheck").checked;
  const interview = document.getElementById("hasInterviewCheck").checked;

  const res = predictOffer(desc, email, stipend, website, interview);

  const verdictEl = document.getElementById("verdictText");
  const riskEl = document.getElementById("riskScoreText");

  if (res.label === "scam") {
    verdictEl.textContent = "HIGH RISK — SCAM DETECTED";
    verdictEl.style.color = "var(--scam)";
    riskEl.style.color = "var(--scam)";
  } else if (res.label === "suspicious") {
    verdictEl.textContent = "CAUTION — SUSPICIOUS OFFER";
    verdictEl.style.color = "var(--suspicious)";
    riskEl.style.color = "var(--suspicious)";
  } else {
    verdictEl.textContent = "VERIFIED — LEGITIMATE PATTERN";
    verdictEl.style.color = "var(--legit)";
    riskEl.style.color = "var(--legit)";
  }

  riskEl.textContent = `${res.riskScore}%`;
  document.getElementById("legitPct").textContent = `${(res.probs.legit * 100).toFixed(1)}%`;
  document.getElementById("suspiciousPct").textContent = `${(res.probs.suspicious * 100).toFixed(1)}%`;
  document.getElementById("scamPct").textContent = `${(res.probs.scam * 100).toFixed(1)}%`;

  document.getElementById("legitBar").style.width = `${(res.probs.legit * 100).toFixed(1)}%`;
  document.getElementById("suspiciousBar").style.width = `${(res.probs.suspicious * 100).toFixed(1)}%`;
  document.getElementById("scamBar").style.width = `${(res.probs.scam * 100).toFixed(1)}%`;

  const list = document.getElementById("signalsList");
  list.innerHTML = res.signals.map((s) => `<li class="flag-${s.type}">${s.text}</li>`).join("");
}

function setupEvents() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  document.querySelectorAll("[data-preset]").forEach((chip) => {
    chip.addEventListener("click", () => {
      const p = PRESETS[chip.dataset.preset];
      document.getElementById("offerDesc").value = p.desc;
      document.getElementById("recruiterEmail").value = p.email;
      document.getElementById("stipendInput").value = p.stipend;
      document.getElementById("hasWebsiteCheck").checked = p.website;
      document.getElementById("hasInterviewCheck").checked = p.interview;
      runSingleScan();
    });
  });

  document.getElementById("scanBtn").addEventListener("click", runSingleScan);
  document.getElementById("clearBtn").addEventListener("click", () => {
    document.getElementById("offerDesc").value = "";
    document.getElementById("recruiterEmail").value = "";
    document.getElementById("stipendInput").value = 0;
    document.getElementById("hasWebsiteCheck").checked = false;
    document.getElementById("hasInterviewCheck").checked = false;
    runSingleScan();
  });

  // Sample CSV download & batch screening
  document.getElementById("sampleCsvBtn").addEventListener("click", () => {
    const csv = [
      "description,stipend,email_domain",
      '"Pay Rs 999 registration fee for guaranteed internship certificate",0,gmail.com',
      '"Software Developer Intern selected via coding test and HR interview",18000,zoho.com',
      '"Unpaid virtual internship with no mentor or company website",0,outlook.com',
      '"AI Research Intern under faculty guidance with official offer letter",12000,iitm.ac.in'
    ].join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = "internguard_sample_postings.csv";
    a.click();
  });

  document.getElementById("batchCsvInput").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const text = await file.text();
    const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    const rows = [];
    lines.forEach((line, idx) => {
      if (idx === 0 && line.toLowerCase().includes("description")) return;
      const parts = line.match(/(".*?"|[^",]+)(?=\s*,|\s*$)/g) || [];
      if (parts.length >= 1) {
        const desc = parts[0].replace(/^"|"$/g, "");
        const stipend = Number(parts[1] || 0);
        const domain = (parts[2] || "").replace(/^"|"$/g, "");
        const res = predictOffer(desc, domain, stipend, !FREE_DOMAINS.includes(domain), stipend >= 8000);
        rows.push({ desc, stipend, domain, ...res });
      }
    });

    const counts = { legit: 0, suspicious: 0, scam: 0 };
    rows.forEach((r) => { counts[r.label]++; });

    const sumEl = document.getElementById("batchSummary");
    sumEl.classList.remove("hidden");
    sumEl.innerHTML = `
      <div class="kpi-card"><span class="small-label">TOTAL SCANNED</span><div class="kpi-val">${rows.length}</div></div>
      <div class="kpi-card"><span class="small-label">LEGITIMATE</span><div class="kpi-val" style="color:var(--legit)">${counts.legit}</div></div>
      <div class="kpi-card"><span class="small-label">SUSPICIOUS</span><div class="kpi-val" style="color:var(--suspicious)">${counts.suspicious}</div></div>
      <div class="kpi-card"><span class="small-label">SCAM FLAGGED</span><div class="kpi-val" style="color:var(--scam)">${counts.scam}</div></div>
    `;

    document.getElementById("batchTableWrap").innerHTML = `
      <table>
        <thead><tr><th>Posting Summary</th><th>Domain</th><th>Stipend</th><th>Risk</th><th>Verdict</th></tr></thead>
        <tbody>
          ${rows.map((r) => `
            <tr>
              <td>${r.desc.slice(0, 75)}${r.desc.length > 75 ? "..." : ""}</td>
              <td>${r.domain || "—"}</td>
              <td>&#8377;${r.stipend.toLocaleString()}</td>
              <td><strong>${r.riskScore}%</strong></td>
              <td><span class="pill ${r.label}">${r.label}</span></td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    `;
    e.target.value = "";
  });

  // Export JSON & PNG Verification Cards
  document.getElementById("downloadAuditJsonBtn").addEventListener("click", () => {
    const payload = {
      tool: "InternGuard — AI Internship & Recruitment Fraud Detector",
      timestamp: new Date().toISOString(),
      offer_text: document.getElementById("offerDesc").value,
      recruiter_email: document.getElementById("recruiterEmail").value,
      stipend_inr: Number(document.getElementById("stipendInput").value || 0),
      verdict: document.getElementById("verdictText").textContent,
      risk_score: document.getElementById("riskScoreText").textContent,
      probabilities: {
        legit: document.getElementById("legitPct").textContent,
        suspicious: document.getElementById("suspiciousPct").textContent,
        scam: document.getElementById("scamPct").textContent
      }
    };
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }));
    a.download = "internguard_verification_report.json";
    a.click();
  });

  document.getElementById("downloadAuditPngBtn").addEventListener("click", () => {
    const canvas = document.createElement("canvas");
    canvas.width = 860;
    canvas.height = 460;
    const ctx = canvas.getContext("2d");

    ctx.fillStyle = "#090d16";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.strokeRect(14, 14, canvas.width - 28, canvas.height - 28);

    ctx.fillStyle = "#38bdf8";
    ctx.font = "bold 22px Segoe UI, sans-serif";
    ctx.fillText("InternGuard — Recruitment Fraud Audit Card", 36, 54);

    ctx.fillStyle = "#94a3b8";
    ctx.font = "13px Segoe UI, sans-serif";
    ctx.fillText(`Verified on ${new Date().toLocaleString()} | Hybrid TF-IDF + Logistic Regression`, 36, 78);

    const verdict = document.getElementById("verdictText").textContent;
    const risk = document.getElementById("riskScoreText").textContent;
    ctx.fillStyle = verdict.includes("SCAM") ? "#f43f5e" : verdict.includes("SUSPICIOUS") ? "#f59e0b" : "#22c55e";
    ctx.font = "bold 25px Segoe UI, sans-serif";
    ctx.fillText(`${verdict} (${risk} Risk)`, 36, 126);

    ctx.fillStyle = "#e2e8f0";
    ctx.font = "14px Segoe UI, sans-serif";
    ctx.fillText(`Recruiter Email: ${document.getElementById("recruiterEmail").value || "Not provided"}`, 36, 162);
    ctx.fillText(`Stipend: Rs ${document.getElementById("stipendInput").value} | Scam Prob: ${document.getElementById("scamPct").textContent} | Legit Prob: ${document.getElementById("legitPct").textContent}`, 36, 186);

    ctx.fillStyle = "#94a3b8";
    ctx.fillText("Detected Audit Signals:", 36, 226);
    const items = Array.from(document.querySelectorAll("#signalsList li")).slice(0, 4);
    ctx.fillStyle = "#cbd5e1";
    items.forEach((li, i) => {
      ctx.fillText(`• ${li.textContent.slice(0, 92)}`, 36, 254 + i * 26);
    });

    const link = document.createElement("a");
    link.download = "internguard_audit_card.png";
    link.href = canvas.toDataURL("image/png");
    link.click();
  });
}

function renderMetricsTab() {
  if (!MODEL || !MODEL.metrics) return;
  const m = MODEL.metrics;
  document.getElementById("datasetSourceText").textContent = m.source_name;

  document.getElementById("modelKpiGrid").innerHTML = `
    <div class="kpi-card"><span class="small-label">TRAINING + TEST CORPUS</span><div class="kpi-val">${m.total_records.toLocaleString()}</div><span class="muted">Real EMSCAD + Campus records</span></div>
    <div class="kpi-card"><span class="small-label">LOGISTIC REGRESSION ACC</span><div class="kpi-val">${(m.lr_accuracy * 100).toFixed(1)}%</div><span class="muted">Macro F1: ${(m.lr_macro_f1 * 100).toFixed(1)}%</span></div>
    <div class="kpi-card"><span class="small-label">MULTINOMIAL NB BASELINE</span><div class="kpi-val">${(m.nb_accuracy * 100).toFixed(1)}%</div><span class="muted">Macro F1: ${(m.nb_macro_f1 * 100).toFixed(1)}%</span></div>
    <div class="kpi-card"><span class="small-label">VOCABULARY + METADATA</span><div class="kpi-val">605</div><span class="muted">600 TF-IDF n-grams + 5 signals</span></div>
  `;

  document.getElementById("modelCompareBody").innerHTML = `
    <tr><td><strong>Logistic Regression (Primary)</strong></td><td>Sublinear TF-IDF (1,2)-gram + 5 Metadata Features</td><td><strong>${(m.lr_accuracy * 100).toFixed(2)}%</strong></td><td><strong>${(m.lr_macro_f1 * 100).toFixed(2)}%</strong></td></tr>
    <tr><td>Multinomial Naive Bayes (Baseline)</td><td>Sublinear TF-IDF (1,2)-gram + 5 Metadata Features</td><td>${(m.nb_accuracy * 100).toFixed(2)}%</td><td>${(m.nb_macro_f1 * 100).toFixed(2)}%</td></tr>
  `;

  const classes = MODEL.classes;
  const cm = m.confusion_matrix;
  document.getElementById("cmContainer").innerHTML = `
    <table>
      <thead><tr><th>Actual \\ Predicted</th>${classes.map((c) => `<th>${c.toUpperCase()}</th>`).join("")}</tr></thead>
      <tbody>
        ${cm.map((row, rIdx) => `<tr><td><strong>${classes[rIdx].toUpperCase()}</strong></td>${row.map((val) => `<td>${val}</td>`).join("")}</tr>`).join("")}
      </tbody>
    </table>
  `;

  const tw = m.top_indicators;
  document.getElementById("topWordsGrid").innerHTML = classes.map((cls) => `
    <div class="word-box">
      <span class="pill ${cls}">${cls}</span>
      <p style="margin:8px 0 0;color:#cbd5e1;">${(tw[cls] || []).join(", ")}</p>
    </div>
  `).join("");
}

init();
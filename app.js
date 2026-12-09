let MODEL = null;
let lastResult = null;

const FREE_DOMAINS = ["gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "rediffmail.com", "proton.me", "ymail.com"];

if (window.pdfjsLib) {
  window.pdfjsLib.GlobalWorkerOptions.workerSrc =
    "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";
}

async function init() {
  try {
    const res = await fetch("web_data/internguard_model.json");
    MODEL = await res.json();
  } catch (e) {
    console.warn("Using built-in scoring engine.", e);
  }
  bindEvents();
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

function autoExtractSignals(text, manualEmail, manualStipend) {
  let domain = "";
  const cleanManualEmail = String(manualEmail || "").trim().toLowerCase();
  if (cleanManualEmail) {
    domain = cleanManualEmail.includes("@") ? cleanManualEmail.split("@").pop() : cleanManualEmail;
  } else {
    const emailMatch = text.match(/[a-zA-Z0-9._%+-]+@([a-zA-Z0-9.-]+\.[a-zA-Z]{2,})/);
    if (emailMatch) domain = emailMatch[1].toLowerCase();
  }

  let stipend = Number(manualStipend || 0);
  if (!stipend) {
    const stipendMatch = text.match(/(?:rs\.?|inr|₹)\s*([0-9,]{3,7})/i);
    if (stipendMatch) {
      const val = Number(stipendMatch[1].replace(/,/g, ""));
      if (val >= 1000) stipend = val;
    }
  }

  const hasWebsite = /(https?:\/\/|linkedin\.com|www\.)/i.test(text);
  const hasInterview = /(interview|coding round|technical round|assessment|hr round)/i.test(text);
  return { domain, stipend, hasWebsite, hasInterview };
}

function analyzeOffer(text, manualEmail = "", manualStipend = 0) {
  const { domain, stipend, hasWebsite, hasInterview } = autoExtractSignals(text, manualEmail, manualStipend);
  const isFreeDomain = !domain || FREE_DOMAINS.some((d) => domain.endsWith(d));
  const isOfficial = isFreeDomain ? 0.0 : 1.0;
  const hasStipend = stipend > 0 ? 1.0 : 0.0;
  const unrealisticStipend = stipend >= 35000 ? 1.0 : 0.0;

  let probs = { legit: 0.33, suspicious: 0.33, scam: 0.34 };

  if (MODEL) {
    const nText = MODEL.num_text_features;
    const vec = new Float64Array(nText + 5);
    const counts = new Map();
    tokenize(text).forEach((tok) => {
      if (Object.prototype.hasOwnProperty.call(MODEL.vocabulary, tok)) {
        const idx = MODEL.vocabulary[tok];
        counts.set(idx, (counts.get(idx) || 0) + 1);
      }
    });

    let normSq = 0;
    counts.forEach((tf, idx) => {
      const val = (1 + Math.log(tf)) * MODEL.idf[idx];
      vec[idx] = val;
      normSq += val * val;
    });
    if (normSq > 0) {
      const inv = 1 / Math.sqrt(normSq);
      counts.forEach((_, idx) => { vec[idx] *= inv; });
    }

    vec[nText + 0] = isOfficial;
    vec[nText + 1] = hasStipend;
    vec[nText + 2] = unrealisticStipend;
    vec[nText + 3] = hasWebsite ? 1.0 : 0.0;
    vec[nText + 4] = hasInterview ? 1.0 : 0.0;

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

  const lower = text.toLowerCase();
  const reasons = [];

  const asksFee = /(registration fee|training fee|security deposit|pay rs|pay ₹|upfront payment|processing charge|kit fee|certification fee|via upi)/i.test(lower);
  const asksSensitive = /(aadhaar|aadhar|pan card|passbook|bank details|otp|upi pin)/i.test(lower);
  const noInterview = /(no interview|without interview|direct joining|direct selection|guaranteed job|guaranteed placement)/i.test(lower);
  const referralTrap = /(referral|sell course|buy company product|commission only|certificate only)/i.test(lower);

  if (asksFee) {
    reasons.push("Asks for upfront registration, training, or deposit payment.");
    probs.scam = Math.max(probs.scam, 0.95);
    probs.legit *= 0.08;
  }
  if (asksSensitive) {
    reasons.push("Requests sensitive personal ID, bank details, or OTP prematurely.");
    probs.scam = Math.max(probs.scam, 0.93);
    probs.legit *= 0.08;
  }
  if (noInterview) {
    reasons.push("Promises direct joining or guaranteed placement without an interview.");
    probs.scam = Math.min(0.98, probs.scam + 0.18);
  }
  if (referralTrap) {
    reasons.push("Unpaid or referral-based structure with no verified mentorship.");
    probs.suspicious = Math.max(probs.suspicious, 0.72);
  }
  if (domain) {
    if (isFreeDomain) {
      reasons.push(`Uses an unverified personal email domain (${domain}).`);
    } else {
      reasons.push(`Verified corporate or institutional email domain (${domain}).`);
    }
  } else if (probs.scam > 0.5 || probs.suspicious > 0.5) {
    reasons.push("No official company domain or verified website found in the message.");
  }
  if (hasInterview && !asksFee && !asksSensitive) {
    reasons.push("Mentions a formal interview or technical assessment process.");
  }
  if (stipend >= 35000 && isFreeDomain) {
    reasons.push(`Unusually high stipend (₹${stipend.toLocaleString()}) paired with an unverified domain.`);
    probs.scam = Math.max(probs.scam, 0.9);
  }

  const total = probs.legit + probs.suspicious + probs.scam;
  probs.legit /= total;
  probs.suspicious /= total;
  probs.scam /= total;

  let label = "legit";
  if (probs.scam >= probs.legit && probs.scam >= probs.suspicious) label = "scam";
  else if (probs.suspicious >= probs.legit) label = "suspicious";

  const riskScore = Math.min(99, Math.max(4, Math.round(probs.scam * 100 + probs.suspicious * 45)));
  return {
    label,
    riskScore,
    domain,
    stipend,
    reasons: reasons.slice(0, 3)
  };
}

function renderSingleResult(text) {
  if (!text.trim()) return;
  const email = document.getElementById("emailInput").value;
  const stipend = document.getElementById("stipendInput").value;
  const res = analyzeOffer(text, email, stipend);
  lastResult = { ...res, text };

  const card = document.getElementById("resultCard");
  const badge = document.getElementById("statusBadge");
  const meta = document.getElementById("detectedMeta");
  const list = document.getElementById("reasonList");
  const csvWrap = document.getElementById("csvResultsWrap");

  card.classList.remove("hidden");
  csvWrap.classList.add("hidden");
  list.classList.remove("hidden");

  badge.className = `status-badge ${res.label}`;
  if (res.label === "scam") {
    badge.textContent = `Scam \u2022 ${res.riskScore}% Risk`;
  } else if (res.label === "suspicious") {
    badge.textContent = `Suspicious \u2022 ${res.riskScore}% Risk`;
  } else {
    badge.textContent = `Verified \u2022 Legit`;
  }

  const metaParts = [];
  if (res.domain) metaParts.push(res.domain);
  if (res.stipend > 0) metaParts.push(`₹${res.stipend.toLocaleString()}/mo`);
  meta.textContent = metaParts.join(" • ");

  list.innerHTML = res.reasons.map((r) => `<li>${r}</li>`).join("");
}

function renderCsvBatch(csvText) {
  const lines = csvText.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const rows = [];
  lines.forEach((line, idx) => {
    if (idx === 0 && line.toLowerCase().includes("description")) return;
    const parts = line.match(/(".*?"|[^",]+)(?=\s*,|\s*$)/g) || [];
    if (parts.length >= 1) {
      const desc = parts[0].replace(/^"|"$/g, "");
      const stipend = Number(parts[1] || 0);
      const domain = (parts[2] || "").replace(/^"|"$/g, "");
      const res = analyzeOffer(desc, domain, stipend);
      rows.push({ desc, ...res });
    }
  });

  if (!rows.length) return;
  const scamCount = rows.filter((r) => r.label === "scam").length;
  const suspCount = rows.filter((r) => r.label === "suspicious").length;
  const legitCount = rows.filter((r) => r.label === "legit").length;

  const card = document.getElementById("resultCard");
  const badge = document.getElementById("statusBadge");
  const meta = document.getElementById("detectedMeta");
  const list = document.getElementById("reasonList");
  const csvWrap = document.getElementById("csvResultsWrap");

  card.classList.remove("hidden");
  list.classList.add("hidden");
  csvWrap.classList.remove("hidden");

  badge.className = `status-badge ${scamCount > 0 ? "scam" : "legit"}`;
  badge.textContent = `Scanned ${rows.length} Offers`;
  meta.textContent = `${legitCount} Legit • ${suspCount} Suspicious • ${scamCount} Scam`;

  csvWrap.innerHTML = `
    <table>
      <thead><tr><th>Offer</th><th>Result</th><th>Risk</th></tr></thead>
      <tbody>
        ${rows.map((r) => `
          <tr>
            <td>${r.desc.slice(0, 68)}${r.desc.length > 68 ? "..." : ""}</td>
            <td><span class="status-badge ${r.label}" style="font-size:0.74rem;padding:2px 8px;">${r.label.toUpperCase()}</span></td>
            <td>${r.riskScore}%</td>
          </tr>
        `).join("")}
      </tbody>
    </table>
  `;
}

async function extractTextFromFile(file) {
  const name = file.name.toLowerCase();
  if (name.endsWith(".pdf") && window.pdfjsLib) {
    const buf = await file.arrayBuffer();
    const pdf = await window.pdfjsLib.getDocument({ data: buf }).promise;
    let fullText = "";
    for (let i = 1; i <= pdf.numPages; i++) {
      const page = await pdf.getPage(i);
      const content = await page.getTextContent();
      fullText += content.items.map((item) => item.str).join(" ") + "\n";
    }
    return fullText;
  }
  if (name.endsWith(".docx") && window.mammoth) {
    const buf = await file.arrayBuffer();
    const result = await window.mammoth.extractRawText({ arrayBuffer: buf });
    return result.value;
  }
  return await file.text();
}

function bindEvents() {
  const input = document.getElementById("offerInput");
  const verifyBtn = document.getElementById("verifyBtn");

  verifyBtn.addEventListener("click", () => renderSingleResult(input.value));
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      renderSingleResult(input.value);
    }
  });

  document.getElementById("toggleMetaBtn").addEventListener("click", () => {
    document.getElementById("optionalFields").classList.toggle("hidden");
  });

  document.getElementById("docUpload").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    document.getElementById("fileNameLabel").textContent = file.name;
    document.getElementById("filePill").classList.remove("hidden");

    const extracted = await extractTextFromFile(file);
    if (file.name.toLowerCase().endsWith(".csv")) {
      input.value = `Uploaded CSV: ${file.name}`;
      renderCsvBatch(extracted);
    } else {
      input.value = extracted.trim().slice(0, 3000);
      renderSingleResult(input.value);
    }
    e.target.value = "";
  });

  document.getElementById("removeFileBtn").addEventListener("click", () => {
    document.getElementById("filePill").classList.add("hidden");
    input.value = "";
    document.getElementById("resultCard").classList.add("hidden");
  });

  document.getElementById("resetCheckBtn").addEventListener("click", () => {
    input.value = "";
    document.getElementById("emailInput").value = "";
    document.getElementById("stipendInput").value = "";
    document.getElementById("optionalFields").classList.add("hidden");
    document.getElementById("filePill").classList.add("hidden");
    document.getElementById("resultCard").classList.add("hidden");
    lastResult = null;
    input.focus();
  });

  document.getElementById("shareCardBtn").addEventListener("click", () => {
    if (!lastResult) return;
    const canvas = document.createElement("canvas");
    canvas.width = 760;
    canvas.height = 360;
    const ctx = canvas.getContext("2d");

    ctx.fillStyle = "#090d16";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "#1f2937";
    ctx.lineWidth = 2;
    ctx.strokeRect(14, 14, canvas.width - 28, canvas.height - 28);

    ctx.fillStyle = "#f8fafc";
    ctx.font = "bold 20px Segoe UI, sans-serif";
    ctx.fillText("InternGuard Verification", 36, 54);

    ctx.fillStyle = lastResult.label === "scam" ? "#f43f5e" : lastResult.label === "suspicious" ? "#f59e0b" : "#22c55e";
    ctx.font = "bold 24px Segoe UI, sans-serif";
    const title = lastResult.label === "scam"
      ? `Scam • ${lastResult.riskScore}% Risk`
      : lastResult.label === "suspicious"
      ? `Suspicious • ${lastResult.riskScore}% Risk`
      : "Verified • Legit Offer";
    ctx.fillText(title, 36, 102);

    ctx.fillStyle = "#cbd5e1";
    ctx.font = "15px Segoe UI, sans-serif";
    lastResult.reasons.forEach((r, idx) => {
      ctx.fillText(`• ${r.slice(0, 82)}`, 36, 152 + idx * 32);
    });

    const link = document.createElement("a");
    link.download = "internguard-check.png";
    link.href = canvas.toDataURL("image/png");
    link.click();
  });
}

init();
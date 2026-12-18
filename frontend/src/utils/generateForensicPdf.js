import { jsPDF } from "jspdf";
import { PDF_VERDICT_PALETTE } from "../theme/colors.js";

function formatBytes(bytes) {
  if (typeof bytes !== "number" || Number.isNaN(bytes)) return "N/A";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatExifSummary(exifInfo) {
  if (!exifInfo || typeof exifInfo !== "object") {
    return "No EXIF metadata embedded in file";
  }
  const entries = Object.entries(exifInfo);
  if (entries.length === 0) {
    return "No EXIF metadata embedded in file";
  }
  return entries
    .map(([key, val]) => {
      const rendered = typeof val === "object" ? JSON.stringify(val) : String(val);
      return `${key}: ${rendered}`;
    })
    .join(" | ");
}

function getFriendlyVerdictLabel(verdict, isVideo) {
  const lower = (verdict || "").toLowerCase();
  if (lower.includes("partially")) return "Partially AI-Edited";
  if (lower.includes("uncertain") || lower.includes("needs review") || lower.includes("suspicious")) {
    return "Uncertain / Needs Review";
  }
  if (lower.includes("manipulated") || lower.includes("ai-generated") || lower.includes("deepfake")) {
    return "Likely AI-Generated";
  }
  return isVideo ? "Likely Authentic Video" : "Likely Authentic Photo";
}

function loadImageAsJpegDataUrl(src) {
  return new Promise((resolve, reject) => {
    if (!src) {
      reject(new Error("Missing image source for PDF report."));
      return;
    }
    const img = new Image();
    if (!src.startsWith("data:") && !src.startsWith("blob:")) {
      img.crossOrigin = "anonymous";
    }
    img.onload = () => {
      const maxDim = 1200;
      const scale = Math.min(1, maxDim / Math.max(img.naturalWidth || 1, img.naturalHeight || 1));
      const width = Math.max(1, Math.round((img.naturalWidth || 1) * scale));
      const height = Math.max(1, Math.round((img.naturalHeight || 1) * scale));

      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        reject(new Error("Failed to acquire canvas context for PDF image."));
        return;
      }
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, width, height);
      ctx.drawImage(img, 0, 0, width, height);
      resolve({
        dataUrl: canvas.toDataURL("image/jpeg", 0.9),
        width,
        height,
      });
    };
    img.onerror = () => reject(new Error("Unable to decode image for PDF report."));
    img.src = src;
  });
}

function drawFittedImageBox(doc, imageData, x, y, boxW, boxH, caption) {
  doc.setDrawColor(203, 213, 225);
  doc.setFillColor(248, 250, 252);
  doc.roundedRect(x, y, boxW, boxH, 2, 2, "FD");

  const pad = 2;
  const availW = boxW - pad * 2;
  const availH = boxH - pad * 2;
  const ratio = Math.min(availW / imageData.width, availH / imageData.height);
  const drawW = imageData.width * ratio;
  const drawH = imageData.height * ratio;
  const offsetX = x + (boxW - drawW) / 2;
  const offsetY = y + (boxH - drawH) / 2;

  doc.addImage(imageData.dataUrl, "JPEG", offsetX, offsetY, drawW, drawH);

  doc.setFont("helvetica", "bold");
  doc.setFontSize(8.5);
  doc.setTextColor(71, 85, 105);
  const captionLines = doc.splitTextToSize(caption, boxW);
  doc.text(captionLines, x, y + boxH + 4.5);
  return y + boxH + 4.5 + (captionLines.length - 1) * 4;
}

function buildFindingsNarrative({ analysis, isVideo, highestRiskFrame, spectrumSummary }) {
  const verdict = analysis.verdict || "Unknown";
  const lower = verdict.toLowerCase();
  const isPartial =
    lower.includes("partially") ||
    lower.includes("uncertain") ||
    lower.includes("needs review") ||
    lower.includes("suspicious");
  const isManipulated =
    !isPartial &&
    (lower.includes("manipulated") || lower.includes("ai-generated") || lower.includes("deepfake"));
  const scope = analysis.manipulation_type || analysis.signal_breakdown?.manipulation_type || "None Detected";
  const isFaceSwap = scope.toLowerCase().includes("face-swap");
  const breakdown = analysis.signal_breakdown || {};
  const details = analysis.file_details || {};
  const hasExif = details.exif_info && Object.keys(details.exif_info).length > 0;

  const parts = [];
  if (isVideo && highestRiskFrame) {
    parts.push(
      `VeriScan sampled ${analysis.frames.length} evenly spaced frames across ${analysis.duration_seconds}s of video, returning a verdict of "${verdict}" (${Number(analysis.synthetic_probability).toFixed(2)}% overall AI likelihood; ${analysis.average_fake_score.toFixed(2)}% average frame score; ${analysis.highest_fake_score.toFixed(2)}% peak at ${highestRiskFrame.timestamp}).`
    );
  } else {
    parts.push(
      `VeriScan evaluated the uploaded image across four independent neural and pixel-forensic checks, returning a verdict of "${verdict}" (Manipulation Scope: ${scope}) with an AI likelihood of ${Number(analysis.synthetic_probability).toFixed(2)}%.`
    );
  }

  if (isManipulated && !isFaceSwap) {
    parts.push(
      `Full-frame detectors identified strong synthetic generation signatures across the image (Full-Image AI Detector: ${Number(breakdown.ai_detector_score ?? 0).toFixed(2)}%, SigLIP Deepfake Classifier: ${Number(breakdown.siglip_score ?? 0).toFixed(2)}%), indicating the entire scene was synthetically generated even where background walls or borders contain low surface detail.`
    );
  } else if (isFaceSwap) {
    parts.push(
      `Facial manipulation models converged on strong deepfake or blending signatures across the tight face region (Face Region Score: ${Number(breakdown.face_synthetic_score ?? 0).toFixed(2)}%, SigLIP: ${Number(breakdown.siglip_score ?? 0).toFixed(2)}%), while surrounding clothing and camera background areas remained consistent with an original recording.`
    );
  } else if (isPartial) {
    parts.push(
      `Spatial comparison detected localized AI editing matching "${scope}" (Face Region: ${Number(breakdown.face_synthetic_score ?? 0).toFixed(2)}%, Background Region: ${Number(breakdown.background_synthetic_score ?? 0).toFixed(2)}%, Outpaint Seam Index: ${Number(breakdown.outpaint_seam_score ?? 0).toFixed(1)}).`
    );
  } else {
    parts.push(
      "Multi-model consensus, camera sensor physics, and texture-normalized Error Level Analysis (ELA) remained consistent with genuine photographic optics, dampening any isolated compression or smartphone smoothing artifacts."
    );
  }

  if (spectrumSummary) {
    parts.push(
      `2D FFT frequency analysis measured a mean log-magnitude of ${spectrumSummary.mean_magnitude} and high-to-low frequency ratio of ${spectrumSummary.high_to_low_ratio}.`
    );
  }

  if (breakdown.oem_camera_exif?.intact) {
    parts.push(
      `Intact native camera EXIF metadata (${breakdown.oem_camera_exif.make || ""} ${breakdown.oem_camera_exif.model || ""}) was present and corroborated camera origin.`
    );
  } else if (hasExif) {
    parts.push("Basic file/container metadata fields were present in the uploaded file.");
  } else {
    parts.push(
      "No camera EXIF metadata was embedded, which is common in AI-generated images as well as photos re-saved through messaging or social apps."
    );
  }

  return parts.join(" ");
}

function buildInDepthMetricsRows({ analysis, breakdown, spectrumSummary }) {
  const verdict = analysis.verdict || "";
  const lower = verdict.toLowerCase();
  const isPartial =
    lower.includes("partially") ||
    lower.includes("uncertain") ||
    lower.includes("needs review") ||
    lower.includes("suspicious");
  const isFullFake =
    !isPartial &&
    (lower.includes("manipulated") || lower.includes("ai-generated") || lower.includes("deepfake"));

  const fullAi = Number(breakdown.ai_detector_score ?? 0);
  const siglip = Number(breakdown.siglip_score ?? 0);
  const vitAi = Number(breakdown.vit_ai_score ?? 0);
  const raiw = typeof breakdown.raiw_source_score === "number" ? Number(breakdown.raiw_source_score) : null;
  const faceScore = typeof breakdown.face_synthetic_score === "number" ? Number(breakdown.face_synthetic_score) : null;
  const bgScore =
    typeof breakdown.background_synthetic_score === "number" ? Number(breakdown.background_synthetic_score) : null;
  const zones = breakdown.perimeter_zones || {};
  const boundaryRatio = typeof breakdown.boundary_ela_ratio === "number" ? Number(breakdown.boundary_ela_ratio) : null;
  const seamScore = typeof breakdown.outpaint_seam_score === "number" ? Number(breakdown.outpaint_seam_score) : null;
  const fftRatio =
    typeof breakdown.fft_high_low_ratio === "number"
      ? Number(breakdown.fft_high_low_ratio)
      : spectrumSummary?.high_to_low_ratio ?? null;

  const rows = [
    {
      metric: "Full-Image AI Detector (Ateeqq)",
      value: `${fullAi.toFixed(2)}%`,
      explanation: `Checks the whole image for diffusion and synthetic rendering artifacts. Normal real photos typically score below 40%; scores >= 75% strongly indicate full-frame AI generation. Here, ${fullAi.toFixed(2)}% ${fullAi >= 75 ? "provided strong whole-image AI evidence" : fullAi >= 45 ? "showed moderate synthetic likelihood" : "indicated natural whole-frame structure"}.`,
    },
    {
      metric: "Facial Deepfake Classifier (SigLIP)",
      value: `${siglip.toFixed(2)}%`,
      explanation: `Evaluates tight inner-face and hairline/jawline crops for face-swap or neural portrait artifacts. Real smartphone photos with portrait smoothing can occasionally spike a single model alone; here ${siglip.toFixed(2)}% ${siglip >= 80 && isFullFake ? "strongly corroborated other AI signals to confirm synthetic origin" : siglip >= 75 && !isFullFake ? "was dampened because corroborating camera/deepfake checks stayed authentic" : "remained low without facial manipulation consensus"}.`,
    },
    {
      metric: "AI-vs-Deepfake-vs-Real (ViT)",
      value: `${vitAi.toFixed(2)}%`,
      explanation: `A multi-class Vision Transformer estimating combined Artificial and Deepfake texture probability across the image (natural portraits carry ~42% baseline offset, while >= 60% supports consensus). Measured ${vitAi.toFixed(2)}% ${vitAi >= 60 ? "reinforcing multi-model synthetic confidence" : "within typical or borderline range"}.`,
    },
  ];

  if (raiw !== null) {
    rows.push({
      metric: "Camera Physics Gatekeeper (raiw)",
      value: `${raiw.toFixed(2)}% (${breakdown.raiw_detected ? "AI" : "Authentic"})`,
      explanation: `Uses 512-dimensional sensor, codec, and generator fingerprinting to detect real camera pipelines vs. 10+ AI generators. Low scores (< 35%) normally protect genuine photos from single-model false positives, though unanimous >= 80% full-frame AI detectors override it. Here it scored ${raiw.toFixed(2)}%${breakdown.raiw_source_label ? ` (${breakdown.raiw_source_label})` : ""}.`,
    });
  }

  if (faceScore !== null) {
    rows.push({
      metric: "Face Region Score",
      value: `${faceScore.toFixed(2)}%`,
      explanation: `Combines the inner +5% eye/nose/cheek crop and +22% hairline/jawline boundary crop. Authentic preserved faces stay below 40%, while face swaps or synthetic faces score above 65%. Measured ${faceScore.toFixed(2)}%, ${faceScore >= 65 ? "indicating synthetic or manipulated facial features" : "showing low isolated facial deepfake trace"}.`,
    });
  }

  if (bgScore !== null) {
    rows.push({
      metric: "Background Region Score",
      value: `${bgScore.toFixed(2)}%`,
      explanation: `Samples corner and flank patches outside the subject's face box to detect AI background replacement. Authentic camera backgrounds usually score below 40%; >= 55% points toward generated scenery. Measured ${bgScore.toFixed(2)}%.`,
    });
  }

  if (typeof zones.left_border === "number") {
    const borderSummary = `L:${Number(zones.left_border).toFixed(0)}% R:${Number(zones.right_border).toFixed(0)}% T:${Number(zones.top_border).toFixed(0)}% B:${Number(zones.bottom_border).toFixed(0)}%`;
    rows.push({
      metric: "Outer Border Outpainting",
      value: borderSummary,
      explanation: `Scores the outer 22% edges of the frame (texture-weighted by Laplacian variance so plain blurry walls don't misfire) to detect AI frame extension / outpainting (>= 62% on multiple textured edges indicates generative expansion). Measured ${borderSummary}.`,
    });
  }

  if (boundaryRatio !== null || seamScore !== null) {
    const elaVal = `${boundaryRatio !== null ? `Ratio ${boundaryRatio.toFixed(3)}` : ""}${boundaryRatio !== null && seamScore !== null ? " | " : ""}${seamScore !== null ? `Seam ${seamScore.toFixed(1)}` : ""}`;
    rows.push({
      metric: "ELA & Boundary Seam Ratio",
      value: elaVal,
      explanation: `Measures JPEG recompression error differences along the head/shoulder contour and between subject vs. borders. Boundary ELA Ratio near 1.00 (0.85-1.18) reflects uniform camera compression; values outside this range or elevated texture-normalized seam index (>= 32) suggest editing, cut-paste seams, or outpainting. Note: Full-frame AI images can show uniform ELA because the entire image was created in one pass. Measured ${elaVal}.`,
    });
  }

  if (fftRatio !== null) {
    rows.push({
      metric: "2D FFT Spatial Frequency",
      value: `Ratio ${Number(fftRatio).toFixed(3)}${spectrumSummary?.mean_magnitude ? ` (Mean ${spectrumSummary.mean_magnitude})` : ""}`,
      explanation: `Analyzes radial high-to-low frequency energy decay. Natural camera lenses exhibit smooth roll-off (roughly 0.55-0.85); extreme high-frequency drop (< 0.42) or spikes (> 0.92) indicate heavy diffusion smoothing or upsampling artifacts. Measured ${Number(fftRatio).toFixed(3)}.`,
    });
  }

  const oem = breakdown.oem_camera_exif || {};
  const exifLabel = oem.intact
    ? `Camera EXIF (${oem.make || ""} ${oem.model || ""})`.trim()
    : breakdown.provenance_status || "No Manifest / Stripped";
  rows.push({
    metric: "EXIF / C2PA Provenance",
    value: exifLabel,
    explanation: `Checks raw file bytes for cryptographic C2PA Content Credentials, AI tool tags (Google AI, Gemini, Imagen, DALL-E, Firefly), and native smartphone/DSLR ISP EXIF headers. Intact OEM EXIF acts as a soft authenticity prior; missing metadata is common in AI renders and stripped social downloads. Status: ${exifLabel}.`,
  });

  return rows;
}

export async function generateForensicPdf({ analysis, originalUrl, user }) {
  if (!analysis) {
    throw new Error("No analysis data available to export.");
  }

  const isVideo = Array.isArray(analysis.frames) && analysis.frames.length > 0;
  let highestRiskFrame = null;
  let highestRiskIndex = 0;

  if (isVideo) {
    analysis.frames.forEach((frame, idx) => {
      if (!highestRiskFrame || frame.score > highestRiskFrame.score) {
        highestRiskFrame = frame;
        highestRiskIndex = idx;
      }
    });
  }

  const sourceImgUrl = isVideo ? highestRiskFrame?.thumbnail : originalUrl;
  const heatmapImgUrl = isVideo ? highestRiskFrame?.heatmap : analysis.heatmap_image;
  const spectrumSummary = isVideo
    ? highestRiskFrame?.frequency_spectrum?.summary
    : analysis.frequency_spectrum?.summary;

  const [sourceImageData, heatmapImageData] = await Promise.all([
    loadImageAsJpegDataUrl(sourceImgUrl),
    loadImageAsJpegDataUrl(heatmapImgUrl),
  ]);

  const doc = new jsPDF({ orientation: "portrait", unit: "mm", format: "a4" });
  const pageWidth = doc.internal.pageSize.getWidth();
  const pageHeight = doc.internal.pageSize.getHeight();
  const margin = 14;
  const contentWidth = pageWidth - margin * 2;
  let y = 16;

  const ensureSpace = (neededHeight) => {
    if (y + neededHeight > pageHeight - margin) {
      doc.addPage();
      y = margin;
    }
  };

  // Header
  let logoData = null;
  try {
    logoData = await loadImageAsJpegDataUrl("/logo.png");
  } catch {
    logoData = null;
  }

  const headerTopY = y - 4;
  let titleX = margin;
  if (logoData?.dataUrl) {
    doc.addImage(logoData.dataUrl, "JPEG", margin, headerTopY, 12, 12);
    titleX = margin + 15;
  }

  doc.setFont("helvetica", "bold");
  doc.setFontSize(17);
  doc.setTextColor(15, 23, 42);
  doc.text("Forensic Authenticity Report", titleX, y + 1);

  y += 6.2;
  const rawTimestamp = analysis.file_details?.timestamp || new Date().toISOString();
  const readableDate = new Date(rawTimestamp).toUTCString();
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9);
  doc.setTextColor(71, 85, 105);
  doc.text(`Scan Date/Time: ${readableDate} (${rawTimestamp})`, titleX, y + 1);

  if (user?.full_name || user?.email) {
    y += 4.6;
    const analystLabel = [user.full_name, user.email ? `(${user.email})` : ""]
      .filter(Boolean)
      .join(" ");
    doc.text(`Analyzed By: ${analystLabel}`, titleX, y + 1);
  }

  y = Math.max(y + 4, headerTopY + 14);
  doc.setDrawColor(203, 213, 225);
  doc.setLineWidth(0.4);
  doc.line(margin, y, pageWidth - margin, y);
  y += 6;

  // Executive Verdict Banner (Page 1)
  const tier = String(analysis.verdict_tier || "").trim().toLowerCase();
  const verdictLower = (analysis.verdict || "").toLowerCase();
  const isPartial =
    tier === "partial" ||
    tier === "uncertain" ||
    (!tier &&
      (verdictLower.includes("partially") ||
        verdictLower.includes("uncertain") ||
        verdictLower.includes("needs review") ||
        verdictLower.includes("suspicious")));
  const isManipulated =
    tier === "ai" ||
    (!tier &&
      !isPartial &&
      (verdictLower.includes("manipulated") ||
        verdictLower.includes("ai-generated") ||
        verdictLower.includes("deepfake")));

  const palette = isPartial
    ? PDF_VERDICT_PALETTE.warning
    : isManipulated
      ? PDF_VERDICT_PALETTE.danger
      : PDF_VERDICT_PALETTE.authentic;

  const friendlyVerdict = getFriendlyVerdictLabel(analysis.verdict, isVideo);
  const scope = analysis.manipulation_type || analysis.signal_breakdown?.manipulation_type || "None Detected";

  doc.setFillColor(...palette.fill);
  doc.setDrawColor(...palette.border);
  doc.roundedRect(margin, y, contentWidth, 25, 2.5, 2.5, "FD");

  doc.setFont("helvetica", "bold");
  doc.setFontSize(8);
  doc.setTextColor(71, 85, 105);
  doc.text("EXECUTIVE VERDICT", margin + 5, y + 6);
  doc.text("AI LIKELIHOOD", pageWidth - margin - 5, y + 6, { align: "right" });

  doc.setFontSize(13);
  doc.setTextColor(...palette.text);
  doc.text(friendlyVerdict, margin + 5, y + 13.5);

  const probText = isVideo
    ? `${Number(analysis.highest_fake_score).toFixed(2)}% Peak (${Number(
        analysis.average_fake_score
      ).toFixed(2)}% Avg)`
    : `${Number(analysis.synthetic_probability).toFixed(2)}%`;
  doc.text(probText, pageWidth - margin - 5, y + 13.5, { align: "right" });

  doc.setFont("helvetica", "normal");
  doc.setFontSize(8.3);
  doc.setTextColor(51, 65, 85);
  doc.text(
    `Technical Classification: ${analysis.verdict || "Unknown"}  |  Manipulation Scope: ${scope}`,
    margin + 5,
    y + 20.8
  );
  y += 31;

  // Executive Written Summary
  const narrative = buildFindingsNarrative({
    analysis,
    isVideo,
    highestRiskFrame,
    spectrumSummary,
  });
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9.2);
  const narrativeLines = doc.splitTextToSize(narrative, contentWidth);
  ensureSpace(12 + narrativeLines.length * 4.4);

  doc.setFont("helvetica", "bold");
  doc.setFontSize(11);
  doc.setTextColor(15, 23, 42);
  doc.text("Executive Summary of Findings", margin, y);
  y += 5.2;

  doc.setFont("helvetica", "normal");
  doc.setFontSize(9.2);
  doc.setTextColor(51, 65, 85);
  doc.text(narrativeLines, margin, y);
  y += narrativeLines.length * 4.4 + 6;

  // Plain-English 4 Checks Summary (if available)
  const simpleChecks = Array.isArray(analysis.simple_checks) ? analysis.simple_checks : [];
  if (simpleChecks.length > 0) {
    ensureSpace(16);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(10.5);
    doc.setTextColor(15, 23, 42);
    doc.text("Plain-English Verification Checks", margin, y);
    y += 4.5;

    const cCol1 = 48;
    const cCol2 = 28;
    const cCol3 = contentWidth - cCol1 - cCol2;
    simpleChecks.forEach((chk, idx) => {
      doc.setFont("helvetica", "normal");
      doc.setFontSize(8.2);
      const wrappedSum = doc.splitTextToSize(String(chk.summary || ""), cCol3 - 5);
      const rowH = Math.max(7.2, wrappedSum.length * 3.9 + 3.2);
      ensureSpace(rowH);

      doc.setDrawColor(226, 232, 240);
      doc.setFillColor(idx % 2 === 0 ? 255 : 248, idx % 2 === 0 ? 255 : 250, idx % 2 === 0 ? 255 : 252);
      doc.rect(margin, y, contentWidth, rowH, "FD");

      doc.setFont("helvetica", "bold");
      doc.setTextColor(15, 23, 42);
      doc.text(String(chk.label || ""), margin + 2.5, y + 4.8);

      const st = String(chk.status || "");
      if (st === "AI Detected" || st === "AI Tagged") {
        doc.setTextColor(190, 18, 60);
      } else if (st === "Suspicious" || st === "Needs Review") {
        doc.setTextColor(180, 83, 9);
      } else if (st === "Unavailable" || st === "No Camera Data") {
        doc.setTextColor(71, 85, 105);
      } else {
        doc.setTextColor(4, 120, 87);
      }
      doc.text(st, margin + cCol1 + 2.5, y + 4.8);

      doc.setFont("helvetica", "normal");
      doc.setTextColor(51, 65, 85);
      doc.text(wrappedSum, margin + cCol1 + cCol2 + 2.5, y + 4.8);
      y += rowH;
    });
    y += 6;
  }

  // Visual Comparison
  ensureSpace(76);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(11);
  doc.setTextColor(15, 23, 42);
  doc.text("Visual & Anomaly Heatmap Comparison", margin, y);
  y += 4;

  const colGap = 6;
  const colWidth = (contentWidth - colGap) / 2;
  const boxHeight = 56;
  const leftCaption = isVideo
    ? `Highest-Risk Frame (#${highestRiskIndex + 1} at ${highestRiskFrame.timestamp} - ${highestRiskFrame.score.toFixed(2)}%)`
    : "Original Uploaded Image";
  const rightCaption = "Anomaly Heatmap Overlay (ELA)";

  const leftBottom = drawFittedImageBox(
    doc,
    sourceImageData,
    margin,
    y,
    colWidth,
    boxHeight,
    leftCaption
  );
  const rightBottom = drawFittedImageBox(
    doc,
    heatmapImageData,
    margin + colWidth + colGap,
    y,
    colWidth,
    boxHeight,
    rightCaption
  );
  y = Math.max(leftBottom, rightBottom) + 7;

  // In-Depth Forensic Metrics Table with Plain-English Explanations
  const breakdown = analysis.signal_breakdown || {};
  const metricRows = buildInDepthMetricsRows({ analysis, breakdown, spectrumSummary });
  if (metricRows.length > 0) {
    const mCol1 = 44;
    const mCol2 = 34;
    const mCol3 = contentWidth - mCol1 - mCol2;

    const drawMetricsHeader = () => {
      doc.setFillColor(241, 245, 249);
      doc.setDrawColor(203, 213, 225);
      doc.rect(margin, y, contentWidth, 7.5, "FD");
      doc.setFont("helvetica", "bold");
      doc.setFontSize(8);
      doc.setTextColor(51, 65, 85);
      doc.text("Forensic Metric", margin + 2.5, y + 5);
      doc.text("Measured Value", margin + mCol1 + 2.5, y + 5);
      doc.text("What This Measures & Interpretation", margin + mCol1 + mCol2 + 2.5, y + 5);
      y += 7.5;
    };

    ensureSpace(22);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(11);
    doc.setTextColor(15, 23, 42);
    doc.text("In-Depth Forensic Metrics & Interpretation", margin, y);
    y += 4.5;
    drawMetricsHeader();

    metricRows.forEach((row, idx) => {
      doc.setFont("helvetica", "bold");
      doc.setFontSize(7.8);
      const wrappedMetric = doc.splitTextToSize(row.metric, mCol1 - 4);
      doc.setFont("courier", "normal");
      doc.setFontSize(7.8);
      const wrappedValue = doc.splitTextToSize(row.value, mCol2 - 4);
      doc.setFont("helvetica", "normal");
      doc.setFontSize(7.8);
      const wrappedExp = doc.splitTextToSize(row.explanation, mCol3 - 5);

      const lineCount = Math.max(wrappedMetric.length, wrappedValue.length, wrappedExp.length);
      const rowH = Math.max(9, lineCount * 3.6 + 3.6);
      if (y + rowH > pageHeight - margin) {
        doc.addPage();
        y = margin;
        drawMetricsHeader();
      }

      doc.setDrawColor(226, 232, 240);
      doc.setFillColor(idx % 2 === 0 ? 255 : 248, idx % 2 === 0 ? 255 : 250, idx % 2 === 0 ? 255 : 252);
      doc.rect(margin, y, contentWidth, rowH, "FD");

      doc.setFont("helvetica", "bold");
      doc.setFontSize(7.8);
      doc.setTextColor(15, 23, 42);
      doc.text(wrappedMetric, margin + 2.5, y + 4.4);

      doc.setFont("courier", "normal");
      doc.setFontSize(7.8);
      doc.setTextColor(15, 23, 42);
      doc.text(wrappedValue, margin + mCol1 + 2.5, y + 4.4);

      doc.setFont("helvetica", "normal");
      doc.setFontSize(7.8);
      doc.setTextColor(51, 65, 85);
      doc.text(wrappedExp, margin + mCol1 + mCol2 + 2.5, y + 4.4);
      y += rowH;
    });
    y += 6;
  }

  // AI Localization Summary (Where AI Detected vs Authentic + Spatial Zone Table)
  const fSummary = analysis.forensic_summary;
  if (fSummary) {
    ensureSpace(24);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(11);
    doc.setTextColor(15, 23, 42);
    doc.text("Spatial Localization & Zone Breakdown", margin, y);
    y += 5;

    const calloutBlocks = [
      { title: "Where AI Was Detected", body: fSummary.where_ai_included || "None reported." },
      { title: "Where Image Looks Authentic", body: fSummary.where_authentic || "None confirmed." },
    ];
    calloutBlocks.forEach((blk) => {
      doc.setFont("helvetica", "normal");
      doc.setFontSize(8.8);
      const wrappedBody = doc.splitTextToSize(String(blk.body), contentWidth - 8);
      const blkH = Math.max(12, wrappedBody.length * 4.1 + 8);
      ensureSpace(blkH + 2);
      doc.setDrawColor(203, 213, 225);
      doc.setFillColor(248, 250, 252);
      doc.roundedRect(margin, y, contentWidth, blkH, 2, 2, "FD");
      doc.setFont("helvetica", "bold");
      doc.setFontSize(8.5);
      doc.setTextColor(15, 23, 42);
      doc.text(blk.title, margin + 4, y + 5.2);
      doc.setFont("helvetica", "normal");
      doc.setFontSize(8.6);
      doc.setTextColor(51, 65, 85);
      doc.text(wrappedBody, margin + 4, y + 10);
      y += blkH + 3;
    });

    const zoneRows = Array.isArray(fSummary.zone_breakdown) ? fSummary.zone_breakdown : [];
    if (zoneRows.length > 0) {
      const zCol1 = 44;
      const zCol2 = 22;
      const zCol3 = 42;
      const zCol4 = contentWidth - zCol1 - zCol2 - zCol3;
      const drawZoneHeader = () => {
        doc.setFillColor(241, 245, 249);
        doc.setDrawColor(203, 213, 225);
        doc.rect(margin, y, contentWidth, 7.2, "FD");
        doc.setFont("helvetica", "bold");
        doc.setFontSize(8);
        doc.setTextColor(51, 65, 85);
        doc.text("Zone", margin + 2.5, y + 4.8);
        doc.text("Score", margin + zCol1 + 2.5, y + 4.8);
        doc.text("Status", margin + zCol1 + zCol2 + 2.5, y + 4.8);
        doc.text("Finding", margin + zCol1 + zCol2 + zCol3 + 2.5, y + 4.8);
        y += 7.2;
      };

      ensureSpace(16);
      drawZoneHeader();
      zoneRows.forEach((z, idx) => {
        doc.setFont("helvetica", "normal");
        doc.setFontSize(8);
        const wrappedReason = doc.splitTextToSize(String(z.reason || ""), zCol4 - 5);
        const rowH = Math.max(7.2, wrappedReason.length * 3.8 + 3.2);
        if (y + rowH > pageHeight - margin) {
          doc.addPage();
          y = margin;
          drawZoneHeader();
        }
        doc.setDrawColor(226, 232, 240);
        doc.setFillColor(idx % 2 === 0 ? 255 : 248, idx % 2 === 0 ? 255 : 250, idx % 2 === 0 ? 255 : 252);
        doc.rect(margin, y, contentWidth, rowH, "FD");

        doc.setFont("helvetica", "bold");
        doc.setTextColor(15, 23, 42);
        doc.text(String(z.zone || ""), margin + 2.5, y + 4.8);

        doc.setFont("courier", "normal");
        doc.text(`${Number(z.ai_score ?? 0).toFixed(1)}%`, margin + zCol1 + 2.5, y + 4.8);

        doc.setFont("helvetica", "bold");
        if (z.status === "AI Detected") {
          doc.setTextColor(190, 18, 60);
        } else if (z.status === "Mild Re-encoding / Noise") {
          doc.setTextColor(180, 83, 9);
        } else {
          doc.setTextColor(4, 120, 87);
        }
        doc.text(String(z.status || ""), margin + zCol1 + zCol2 + 2.5, y + 4.8);

        doc.setFont("helvetica", "normal");
        doc.setTextColor(51, 65, 85);
        doc.text(wrappedReason, margin + zCol1 + zCol2 + zCol3 + 2.5, y + 4.8);
        y += rowH;
      });
      y += 6;
    }
  }

  // Chain of Custody / File Provenance Table
  const details = analysis.file_details || {};
  const provenanceRows = [
    ["Filename", details.filename || "N/A"],
    [
      "Resolution & Format",
      `${details.resolution || "N/A"} (${details.format || "UNKNOWN"}, ${formatBytes(
        details.file_size_bytes
      )})`,
    ],
    ["SHA-256 Hash", details.sha256_hash || "N/A"],
    ["Scan Timestamp (UTC)", details.timestamp || "N/A"],
    ["EXIF / Metadata", formatExifSummary(details.exif_info)],
  ];

  const labelColW = 44;
  const valueColW = contentWidth - labelColW;

  ensureSpace(18);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(11);
  doc.setTextColor(15, 23, 42);
  doc.text("File Provenance & Chain of Custody", margin, y);
  y += 4.5;

  const drawProvenanceHeader = () => {
    doc.setFillColor(241, 245, 249);
    doc.setDrawColor(203, 213, 225);
    doc.rect(margin, y, contentWidth, 7.5, "FD");
    doc.setFont("helvetica", "bold");
    doc.setFontSize(8.5);
    doc.setTextColor(51, 65, 85);
    doc.text("Field", margin + 3, y + 5);
    doc.text("Recorded Value", margin + labelColW + 3, y + 5);
    y += 7.5;
  };

  drawProvenanceHeader();

  provenanceRows.forEach(([label, rawValue]) => {
    doc.setFont("courier", "normal");
    doc.setFontSize(8.2);
    const wrappedVal = doc.splitTextToSize(String(rawValue), valueColW - 6);
    const rowHeight = Math.max(8, wrappedVal.length * 4.1 + 3.6);

    if (y + rowHeight > pageHeight - margin) {
      doc.addPage();
      y = margin;
      drawProvenanceHeader();
    }

    doc.setDrawColor(226, 232, 240);
    doc.setFillColor(255, 255, 255);
    doc.rect(margin, y, labelColW, rowHeight, "FD");
    doc.rect(margin + labelColW, y, valueColW, rowHeight, "FD");

    doc.setFont("helvetica", "bold");
    doc.setFontSize(8.5);
    doc.setTextColor(51, 65, 85);
    doc.text(label, margin + 3, y + 5.2);

    doc.setFont("courier", "normal");
    doc.setFontSize(8.2);
    doc.setTextColor(15, 23, 42);
    doc.text(wrappedVal, margin + labelColW + 3, y + 5.2);

    y += rowHeight;
  });

  y += 7;

  // Video Temporal Frame Table
  if (isVideo) {
    const colWidths = [26, 40, 48, contentWidth - 114];
    const drawFrameTableHeader = () => {
      doc.setFillColor(241, 245, 249);
      doc.setDrawColor(203, 213, 225);
      doc.rect(margin, y, contentWidth, 7.5, "FD");
      doc.setFont("helvetica", "bold");
      doc.setFontSize(8.5);
      doc.setTextColor(51, 65, 85);
      doc.text("Frame", margin + 3, y + 5);
      doc.text("Timestamp", margin + colWidths[0] + 3, y + 5);
      doc.text("AI Likelihood", margin + colWidths[0] + colWidths[1] + 3, y + 5);
      doc.text(
        "Frame Assessment",
        margin + colWidths[0] + colWidths[1] + colWidths[2] + 3,
        y + 5
      );
      y += 7.5;
    };

    ensureSpace(22);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(11);
    doc.setTextColor(15, 23, 42);
    doc.text("Temporal Frame Scores", margin, y);
    y += 4.5;

    drawFrameTableHeader();

    analysis.frames.forEach((frame, idx) => {
      const rowHeight = 7.5;
      if (y + rowHeight > pageHeight - margin) {
        doc.addPage();
        y = margin;
        drawFrameTableHeader();
      }

      const isFrameDanger = frame.score >= 70;
      const isFrameWarn = frame.score >= 40 && frame.score < 70;
      doc.setDrawColor(226, 232, 240);
      doc.setFillColor(idx % 2 === 0 ? 255 : 248, idx % 2 === 0 ? 255 : 250, idx % 2 === 0 ? 255 : 252);
      doc.rect(margin, y, contentWidth, rowHeight, "FD");

      doc.setFont("helvetica", "normal");
      doc.setFontSize(8.5);
      doc.setTextColor(15, 23, 42);
      doc.text(`#${idx + 1}`, margin + 3, y + 5);
      doc.text(String(frame.timestamp), margin + colWidths[0] + 3, y + 5);
      doc.text(`${Number(frame.score).toFixed(2)}%`, margin + colWidths[0] + colWidths[1] + 3, y + 5);

      if (isFrameDanger) {
        doc.setTextColor(190, 18, 60);
      } else if (isFrameWarn) {
        doc.setTextColor(180, 83, 9);
      } else {
        doc.setTextColor(4, 120, 87);
      }
      doc.text(
        isFrameDanger
          ? "Manipulated / Deepfake"
          : isFrameWarn
            ? "Partial / Edited"
            : "Authentic",
        margin + colWidths[0] + colWidths[1] + colWidths[2] + 3,
        y + 5
      );

      y += rowHeight;
    });
  }

  const baseName = (details.filename || "media")
    .replace(/\.[^.]+$/, "")
    .replace(/[^a-zA-Z0-9_-]+/g, "_");
  doc.save(`forensic-report-${baseName}.pdf`);
}

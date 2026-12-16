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
  const isFake = verdict.toLowerCase().includes("manipulated");
  const details = analysis.file_details || {};
  const hasExif = details.exif_info && Object.keys(details.exif_info).length > 0;

  const parts = [];
  if (isVideo && highestRiskFrame) {
    parts.push(
      `Automated temporal analysis sampled ${analysis.frames.length} evenly spaced frames across ${analysis.duration_seconds}s of video. The neural classifier (prithivMLmods/deepfake-detector-model-v1) produced an overall verdict of "${verdict}", with an average synthetic probability of ${analysis.average_fake_score.toFixed(2)}% and a peak synthetic probability of ${analysis.highest_fake_score.toFixed(2)}% observed at timestamp ${highestRiskFrame.timestamp}.`
    );
  } else {
    parts.push(
      `The SigLIP deepfake classifier (prithivMLmods/deepfake-detector-model-v1) evaluated the uploaded image and returned a verdict of "${verdict}" with a synthetic manipulation probability of ${Number(analysis.synthetic_probability).toFixed(2)}%.`
    );
  }

  parts.push(
    isFake
      ? "Error Level Analysis (ELA) highlights localized compression inconsistencies in the anomaly heatmap overlay that are consistent with synthetic generation or post-processing edits."
      : "Error Level Analysis (ELA) shows comparatively uniform JPEG recompression residuals across the frame without pronounced localized manipulation artifacts."
  );

  if (spectrumSummary) {
    parts.push(
      `2D Fast Fourier Transform (FFT) spectral profiling measured a mean log-magnitude of ${spectrumSummary.mean_magnitude} and a high-to-low spatial frequency ratio of ${spectrumSummary.high_to_low_ratio}.`
    );
  }

  parts.push(
    hasExif
      ? "Container/EXIF metadata fields were present and preserved in the provenance table below."
      : "No embedded EXIF camera metadata tags were detected, which is common in re-encoded web exports and AI-generated media."
  );

  return parts.join(" ");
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
  doc.setFontSize(18);
  doc.setTextColor(15, 23, 42);
  doc.text("Forensic Authenticity Report", titleX, y + 1);

  y += 6.5;
  const rawTimestamp = analysis.file_details?.timestamp || new Date().toISOString();
  const readableDate = new Date(rawTimestamp).toUTCString();
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9.5);
  doc.setTextColor(71, 85, 105);
  doc.text(`Scan Date/Time: ${readableDate} (${rawTimestamp})`, titleX, y + 1);

  if (user?.full_name || user?.email) {
    y += 4.8;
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

  // Overall Verdict & Synthetic Probability card
  const verdictLower = (analysis.verdict || "").toLowerCase();
  const isPartial = verdictLower.includes("partially");
  const isManipulated =
    !isPartial &&
    (verdictLower.includes("manipulated") ||
      verdictLower.includes("ai-generated") ||
      verdictLower.includes("deepfake"));

  const palette = isPartial
    ? PDF_VERDICT_PALETTE.warning
    : isManipulated
      ? PDF_VERDICT_PALETTE.danger
      : PDF_VERDICT_PALETTE.authentic;

  doc.setFillColor(...palette.fill);
  doc.setDrawColor(...palette.border);
  doc.roundedRect(margin, y, contentWidth, 22, 2.5, 2.5, "FD");

  doc.setFont("helvetica", "bold");
  doc.setFontSize(8);
  doc.setTextColor(71, 85, 105);
  doc.text("OVERALL VERDICT", margin + 5, y + 6.5);
  doc.text("SYNTHETIC PROBABILITY", pageWidth - margin - 5, y + 6.5, { align: "right" });

  doc.setFontSize(12.5);
  doc.setTextColor(...palette.text);
  doc.text(analysis.verdict || "Unknown", margin + 5, y + 15.5);

  const probText = isVideo
    ? `${Number(analysis.highest_fake_score).toFixed(2)}% Peak (${Number(
        analysis.average_fake_score
      ).toFixed(2)}% Avg)`
    : `${Number(analysis.synthetic_probability).toFixed(2)}%`;
  doc.text(probText, pageWidth - margin - 5, y + 15.5, { align: "right" });
  y += 29;

  // Visual Comparison
  ensureSpace(76);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(11);
  doc.setTextColor(15, 23, 42);
  doc.text("Visual & Anomaly Heatmap Comparison", margin, y);
  y += 4;

  const colGap = 6;
  const colWidth = (contentWidth - colGap) / 2;
  const boxHeight = 58;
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

  // Short written explanation of findings
  const narrative = buildFindingsNarrative({
    analysis,
    isVideo,
    highestRiskFrame,
    spectrumSummary,
  });
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9.5);
  const narrativeLines = doc.splitTextToSize(narrative, contentWidth);
  ensureSpace(12 + narrativeLines.length * 4.6);

  doc.setFont("helvetica", "bold");
  doc.setFontSize(11);
  doc.setTextColor(15, 23, 42);
  doc.text("Summary of Findings", margin, y);
  y += 5.5;

  doc.setFont("helvetica", "normal");
  doc.setFontSize(9.5);
  doc.setTextColor(51, 65, 85);
  doc.text(narrativeLines, margin, y);
  y += narrativeLines.length * 4.6 + 6;

  // AI Localization Summary (Where AI Detected vs Authentic + Zone Table)
  const fSummary = analysis.forensic_summary;
  if (fSummary) {
    ensureSpace(24);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(11);
    doc.setTextColor(15, 23, 42);
    doc.text("AI Localization Summary", margin, y);
    y += 5;

    const calloutBlocks = [
      { title: "Where AI Was Detected", body: fSummary.where_ai_included || "None reported." },
      { title: "Where Image Looks Authentic", body: fSummary.where_authentic || "None confirmed." },
    ];
    calloutBlocks.forEach((blk) => {
      doc.setFont("helvetica", "normal");
      doc.setFontSize(9);
      const wrappedBody = doc.splitTextToSize(String(blk.body), contentWidth - 8);
      const blkH = Math.max(12, wrappedBody.length * 4.2 + 8);
      ensureSpace(blkH + 2);
      doc.setDrawColor(203, 213, 225);
      doc.setFillColor(248, 250, 252);
      doc.roundedRect(margin, y, contentWidth, blkH, 2, 2, "FD");
      doc.setFont("helvetica", "bold");
      doc.setFontSize(8.5);
      doc.setTextColor(15, 23, 42);
      doc.text(blk.title, margin + 4, y + 5.2);
      doc.setFont("helvetica", "normal");
      doc.setFontSize(8.8);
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

  // Signal Breakdown Table (Spatial Face vs Background + Dual-Model + C2PA)
  const breakdown = analysis.signal_breakdown;
  if (breakdown) {
    const signalRows = [
      ["Manipulation Scope", breakdown.manipulation_type || analysis.manipulation_type || "None Detected"],
    ];
    if (typeof breakdown.face_synthetic_score === "number") {
      signalRows.push(["Face Region Score", `${Number(breakdown.face_synthetic_score).toFixed(2)}%`]);
    }
    if (typeof breakdown.background_synthetic_score === "number") {
      signalRows.push(["Background Region Score", `${Number(breakdown.background_synthetic_score).toFixed(2)}%`]);
    }
    signalRows.push(
      [
        "Full-Image AI Detector",
        `${Number(breakdown.ai_detector_score ?? breakdown.vit_ai_score ?? 0).toFixed(2)}%`,
      ],
      ["Deepfake Model (SigLIP)", `${Number(breakdown.siglip_score ?? 0).toFixed(2)}%`],
      ["C2PA / AI Provenance", breakdown.provenance_status || "No Manifest / Stripped"]
    );
    if (typeof breakdown.boundary_ela_ratio === "number") {
      signalRows.push(["Boundary ELA Ratio", String(breakdown.boundary_ela_ratio)]);
    }

    ensureSpace(14 + signalRows.length * 8);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(11);
    doc.setTextColor(15, 23, 42);
    doc.text("Multi-Signal Forensic Breakdown", margin, y);
    y += 4.5;

    const sigLabelW = 76;
    const sigValW = contentWidth - sigLabelW;
    signalRows.forEach(([sigLabel, sigVal], idx) => {
      doc.setFont("courier", "normal");
      doc.setFontSize(8.5);
      const wrappedSig = doc.splitTextToSize(String(sigVal), sigValW - 6);
      const rowH = Math.max(7.5, wrappedSig.length * 4.2 + 3.4);
      ensureSpace(rowH);

      doc.setDrawColor(226, 232, 240);
      doc.setFillColor(idx % 2 === 0 ? 255 : 248, idx % 2 === 0 ? 255 : 250, idx % 2 === 0 ? 255 : 252);
      doc.rect(margin, y, sigLabelW, rowH, "FD");
      doc.rect(margin + sigLabelW, y, sigValW, rowH, "FD");

      doc.setFont("helvetica", "bold");
      doc.setFontSize(8.5);
      doc.setTextColor(51, 65, 85);
      doc.text(sigLabel, margin + 3, y + 5);

      doc.setFont("courier", "normal");
      doc.setFontSize(8.5);
      doc.setTextColor(15, 23, 42);
      doc.text(wrappedSig, margin + sigLabelW + 3, y + 5);
      y += rowH;
    });
    y += 6;
  }

  // File Provenance Table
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
  doc.text("File Provenance", margin, y);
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
    doc.setFontSize(8.5);
    const wrappedVal = doc.splitTextToSize(String(rawValue), valueColW - 6);
    const rowHeight = Math.max(8, wrappedVal.length * 4.2 + 3.6);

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
    doc.setFontSize(8.3);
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
      doc.text("Fake Score", margin + colWidths[0] + colWidths[1] + 3, y + 5);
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

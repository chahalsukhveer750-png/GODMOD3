(() => {
  const form = document.getElementById("uploadForm");
  const fileInput = document.getElementById("videoFile");
  const dropzone = document.getElementById("dropzone");
  const dropzoneEmpty = document.getElementById("dropzoneEmpty");
  const dropzoneSelected = document.getElementById("dropzoneSelected");
  const selectedFileName = document.getElementById("selectedFileName");
  const selectedFileMeta = document.getElementById("selectedFileMeta");
  const clearFileBtn = document.getElementById("clearFileBtn");
  const clipCountSelect = document.getElementById("clipCount");
  const submitBtn = document.getElementById("submitBtn");
  const submitBtnText = document.getElementById("submitBtnText");
  const formError = document.getElementById("formError");

  const progressPanel = document.getElementById("progressPanel");
  const progressTitle = document.getElementById("progressTitle");
  const progressMessage = document.getElementById("progressMessage");
  const progressPct = document.getElementById("progressPct");
  const progressFill = document.getElementById("progressFill");

  const resultsSection = document.getElementById("resultsSection");
  const resultsBanner = document.getElementById("resultsBanner");
  const resultModeBadge = document.getElementById("resultModeBadge");
  const resultWhisperBadge = document.getElementById("resultWhisperBadge");
  const resultsHeading = document.getElementById("resultsHeading");
  const resultsMeta = document.getElementById("resultsMeta");
  const fallbackNotice = document.getElementById("fallbackNotice");
  const downloadAllBtn = document.getElementById("downloadAllBtn");
  const timelineSvg = document.getElementById("timelineSvg");
  const speechLegendItem = document.getElementById("speechLegendItem");
  const timelineAudioNote = document.getElementById("timelineAudioNote");
  const outputPathNote = document.getElementById("outputPathNote");
  const transcriptPanel = document.getElementById("transcriptPanel");
  const transcriptHeading = document.getElementById("transcriptHeading");
  const transcriptMeta = document.getElementById("transcriptMeta");
  const transcriptActions = document.getElementById("transcriptActions");
  const downloadTranscriptTxt = document.getElementById("downloadTranscriptTxt");
  const downloadTranscriptJson = document.getElementById("downloadTranscriptJson");
  const transcriptContent = document.getElementById("transcriptContent");
  const clipsGrid = document.getElementById("clipsGrid");

  const jobsList = document.getElementById("jobsList");
  const refreshJobsBtn = document.getElementById("refreshJobsBtn");
  const ffmpegChip = document.getElementById("ffmpegChip");
  const whisperChip = document.getElementById("whisperChip");
  const maxUploadHint = document.getElementById("maxUploadHint");

  let activePollTimer = null;

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "0 MB";
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function formatTime(sec) {
    const s = Math.max(0, Math.round(Number(sec) || 0));
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function showError(msg) {
    formError.textContent = msg;
    formError.classList.remove("hidden");
  }

  function clearError() {
    formError.textContent = "";
    formError.classList.add("hidden");
  }

  function updateSubmitButtonLabel() {
    const count = clipCountSelect.value || "5";
    const selectedMode = form.querySelector('input[name="mode"]:checked')?.value || "auto";
    if (selectedMode === "test_even") {
      submitBtnText.textContent = `Generate ${count} Evenly Spaced Test Clips`;
    } else {
      submitBtnText.textContent = `Generate ${count} Highlight Clips`;
    }
  }

  function updateFileDisplay(file) {
    if (!file) {
      dropzoneEmpty.classList.remove("hidden");
      dropzoneSelected.classList.add("hidden");
      return;
    }
    selectedFileName.textContent = file.name;
    selectedFileMeta.textContent = `${formatBytes(file.size)} · Ready to analyze`;
    dropzoneEmpty.classList.add("hidden");
    dropzoneSelected.classList.remove("hidden");
  }

  clipCountSelect.addEventListener("change", updateSubmitButtonLabel);
  form.querySelectorAll('input[name="mode"]').forEach((el) => {
    el.addEventListener("change", updateSubmitButtonLabel);
  });

  fileInput.addEventListener("change", () => {
    clearError();
    updateFileDisplay(fileInput.files?.[0] || null);
  });

  clearFileBtn.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    fileInput.value = "";
    updateFileDisplay(null);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const files = e.dataTransfer?.files;
    if (files && files.length > 0) {
      fileInput.files = files;
      clearError();
      updateFileDisplay(files[0]);
    }
  });

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) return;
      const data = await res.json();
      ffmpegChip.textContent = data.ffmpeg ? "FFmpeg: Ready" : "FFmpeg: Missing";
      ffmpegChip.className = `status-chip ${data.ffmpeg ? "ok" : "warn"}`;

      if (data.whisper?.installed) {
        const suffix = data.whisper.verified ? "Verified" : `Model: ${data.whisper.model}`;
        whisperChip.textContent = `Whisper Speech-to-Text (${suffix})`;
        whisperChip.className = "status-chip ok";
      } else {
        whisperChip.textContent = "Whisper: Not Installed";
        whisperChip.className = "status-chip warn";
      }
      if (data.max_upload_mb) {
        maxUploadHint.textContent = `MP4 up to ${data.max_upload_mb} MB`;
      }
    } catch {
      ffmpegChip.textContent = "Server: Offline";
      ffmpegChip.className = "status-chip warn";
    }
  }

  function renderTimeline(manifest) {
    const analysis = manifest.analysis || {};
    const timeline = analysis.timeline || [];
    const duration = Math.max(1, Number(manifest.source_video?.duration || timeline.length || 1));
    const wrapEl = document.getElementById("timelineChartWrap");
    const width = Math.max(320, Math.round((wrapEl?.clientWidth || 800) - 16));
    const height = 152;
    timelineSvg.setAttribute("viewBox", `0 0 ${width} ${height}`);

    const padL = 32;
    const padR = 12;
    const padT = 14;
    const padB = 24;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    const xFor = (t) => padL + (Math.min(duration, Math.max(0, t)) / duration) * plotW;
    const yFor = (val) => padT + plotH - (Math.min(100, Math.max(0, val)) / 100) * plotH;

    let svg = "";

    [0, 50, 100].forEach((tick) => {
      const y = yFor(tick).toFixed(1);
      svg += `<line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="#e3e0d8" stroke-width="1" />`;
      svg += `<text x="${padL - 6}" y="${Number(y) + 4}" text-anchor="end" font-size="10" fill="#707884" font-family="JetBrains Mono, monospace">${tick}</text>`;
    });

    (analysis.evenly_spaced_reference || []).forEach((ref) => {
      const x1 = xFor(ref.start_time);
      const x2 = xFor(ref.end_time);
      const w = Math.max(3, x2 - x1);
      svg += `<rect x="${x1.toFixed(1)}" y="${padT}" width="${w.toFixed(1)}" height="${plotH}" fill="none" stroke="#b45309" stroke-width="1.3" stroke-dasharray="4 3" rx="3" opacity="0.7" />`;
    });

    (manifest.clips || []).forEach((clip) => {
      const x1 = xFor(clip.start_time);
      const x2 = xFor(clip.end_time);
      const w = Math.max(4, x2 - x1);
      const isTest = clip.selection_mode !== "ai_highlight";
      const fill = isTest ? "rgba(180,83,9,0.18)" : "rgba(13,110,98,0.22)";
      const stroke = isTest ? "#b45309" : "#0d6e62";
      svg += `<rect x="${x1.toFixed(1)}" y="${padT}" width="${w.toFixed(1)}" height="${plotH}" fill="${fill}" stroke="${stroke}" stroke-width="1.2" rx="3" />`;
      svg += `<text x="${(x1 + w / 2).toFixed(1)}" y="${padT + 13}" text-anchor="middle" font-size="10" font-weight="700" fill="${stroke}" font-family="JetBrains Mono, monospace">#${clip.rank}</text>`;
    });

    // Optional speech curve from Whisper timestamps
    const hasSpeech = Boolean(analysis.speech_analyzed);
    speechLegendItem.classList.toggle("hidden", !hasSpeech);
    if (hasSpeech && timeline.length > 0) {
      const sPts = timeline
        .map((pt) => `${xFor(pt.second + 0.5).toFixed(1)},${yFor(pt.speech || 0).toFixed(1)}`)
        .join(" ");
      svg += `<polyline points="${sPts}" fill="none" stroke="#1d4ed8" stroke-width="1.5" stroke-dasharray="3 2" opacity="0.85" />`;
    }

    if (timeline.length > 0) {
      const pts = timeline
        .map((pt) => `${xFor(pt.second + 0.5).toFixed(1)},${yFor(pt.combined).toFixed(1)}`)
        .join(" ");
      svg += `<polyline points="${pts}" fill="none" stroke="#15191e" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" />`;
    }

    const tickCount = Math.min(6, Math.max(2, Math.round(duration / 10)));
    for (let i = 0; i <= tickCount; i++) {
      const t = (duration * i) / tickCount;
      const x = xFor(t).toFixed(1);
      const anchor = i === 0 ? "start" : i === tickCount ? "end" : "middle";
      svg += `<text x="${x}" y="${height - 6}" text-anchor="${anchor}" font-size="10" fill="#707884" font-family="JetBrains Mono, monospace">${formatTime(t)}</text>`;
    }

    timelineSvg.innerHTML = svg;

    const parts = [];
    if (analysis.audio_analyzed) parts.push("Audio");
    parts.push("Visual");
    if (analysis.speech_analyzed) parts.push("Whisper Speech");
    timelineAudioNote.textContent = `${parts.join(" + ")} analysis active (std dev ${analysis.signal_std})`;
    outputPathNote.textContent = `Saved: output/${manifest.job_id}/`;
  }

  function renderTranscript(manifest) {
    const tr = manifest.transcript || {};
    transcriptPanel.classList.remove("hidden");

    if (tr.available && tr.source === "whisper" && (tr.segments || []).length > 0) {
      transcriptHeading.textContent = "Whisper Speech-to-Text Transcript";
      const langStr = tr.language
        ? ` · Language: ${tr.language.toUpperCase()} (${Math.round((tr.language_probability || 0) * 100)}%)`
        : "";
      transcriptMeta.textContent = `${tr.segments.length} timestamped segments · ${tr.backend || "faster-whisper"} (${tr.model_name || "base"})${langStr}`;
      transcriptActions.classList.remove("hidden");
      downloadTranscriptTxt.href = tr.transcript_txt_url || "#";
      downloadTranscriptJson.href = tr.transcript_url || "#";
      transcriptContent.innerHTML = tr.segments
        .map(
          (seg) => `
            <div class="transcript-row">
              <span class="transcript-row-time">${formatTime(seg.start)}–${formatTime(seg.end)}</span>
              <span>${escapeHtml(seg.text)}</span>
            </div>
          `
        )
        .join("");
      return;
    }

    transcriptHeading.textContent = "Transcript Status";
    transcriptActions.classList.add("hidden");
    transcriptMeta.textContent = tr.label || "Signal-Based Captions (No Speech Transcript)";
    transcriptContent.innerHTML = `<p class="transcript-note">${escapeHtml(tr.error || "No speech transcript was generated for this video. Clips use signal-based captions instead.")}</p>`;
  }

  function renderResults(manifest) {
    const analysis = manifest.analysis || {};
    const tr = manifest.transcript || {};
    const isTestRun = analysis.effective_mode !== "ai_highlight";
    const isVertical = manifest.settings?.aspect_ratio === "vertical";
    const hasSpeech = Boolean(analysis.speech_analyzed);

    resultsBanner.classList.toggle("is-test", isTestRun);
    resultModeBadge.className = `mode-badge ${isTestRun ? "is-test" : ""}`;
    resultModeBadge.textContent = isTestRun
      ? "Evenly Spaced Test Clips (Not AI Ranked)"
      : "AI-Selected Highlights";

    if (tr.available && tr.source === "whisper") {
      resultWhisperBadge.textContent = "Whisper Speech-to-Text";
      resultWhisperBadge.classList.remove("hidden");
    } else {
      resultWhisperBadge.classList.add("hidden");
    }

    resultsHeading.textContent = `${manifest.clips.length} clips ready from "${manifest.source_filename}"`;
    const src = manifest.source_video || {};
    resultsMeta.textContent = `Source: ${formatTime(src.duration)} (${src.width}×${src.height}, ${src.has_audio ? "with audio" : "silent"}) · Saved in output/${manifest.job_id}/`;

    if (analysis.fallback_used && analysis.fallback_reason) {
      fallbackNotice.textContent = `Fallback notice: ${analysis.fallback_reason}. Clips below are labeled honestly as evenly spaced test slices.`;
      fallbackNotice.classList.remove("hidden");
    } else {
      fallbackNotice.classList.add("hidden");
    }

    downloadAllBtn.href = manifest.zip_url;
    resultsSection.classList.remove("hidden");
    renderTimeline(manifest);
    renderTranscript(manifest);

    clipsGrid.innerHTML = manifest.clips
      .map((clip) => {
        const clipIsTest = clip.selection_mode !== "ai_highlight";
        const isWhisperClip = clip.transcript_source === "whisper";
        const captionsHtml = (clip.captions || [])
          .map((c) => `<li><span class="clip-time">${formatTime(c.start)}</span> ${escapeHtml(c.text)}</li>`)
          .join("");
        const speechBarHtml = hasSpeech
          ? `
                <div class="signal-col">
                  <div class="signal-col-label"><span>Speech</span><span>${(clip.speech_score || 0).toFixed(0)}</span></div>
                  <div class="bar-track"><div class="bar-fill ${clipIsTest ? "is-test" : ""}" style="width:${Math.min(100, clip.speech_score || 0)}%;${clipIsTest ? "" : "background:#1d4ed8"}"></div></div>
                </div>
            `
          : "";
        return `
          <article class="clip-card">
            <div class="clip-video-wrap ${isVertical ? "is-vertical" : ""}">
              <video controls playsinline preload="metadata" poster="${escapeHtml(clip.thumbnail_url)}">
                <source src="${escapeHtml(clip.url)}" type="video/mp4" />
              </video>
            </div>
            <div class="clip-body">
              <div class="clip-top-row">
                <span class="mode-badge ${clipIsTest ? "is-test" : ""}">
                  ${clipIsTest ? "Test Slice" : `AI Pick #${clip.rank}`}
                </span>
                <span class="clip-time">${formatTime(clip.start_time)}–${formatTime(clip.end_time)} · ${clip.score.toFixed(0)}/100</span>
              </div>
              <h3 class="clip-title">${escapeHtml(clip.title)}</h3>
              <p class="clip-reason">${escapeHtml(clip.selection_reason)}</p>

              <div class="signal-bars ${hasSpeech ? "has-speech" : ""}" aria-label="Signal scores">
                <div class="signal-col">
                  <div class="signal-col-label"><span>Audio</span><span>${clip.audio_score.toFixed(0)}</span></div>
                  <div class="bar-track"><div class="bar-fill ${clipIsTest ? "is-test" : ""}" style="width:${Math.min(100, clip.audio_score)}%"></div></div>
                </div>
                <div class="signal-col">
                  <div class="signal-col-label"><span>Motion</span><span>${clip.motion_score.toFixed(0)}</span></div>
                  <div class="bar-track"><div class="bar-fill ${clipIsTest ? "is-test" : ""}" style="width:${Math.min(100, clip.motion_score)}%"></div></div>
                </div>
                <div class="signal-col">
                  <div class="signal-col-label"><span>Scene</span><span>${clip.scene_score.toFixed(0)}</span></div>
                  <div class="bar-track"><div class="bar-fill ${clipIsTest ? "is-test" : ""}" style="width:${Math.min(100, clip.scene_score)}%"></div></div>
                </div>
                ${speechBarHtml}
              </div>

              <div>
                <span class="caption-source-pill ${isWhisperClip ? "is-whisper" : ""}">${escapeHtml(clip.transcript_label)}</span>
              </div>

              <details class="captions-details">
                <summary>View subtitle lines (${(clip.captions || []).length})</summary>
                <ul class="captions-list">${captionsHtml}</ul>
              </details>

              <div class="clip-actions">
                <a class="btn-outline" href="${escapeHtml(clip.url)}?download=true" download="${escapeHtml(clip.filename)}">Download MP4 (${formatBytes(clip.file_size_bytes)})</a>
                <a class="btn-outline" href="${escapeHtml(clip.subtitle_url)}" download="${escapeHtml(clip.subtitle_file)}">.SRT</a>
              </div>
            </div>
          </article>
        `;
      })
      .join("");
  }

  async function pollJob(jobId) {
    if (activePollTimer) clearTimeout(activePollTimer);
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
      if (!res.ok) {
        throw new Error("Could not fetch processing status.");
      }
      const data = await res.json();

      if (data.status === "completed") {
        progressFill.style.width = "100%";
        progressPct.textContent = "100%";
        progressPanel.classList.add("hidden");
        submitBtn.disabled = false;
        updateSubmitButtonLabel();
        renderResults(data);
        loadHealth();
        resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
        loadJobs();
        return;
      }

      if (data.status === "failed") {
        progressPanel.classList.add("hidden");
        submitBtn.disabled = false;
        updateSubmitButtonLabel();
        showError(data.error || data.message || "Video processing failed.");
        return;
      }

      const pct = Math.max(2, Math.min(99, Number(data.progress || 5)));
      progressFill.style.width = `${pct}%`;
      progressPct.textContent = `${Math.round(pct)}%`;
      progressMessage.textContent = data.message || "Processing video…";
      activePollTimer = setTimeout(() => pollJob(jobId), 800);
    } catch (err) {
      progressPanel.classList.add("hidden");
      submitBtn.disabled = false;
      updateSubmitButtonLabel();
      showError(err.message || "Lost connection while checking job status.");
    }
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();
    const file = fileInput.files?.[0];
    if (!file) {
      showError("Please select an MP4 video file first.");
      return;
    }

    const fd = new FormData(form);
    fd.set("enable_whisper", document.getElementById("enableWhisper").checked ? "true" : "false");
    fd.set("burn_subtitles", document.getElementById("burnSubtitles").checked ? "true" : "false");
    fd.set("burn_titles", document.getElementById("burnTitles").checked ? "true" : "false");

    submitBtn.disabled = true;
    submitBtnText.textContent = "Uploading…";
    progressPanel.classList.remove("hidden");
    progressTitle.textContent = `Processing "${file.name}"`;
    progressMessage.textContent = "Uploading video to server…";
    progressFill.style.width = "4%";
    progressPct.textContent = "4%";

    try {
      const res = await fetch("/api/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Upload failed.");
      }
      submitBtnText.textContent = "Processing…";
      pollJob(data.job_id);
    } catch (err) {
      progressPanel.classList.add("hidden");
      submitBtn.disabled = false;
      updateSubmitButtonLabel();
      showError(err.message || "Failed to start processing.");
    }
  });

  async function loadJobs() {
    try {
      const res = await fetch("/api/jobs");
      if (!res.ok) return;
      const data = await res.json();
      const jobs = (data.jobs || []).filter((j) => j.status === "completed");
      if (jobs.length === 0) {
        jobsList.innerHTML = `<p class="empty-history">No saved clips yet. Upload an MP4 above to generate your first batch.</p>`;
        return;
      }

      jobsList.innerHTML = jobs
        .map((job) => {
          const isTest = job.effective_mode !== "ai_highlight";
          const thumb = job.thumbnail_url
            ? `<img class="job-thumb" src="${escapeHtml(job.thumbnail_url)}" alt="" loading="lazy" />`
            : `<div class="job-thumb"></div>`;
          const dateStr = job.created_at ? new Date(job.created_at).toLocaleString() : "";
          return `
            <div class="job-row">
              <div class="job-row-left">
                ${thumb}
                <div class="job-info">
                  <strong>${escapeHtml(job.source_filename || job.job_id)}</strong>
                  <span>${escapeHtml(job.effective_label || "Completed")} · ${job.clip_count} clips${dateStr ? ` · ${escapeHtml(dateStr)}` : ""}</span>
                </div>
              </div>
              <div class="job-row-actions">
                <span class="mode-badge ${isTest ? "is-test" : ""}">${isTest ? "Test" : "AI"}</span>
                <button type="button" class="btn-outline" data-open-job="${escapeHtml(job.job_id)}">Open</button>
                <button type="button" class="btn-danger-link" data-delete-job="${escapeHtml(job.job_id)}">Delete</button>
              </div>
            </div>
          `;
        })
        .join("");

      jobsList.querySelectorAll("[data-open-job]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const jid = btn.getAttribute("data-open-job");
          const r = await fetch(`/api/jobs/${encodeURIComponent(jid)}`);
          if (r.ok) {
            const manifest = await r.json();
            renderResults(manifest);
            resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
          }
        });
      });

      jobsList.querySelectorAll("[data-delete-job]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const jid = btn.getAttribute("data-delete-job");
          if (!confirm(`Delete output folder for job ${jid}?`)) return;
          const r = await fetch(`/api/jobs/${encodeURIComponent(jid)}`, { method: "DELETE" });
          if (r.ok) loadJobs();
        });
      });
    } catch {
      // Keep UI responsive even if history fetch fails
    }
  }

  refreshJobsBtn.addEventListener("click", loadJobs);

  updateSubmitButtonLabel();
  loadHealth();
  loadJobs();
})();

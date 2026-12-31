
function getYouTubeAccessToken() {
  const props = PropertiesService.getScriptProperties();

  const clientId = props.getProperty("YOUTUBE_CLIENT_ID");
  const clientSecret = props.getProperty("YOUTUBE_CLIENT_SECRET");
  const refreshToken = props.getProperty("YOUTUBE_REFRESH_TOKEN");

  if (!clientId || !clientSecret || !refreshToken) {
    throw new Error("Missing OAuth script properties.");
  }

  const response = UrlFetchApp.fetch(
    "https://oauth2.googleapis.com/token",
    {
      method: "post",
      payload: {
        client_id: clientId,
        client_secret: clientSecret,
        refresh_token: refreshToken,
        grant_type: "refresh_token"
      },
      muteHttpExceptions: true
    }
  );

  const data = JSON.parse(response.getContentText());

  if (response.getResponseCode() !== 200 || !data.access_token) {
    throw new Error(
      "OAuth failed: " + (data.error || response.getResponseCode())
    );
  }

  return data.access_token;
}

function verifyChannel() {
  const accessToken = getYouTubeAccessToken();

  const response = UrlFetchApp.fetch(
    "https://www.googleapis.com/youtube/v3/channels?part=snippet&mine=true",
    {
      method: "get",
      headers: {
        Authorization: "Bearer " + accessToken
      },
      muteHttpExceptions: true
    }
  );

  const data = JSON.parse(response.getContentText());

  if (response.getResponseCode() !== 200) {
    throw new Error(
      "YouTube API failed: " +
      response.getResponseCode() + " " +
      (data.error?.errors?.[0]?.reason || "")
    );
  }

  const expectedId = "UCH8nXynqz5PSXkJ3hi_JsUg";

  if (!data.items || data.items.length !== 1) {
    throw new Error("Unable to identify a single channel.");
  }

  const channel = data.items[0];

  console.log("Channel Name: " + channel.snippet.title);
  console.log("Channel ID: " + channel.id);

  if (channel.id !== expectedId) {
    throw new Error("Wrong YouTube channel. Upload blocked.");
  }

  console.log("SUCCESS: Render Sandbox verified.");
  console.log("Custom OAuth authentication is working.");
}



function importVideos() {
  const folderId = "1JZMXiG014uKKsaiHKQ-LHW6g4tZnxbw-";
  const spreadsheetUrl = "https://docs.google.com/spreadsheets/d/1v_KhGdLlXN7umj6bAk9asM7-lqbw4XxtM1pmfhP3gOg/edit";
  const lock = LockService.getScriptLock();
  lock.waitLock(30000);

  try {
    const sheet = SpreadsheetApp
      .openByUrl(spreadsheetUrl)
      .getSheetByName("Upload Queue");

    if (!sheet) {
      throw new Error("Upload Queue sheet not found.");
    }

    const folder = DriveApp.getFolderById(folderId);
    const files = folder.getFiles();

    const existing = sheet.getDataRange().getValues();

    const existingFileIds = new Set(
      existing.slice(1).map(row => String(row[1]))
    );

    const existingArchiveIds = new Set(
      existing.slice(1).map(row => String(row[0]))
    );

    const rows = [];

    while (files.hasNext()) {
      const file = files.next();
      const name = file.getName();

      if (!file.getMimeType().startsWith("video/")) {
        continue;
      }

      const match = name.match(/^RS-\d+/);

      if (!match) continue;

      const archiveId = match[0];

      if (
        existingFileIds.has(file.getId()) ||
        existingArchiveIds.has(archiveId)
      ) {
        continue;
      }

      const title = name
        .replace(/^RS-\d+\s*-\s*/, "")
        .replace(/\.[^.]+$/, "")
        .slice(0, 100);

      rows.push([
        archiveId,
        file.getId(),
        name,
        title,
        "",
        "",
        "public",
        "",
        false,
        "PENDING_REVIEW",
        "",
        "",
        "",
        0,
        ""
      ]);

      existingFileIds.add(file.getId());
      existingArchiveIds.add(archiveId);
    }

    rows.sort((a, b) => a[0].localeCompare(b[0]));

    if (rows.length > 0) {
      const startRow = sheet.getLastRow() + 1;

      sheet.getRange(startRow, 1, rows.length, 15)
        .setValues(rows);

      sheet.getRange(startRow, 9, rows.length, 1)
        .insertCheckboxes();
    }

    sheet.setFrozenRows(1);

    console.log("New videos imported: " + rows.length);
    console.log("Import completed. No videos uploaded.");

  } finally {
    lock.releaseLock();
  }
}



function generateMetadata() {
  const spreadsheetUrl =
    "https://docs.google.com/spreadsheets/d/1v_KhGdLlXN7umj6bAk9asM7-lqbw4XxtM1pmfhP3gOg/edit";

  const videosFolderId =
    "1JZMXiG014uKKsaiHKQ-LHW6g4tZnxbw-";

  const lock = LockService.getScriptLock();
  lock.waitLock(30000);

  try {
    const sheet = SpreadsheetApp
      .openByUrl(spreadsheetUrl)
      .getSheetByName("Upload Queue");

    if (!sheet) {
      throw new Error("Upload Queue not found.");
    }

    // Locate Metadata alongside the Videos folder.
    const parents = DriveApp
      .getFolderById(videosFolderId)
      .getParents();

    if (!parents.hasNext()) {
      throw new Error("Parent folder not found.");
    }

    const folders = parents.next()
      .getFoldersByName("Metadata");

    if (!folders.hasNext()) {
      throw new Error("Metadata folder not found.");
    }

    const folder = folders.next();

    if (folders.hasNext()) {
      throw new Error("Multiple Metadata folders found.");
    }

    const rows = sheet.getDataRange().getValues();

    let updated = 0;
    let skipped = 0;
    let errors = 0;

    for (let i = 1; i < rows.length; i++) {
      const row = rows[i];
      const archiveId = String(row[0]).trim();
      const rowNumber = i + 1;

      if (
        !archiveId ||
        row[10] || Number(row[13]) > 0 ||
        !["PENDING_REVIEW", "METADATA_READY", "POLICY_HOLD"].includes(row[9])
      ) {
        skipped++;
        continue;
      }

      try {
        const files = folder.getFilesByName(
          archiveId + ".json"
        );

        if (!files.hasNext()) {
          throw new Error("Metadata file not found.");
        }

        const file = files.next();

        if (files.hasNext()) {
          throw new Error("Duplicate metadata files.");
        }

        const meta = JSON.parse(
          file.getBlob().getDataAsString("UTF-8")
        );

        if (meta.experiment_id !== archiveId) {
          throw new Error("Experiment ID mismatch.");
        }

        const title = String(
          meta.youtube_title || row[3]
        ).trim().slice(0, 100);

        let description = String(
          meta.youtube_description ||
          meta.technical_description ||
          meta.experiment_objective ||
          ""
        ).trim();

        const repo =
          "https://github.com/pushp314/creatoros";

        if (!description.includes(repo)) {
          description +=
            "\n\nExplore CreatorOS:\n" + repo;
        }

        if (!description.includes("#CreatorOS")) {
          description +=
            "\n\n#CreatorOS #RenderSandbox #AIVideo";
        }

        const sourceTags = Array.isArray(meta.tags)
          ? meta.tags
          : [];

        const tags = [...new Set([
          ...sourceTags.map(String),
          "CreatorOS",
          "Render Sandbox",
          "AI Video",
          "Open Source",
          "AI Animation"
        ])].join(", ").slice(0, 400);

        // Preserve existing descriptions and tags.
        sheet.getRange(rowNumber, 4, 1, 3)
          .setValues([[
            title,
            row[4] || description.slice(0, 4500),
            row[5] || tags
          ]]);

        const policy = String(
          meta.upload_policy || "UNKNOWN"
        ).trim().toUpperCase();

        const cleared = publicationEligible_(meta, archiveId);
        const approved = cleared && (row[8] === true || policy === "ALLOW_PUBLIC");
        sheet.getRange(rowNumber, 7).setValue("public");
        sheet.getRange(rowNumber, 9).setValue(approved);
        sheet.getRange(rowNumber, 10).setValue(approved ? "READY" : "POLICY_HOLD");
        sheet.getRange(rowNumber, 15).setValue(approved ? "" : "Publication review required: " + policy);

        updated++;

        console.log(
          archiveId + ": Metadata prepared. Policy: " +
          policy
        );

      } catch (error) {
        errors++;

        sheet.getRange(rowNumber, 15)
          .setValue(String(error.message));

        console.log(
          archiveId + ": " + error.message
        );
      }
    }

    console.log("Metadata updated: " + updated);
    console.log("Skipped: " + skipped);
    console.log("Errors: " + errors);
    console.log("Completed. No videos uploaded.");

  } finally {
    lock.releaseLock();
  }
}


function auditUploadPolicies() {
  const videosFolder = DriveApp.getFolderById(
    "1JZMXiG014uKKsaiHKQ-LHW6g4tZnxbw-"
  );

  const parents = videosFolder.getParents();
  if (!parents.hasNext()) {
    throw new Error("Archive parent folder not found.");
  }

  const root = parents.next();
  const folders = root.getFoldersByName("Metadata");

  if (!folders.hasNext()) {
    throw new Error("Metadata folder not found.");
  }

  const files = folders.next().getFiles();
  let total = 0;

  while (files.hasNext()) {
    const file = files.next();

    if (!file.getName().endsWith(".json")) {
      continue;
    }

    try {
      const data = JSON.parse(
        file.getBlob().getDataAsString()
      );

      console.log(JSON.stringify({
        id: data.experiment_id,
        result: data.result,
        license: data.license_status || "UNKNOWN",
        policy: data.upload_policy || "UNKNOWN",
        flags: data.flags || [],
        qaPassed: data.qa_results?.passed ?? null
      }));

      total++;

    } catch (error) {
      console.log(
        file.getName() + ": " + error.message
      );
    }
  }

  console.log("Total experiments audited: " + total);
  console.log("Audit complete. No videos uploaded.");
}

function publicationEligible_(meta, archiveId) {
  const legacy = new Set(["RS-0001","RS-0002","RS-0003","RS-0004","RS-0005","RS-0006","RS-0007","RS-0013"]);
  const policy = String(meta.upload_policy || "").trim().toUpperCase();
  return meta.experiment_id === archiveId &&
    /^COMMERCIAL_SAFE(?:\s|$)/.test(String(meta.license_status || "")) &&
    Array.isArray(meta.flags) && meta.flags.length === 0 &&
    (policy === "ALLOW_PUBLIC" || (policy === "HOLD" && legacy.has(archiveId)));
}

function testPublicUpload(archiveId = "RS-0001") {
  const spreadsheetId =
    "1v_KhGdLlXN7umj6bAk9asM7-lqbw4XxtM1pmfhP3gOg";

  const folderId =
    "1JZMXiG014uKKsaiHKQ-LHW6g4tZnxbw-";

  const lock = LockService.getScriptLock();

  lock.waitLock(30000);

  let activeSheet, activeRow;
  try {
    // Verify the correct YouTube channel.
    verifyChannel();

    const sheet = SpreadsheetApp
      .openById(spreadsheetId)
      .getSheetByName("Upload Queue");

    const rows = sheet.getDataRange().getValues();

    const index = rows.findIndex(
      row => row[0] === archiveId
    );

    if (index < 1) {
      throw new Error("Test video not found.");
    }

    const row = rows[index];
    const rowNumber = index + 1;

    if (row[8] !== true) {
      throw new Error("Video is not approved.");
    }

    if (row[10] || Number(row[13]) > 0) {
      throw new Error(
        "Previous upload or attempt exists. Check YouTube Studio first."
      );
    }

    activeSheet = sheet;
    activeRow = rowNumber;

    if (row[6] !== "public") {
      throw new Error("Visibility must be public.");
    }

    // Verify the source metadata.
    const root = DriveApp
      .getFolderById(folderId)
      .getParents().next();

    const metadataFolder = root
      .getFoldersByName("Metadata").next();

    const metadataFiles = metadataFolder
      .getFilesByName(archiveId + ".json");

    if (!metadataFiles.hasNext()) {
      throw new Error("Metadata not found.");
    }

    const metadata = JSON.parse(
      metadataFiles.next()
        .getBlob().getDataAsString()
    );

    if (metadataFiles.hasNext() || !publicationEligible_(metadata, archiveId)) {
      throw new Error("Publication or licensing review required.");
    }
    if (!["READY", "POLICY_HOLD"].includes(row[9]) || row[7]) {
      throw new Error("Video is not ready for immediate publication.");
    }

    const file = DriveApp.getFileById(row[1]);

    if (!file.getMimeType().startsWith("video/")) {
      throw new Error("Invalid video file.");
    }

    if (file.getSize() > 45 * 1024 * 1024) {
      throw new Error(
        "Video exceeds safe single-request size."
      );
    }

    if (metadata.archive_filename !== file.getName()) {
      throw new Error("Metadata filename mismatch.");
    }
    const token = getYouTubeAccessToken();

    const body = {
      snippet: {
        title: String(row[3]).slice(0, 100),
        description: String(row[4]).slice(0, 4500),
        tags: String(row[5])
          .split(",")
          .map(tag => tag.trim())
          .filter(Boolean),
        categoryId: "28"
      },
      status: {
        privacyStatus: "public",
        selfDeclaredMadeForKids: false
      }
    };

    const init = UrlFetchApp.fetch(
      "https://www.googleapis.com/upload/youtube/v3/videos" +
      "?uploadType=resumable&part=snippet,status",
      {
        method: "post",
        contentType: "application/json",
        headers: {
          Authorization: "Bearer " + token,
          "X-Upload-Content-Type": file.getMimeType(),
          "X-Upload-Content-Length": String(file.getSize())
        },
        payload: JSON.stringify(body),
        muteHttpExceptions: true
      }
    );

    if (init.getResponseCode() !== 200) {
      throw new Error(
        "Upload initialization failed: " +
        init.getContentText()
      );
    }

    const headers = init.getAllHeaders();

    const locationKey = Object.keys(headers)
      .find(key => key.toLowerCase() === "location");

    const uploadUrl = headers[locationKey];

    if (!uploadUrl) {
      throw new Error("Upload session not created.");
    }

    sheet.getRange(rowNumber, 10)
      .setValue("UPLOADING");

    sheet.getRange(rowNumber, 14)
      .setValue(1);

    SpreadsheetApp.flush();

    try {
      const upload = UrlFetchApp.fetch(uploadUrl, {
        method: "put",
        contentType: file.getMimeType(),
        headers: {
          Authorization: "Bearer " + token
        },
        payload: file.getBlob().getBytes(),
        muteHttpExceptions: true
      });

      const result = JSON.parse(
        upload.getContentText()
      );

      if (
        upload.getResponseCode() >= 300 ||
        !result.id
      ) {
        throw new Error(
          upload.getContentText()
        );
      }

      const videoId = result.id;
      const videoUrl =
        "https://www.youtube.com/watch?v=" + videoId;

      const visibility =
        result.status?.privacyStatus || "unknown";

      sheet.getRange(rowNumber, 10, 1, 4)
        .setValues([[
          visibility === "public"
            ? "UPLOADED_PUBLIC"
            : "UPLOADED_VISIBILITY_CHECK",
          videoId,
          videoUrl,
          new Date()
        ]]);

      sheet.getRange(rowNumber, 15)
        .clearContent();

      console.log("SUCCESS: " + archiveId);
      console.log("YouTube URL: " + videoUrl);
      console.log("Actual visibility: " + visibility);

    } catch (error) {
      sheet.getRange(rowNumber, 10)
        .setValue("UPLOAD_CHECK_REQUIRED");

      sheet.getRange(rowNumber, 15)
        .setValue(String(error.message));

      throw error;
    }

  } catch (error) {
    if (activeSheet && activeRow) {
      const current = activeSheet.getRange(activeRow, 10).getValue();
      if (current !== "UPLOAD_CHECK_REQUIRED" && !String(current).startsWith("UPLOADED")) {
        activeSheet.getRange(activeRow, 10).setValue("UPLOAD_CHECK_REQUIRED");
        activeSheet.getRange(activeRow, 15).setValue(String(error.message));
      }
    }
    throw error;
  } finally {
    lock.releaseLock();
  }
}

function uploadApprovedVideos() {
  const spreadsheetId =
    "1v_KhGdLlXN7umj6bAk9asM7-lqbw4XxtM1pmfhP3gOg";

  const sheet = SpreadsheetApp
    .openById(spreadsheetId)
    .getSheetByName("Upload Queue");

  const rows = sheet.getDataRange().getValues();

  for (let i = 1; i < rows.length; i++) {
    const row = rows[i];

    const archiveId = String(row[0]);
    const visibility = row[6];
    const scheduledAt = row[7];
    const approved = row[8];
    const status = row[9];
    const videoId = row[10];
    const attempts = Number(row[13]);

    if (approved !== true) continue;
    if (visibility !== "public") continue;
    if (videoId || attempts > 0) continue;
    if (scheduledAt) continue;
    if (status !== "READY") continue;

    console.log("Uploading: " + archiveId);

    try {
      testPublicUpload(archiveId);
    } catch (error) {
      console.log(archiveId + ": " + error.message);
      // Do not retry ambiguous uploads automatically.
      return;
    }

    console.log("Upload cycle completed.");

    // Upload only one video per execution.
    return;
  }

  console.log("No eligible videos remaining.");
}


function discoverNewExperiments() {
  console.log("Checking Drive for new experiments...");

  importVideos();
  generateMetadata();

  console.log("Discovery and metadata preparation completed.");
  console.log("This function does not upload videos.");
}
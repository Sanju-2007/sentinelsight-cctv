import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { expect, test } from "@playwright/test";

function createSampleMp4(outPath: string): void {
  const backendPy = path.resolve(process.cwd(), "../backend/.venv/bin/python");
  const script = [
    "import sys, cv2, numpy as np",
    "w = cv2.VideoWriter(sys.argv[1], cv2.VideoWriter_fourcc(*'mp4v'), 6.0, (320, 240))",
    "assert w.isOpened()",
    "for i in range(6):",
    "    img = np.full((240, 320, 3), 240, dtype=np.uint8)",
    "    cv2.rectangle(img, (60 + i * 12, 50), (130 + i * 12, 200), (216, 78, 29), -1)",
    "    w.write(img)",
    "w.release()",
  ].join("\n");
  execFileSync(backendPy, ["-c", script, outPath], { stdio: "inherit" });
}

test.describe("SentinelSight Full-Stack E2E", () => {
  test("verifies URL routing, camera + zone CRUD, real video upload & MJPEG tracking, Alerts, Smart Rules, and cleanup", async ({
    page,
  }, testInfo) => {
    const pageErrors: string[] = [];
    page.on("pageerror", (err) => pageErrors.push(err.message));

    const uniqueCode = `CAM-E2E-${Date.now().toString().slice(-4)}`;
    const sampleMp4 = testInfo.outputPath("e2e_tracking_clip.mp4");
    createSampleMp4(sampleMp4);

    try {
      await page.goto("/");
      await expect(
        page.getByRole("heading", { name: /Surveillance Overview/i })
      ).toBeVisible();
      await expect(page.getByText("System Online")).toBeVisible();

      // 1. URL hash routing: navigate, reload directly on #cameras, then navigate Back
      await page.getByRole("link", { name: /^Cameras$/i }).first().click();
      await expect(page).toHaveURL(/#cameras$/);
      await expect(
        page.getByRole("heading", { name: /Camera Management/i })
      ).toBeVisible();
      await page.reload();
      await expect(
        page.getByRole("heading", { name: /Camera Management/i })
      ).toBeVisible();

      await page.goBack();
      await expect(
        page.getByRole("heading", { name: /Surveillance Overview/i })
      ).toBeVisible();

      // 2. Register camera with embedded credentials (must mask in UI) & configure zone
      await page.getByRole("link", { name: /^Cameras$/i }).first().click();
      await page.getByRole("button", { name: /Register Camera/i }).click();
      await page.getByLabel("Camera Code").fill(uniqueCode);
      await page.getByLabel("Camera Name").fill("E2E Warehouse Gate");
      await page.getByLabel("Physical Location").fill("Loading Dock");
      await page
        .getByLabel("Stream URL (Optional)")
        .fill("rtsp://operator:E2ESecretPass@192.168.1.88:554/stream1");
      await page.getByRole("button", { name: /Save Camera/i }).click();

      await expect(page.getByText(uniqueCode)).toBeVisible();
      await expect(
        page.getByText("rtsp://***:***@192.168.1.88:554/stream1")
      ).toBeVisible();
      await expect(page.getByText("E2ESecretPass")).toHaveCount(0);

      const row = page.locator("tr", { hasText: uniqueCode });
      await row.getByRole("button", { name: /Zones/i }).click();
      await page.getByLabel("Zone Key").fill("e2e_restricted");
      await page.getByLabel("Zone Name").fill("E2E Restricted Area");
      await page.getByRole("button", { name: /Add Zone/i }).click();
      await expect(page.getByText("e2e_restricted")).toBeVisible();

      // 3. Watch & Track: Upload a real MP4, verify live MJPEG stream renders & Check Alerts works
      await page.getByRole("link", { name: /Watch & Track/i }).first().click();
      await expect(page).toHaveURL(/#live$/);
      await expect(
        page.getByRole("heading", { name: /Watch & Track/i })
      ).toBeVisible();

      await page
        .getByLabel("Upload a CCTV Video (MP4, MOV, AVI)")
        .setInputFiles(sampleMp4);
      await page.getByRole("button", { name: /Upload & Track Live/i }).click();

      await expect(page.getByText("e2e_tracking_clip.mp4")).toBeVisible();
      const liveStreamImg = page.getByAltText(
        /Live person tracking for e2e_tracking_clip\.mp4/i
      );
      await expect(liveStreamImg).toBeVisible();
      await expect(page.getByText(/Tracking Progress:/i)).toBeVisible();

      await page.getByRole("button", { name: /Check for Alerts/i }).click();
      await expect(
        page.getByText(/Found \d+ alert|No unusual alerts found/i)
      ).toBeVisible({ timeout: 15000 });

      // Clean up uploaded video
      await page
        .getByRole("button", { name: "Delete video e2e_tracking_clip.mp4" })
        .click();

      // 4. Alerts: verify Alerts & Review page loads cleanly via #incidents URL
      await page.getByRole("link", { name: /^Alerts$/i }).first().click();
      await expect(page).toHaveURL(/#incidents$/);
      await expect(
        page.getByRole("heading", { name: /Alerts & Review/i })
      ).toBeVisible();

      // 5. Smart Rules & Search: Draft, approve, search, and delete monitoring rules
      await page.getByRole("link", { name: /Smart Rules/i }).first().click();
      await expect(page).toHaveURL(/#nlp$/);
      await expect(
        page.getByRole("heading", { name: /Smart Rules & Search/i })
      ).toBeVisible();

      await page
        .getByLabel("Describe Your Alert Rule")
        .fill("Alert me if someone enters the e2e_restricted zone after 10 PM.");
      await page.getByRole("button", { name: /Preview Rule/i }).click();
      await expect(page.getByText(/22:00/i).first()).toBeVisible();
      await page
        .getByRole("button", { name: /Approve & Turn On Rule/i })
        .first()
        .click();

      const ruleRow = page
        .locator("tr", { hasText: "Restricted Zone Entry" })
        .first();
      await ruleRow.getByRole("button", { name: /Delete rule/i }).click();

      await page
        .getByLabel("Describe Your Alert Rule")
        .fill("Alert me if someone takes an object and puts it in his pocket.");
      await page.getByRole("button", { name: /Preview Rule/i }).click();
      await expect(
        page.getByText(/Possible Pocket \/ Bag Concealment/i).first()
      ).toBeVisible();
      await page
        .getByRole("button", { name: /Approve & Turn On Rule/i })
        .first()
        .click();
      const pocketRow = page
        .locator("tr", { hasText: "Possible Item / Pocket Concealment" })
        .first();
      await pocketRow.getByRole("button", { name: /Delete rule/i }).click();

      // 6. Settings: Verify simplified user settings & video analysis engine
      await page.getByRole("link", { name: /^Settings$/i }).first().click();
      await expect(page).toHaveURL(/#system$/);
      await expect(
        page.getByRole("heading", { name: /^Settings$/i })
      ).toBeVisible();
      await expect(
        page.getByRole("heading", { name: /Video Analysis Engine/i })
      ).toBeVisible();

      // 7. Clean up test camera
      await page.getByRole("link", { name: /^Cameras$/i }).first().click();
      await page
        .getByRole("button", { name: `Delete camera ${uniqueCode}` })
        .click();
      await expect(page.getByText(uniqueCode)).toHaveCount(0);
      expect(pageErrors).toEqual([]);
    } finally {
      fs.rmSync(sampleMp4, { force: true });
    }
  });
});

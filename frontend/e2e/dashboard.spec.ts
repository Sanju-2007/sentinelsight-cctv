import { expect, test } from "@playwright/test";

test.describe("SentinelSight Full-Stack E2E", () => {
  test("verifies live dashboard, Watch & Track upload UI, camera + zone CRUD, Smart Rules approval, settings, and cleanup", async ({
    page,
  }) => {
    const uniqueCode = `CAM-E2E-${Date.now().toString().slice(-4)}`;

    await page.goto("/");
    await expect(
      page.getByRole("heading", { name: /Surveillance Overview/i })
    ).toBeVisible();
    await expect(page.getByText("System Online")).toBeVisible();

    // 1. Cameras: Register camera with embedded credentials (must mask in UI)
    await page.getByRole("link", { name: /^Cameras$/i }).first().click();
    await expect(
      page.getByRole("heading", { name: /Camera Management/i })
    ).toBeVisible();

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

    // 2. Configure polygon zone on the new camera
    const row = page.locator("tr", { hasText: uniqueCode });
    await row.getByRole("button", { name: /Zones/i }).click();
    await page.getByLabel("Zone Key").fill("e2e_restricted");
    await page.getByLabel("Zone Name").fill("E2E Restricted Area");
    await page.getByRole("button", { name: /Add Zone/i }).click();
    await expect(page.getByText("e2e_restricted")).toBeVisible();

    // 3. Watch & Track: Verify simple upload and live tracking interface
    await page.getByRole("link", { name: /Watch & Track/i }).first().click();
    await expect(
      page.getByRole("heading", { name: /Watch & Track/i })
    ).toBeVisible();
    await expect(
      page.getByRole("button", { name: /Upload & Track Live/i })
    ).toBeVisible();

    // 4. Smart Rules & Search: Draft and approve monitoring rule
    await page.getByRole("link", { name: /Smart Rules/i }).first().click();
    await expect(
      page.getByRole("heading", { name: /Smart Rules & Search/i })
    ).toBeVisible();

    await page
      .getByLabel("Describe Your Alert Rule")
      .fill("Alert me if someone enters the e2e_restricted zone after 10 PM.");
    await page
      .getByRole("button", { name: /Preview Rule/i })
      .click();

    await expect(page.getByText(/22:00/i).first()).toBeVisible();
    await page
      .getByRole("button", { name: /Approve & Turn On Rule/i })
      .first()
      .click();

    // Clean up the created zone rule
    const ruleRow = page.locator("tr", { hasText: "Restricted Zone Entry" }).first();
    await ruleRow.getByRole("button", { name: /Delete rule/i }).click();

    // Also test pocket concealment rule creation & activation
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

    // 5. Settings: Verify simplified user settings & video analysis engine
    await page.getByRole("link", { name: /^Settings$/i }).first().click();
    await expect(
      page.getByRole("heading", { name: /^Settings$/i })
    ).toBeVisible();
    await expect(
      page.getByRole("heading", { name: /Video Analysis Engine/i })
    ).toBeVisible();

    // 6. Clean up test camera
    await page.getByRole("link", { name: /^Cameras$/i }).first().click();
    await page
      .getByRole("button", { name: `Delete camera ${uniqueCode}` })
      .click();
    await expect(page.getByText(uniqueCode)).toHaveCount(0);
  });
});

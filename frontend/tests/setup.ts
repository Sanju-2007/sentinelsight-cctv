import "@testing-library/jest-dom/vitest";
import { vi } from "vitest";

// jsdom does not fully implement HTMLDialogElement.showModal / close by default
if (typeof HTMLDialogElement !== "undefined") {
  HTMLDialogElement.prototype.showModal = vi.fn(function (this: HTMLDialogElement) {
    this.setAttribute("open", "");
  });
  HTMLDialogElement.prototype.close = vi.fn(function (this: HTMLDialogElement) {
    this.removeAttribute("open");
  });
}

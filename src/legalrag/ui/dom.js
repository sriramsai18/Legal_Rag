/* Small helpers. Everything put into a template is escaped unless it is a template itself. */
class Html {
  constructor(text) { this.text = text; }
}
const ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

function show(value) {
  if (value === null || value === undefined || value === false) return "";
  if (Array.isArray(value)) return value.map(show).join("");
  if (value instanceof Html) return value.text;
  return String(value).replace(/[&<>"']/g, (c) => ESCAPES[c]);
}

export const html = (strings, ...values) =>
  new Html(strings.reduce((out, s, i) => out + show(values[i - 1]) + s));

/* The page policy forbids inline styles, so positions travel in data-css and are set from here. */
export function fill(element, content) {
  element.innerHTML = show(content);
  for (const el of element.querySelectorAll("[data-css]")) el.style.cssText = el.dataset.css;
}

export class ApiError extends Error {
  constructor(kind, message) {
    super(message);
    this.kind = kind;
  }
}

export async function call(path, body) {
  const options = body && {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new ApiError("offline", "The app's server does not answer.");
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = typeof data?.detail === "string" ? data.detail : "The request was not accepted.";
    throw new ApiError(data?.error || String(response.status), detail);
  }
  return data;
}

export function toast(message) {
  document.querySelector(".toast")?.remove();
  const el = document.createElement("div");
  el.className = "toast";
  el.setAttribute("role", "status");
  el.textContent = message;
  document.body.append(el);
  setTimeout(() => el.remove(), 3200);
}

/** @type {import('tailwindcss').Config} */
const token = (name) => `var(--${name})`;
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  darkMode: "class",
  theme: {
    extend: {
      colors: Object.fromEntries(["page", "soft", "line", "ink", "muted", "accent", "nav", "bad", "warn", "good"].map((name) => [name, token(name)])),
    },
  },
  plugins: [],
};

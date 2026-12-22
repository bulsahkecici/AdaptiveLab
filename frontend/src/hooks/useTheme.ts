import { useEffect, useState } from "react";

const KEY = "adaptivelab-theme";

export function useTheme() {
  const [dark, setDark] = useState(() => {
    const saved = localStorage.getItem(KEY);
    return saved ? saved === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
  });
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);
  function toggle() {
    localStorage.setItem(KEY, dark ? "light" : "dark");
    setDark(!dark);
  }
  return { dark, toggle };
}

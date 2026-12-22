import { ReactElement, useEffect, useState } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router-dom";
import KeyPrompt from "./components/KeyPrompt";
import { useTheme } from "./hooks/useTheme";
import Benchmarks from "./pages/Benchmarks";
import Comparison from "./pages/Comparison";
import DriftLab from "./pages/DriftLab";
import Experiments from "./pages/Experiments";
import Explorer from "./pages/Explorer";
import Fairness from "./pages/Fairness";
import Guardrails from "./pages/Guardrails";
import Laboratory from "./pages/Laboratory";
import Methodology from "./pages/Methodology";
import Monitor from "./pages/Monitor";
import Monitoring from "./pages/Monitoring";
import OffPolicy from "./pages/OffPolicy";
import Overview from "./pages/Overview";
import Registry from "./pages/Registry";
import Rewards from "./pages/Rewards";
import Rollout from "./pages/Rollout";
import Uplift from "./pages/Uplift";

const GROUPS: [string, [string, string, ReactElement][]][] = [
  ["Monitor", [
    ["/", "Overview", <Overview />],
    ["/monitor", "Live traffic", <Monitor />],
    ["/rewards", "Rewards", <Rewards />],
    ["/monitoring", "Drift alarms", <Monitoring />],
    ["/fairness", "Fairness", <Fairness />],
  ]],
  ["Run", [
    ["/experiments", "Experiments", <Experiments />],
    ["/explorer", "Offers", <Explorer />],
    ["/registry", "Policies", <Registry />],
    ["/rollout", "Rollout", <Rollout />],
    ["/guardrails", "Safety", <Guardrails />],
  ]],
  ["Evaluate", [
    ["/ope", "Off-policy", <OffPolicy />],
    ["/uplift", "Uplift", <Uplift />],
    ["/benchmarks", "Benchmarks", <Benchmarks />],
  ]],
  ["Simulate", [
    ["/lab", "Lab", <Laboratory />],
    ["/comparison", "Compare", <Comparison />],
    ["/drift", "Drift lab", <DriftLab />],
    ["/methodology", "Method notes", <Methodology />],
  ]],
];

export default function App() {
  const { dark, toggle } = useTheme();
  const [open, setOpen] = useState(false);
  const { pathname } = useLocation();
  useEffect(() => setOpen(false), [pathname]);
  return (
    <div className="min-h-screen md:grid md:grid-cols-[208px_minmax(0,1fr)]">
      <aside className="bg-nav text-white">
        <div className="md:sticky md:top-0 md:flex md:h-screen md:flex-col md:overflow-y-auto">
          <div className="flex items-center justify-between px-5 py-4 md:pb-3 md:pt-6">
            <h1 className="flex items-center gap-2.5 text-[17px]">
              <img src="/favicon.svg" alt="" className="h-5 w-5" />
              AdaptiveLab
            </h1>
            <button className="min-h-11 px-2 text-sm underline underline-offset-4 md:hidden" aria-expanded={open} onClick={() => setOpen(!open)}>
              {open ? "Close" : "Menu"}
            </button>
          </div>
          <nav className={`${open ? "grid" : "hidden"} grid-cols-2 gap-x-4 gap-y-4 pb-5 md:block md:pb-2`}>
            {GROUPS.map(([group, links]) => (
              <div key={group} className="md:mt-3.5">
                <div className="px-5 pb-1 text-[13px] text-[#8fa7ad]">{group}</div>
                {links.map(([to, label]) => (
                  <NavLink
                    key={to}
                    to={to}
                    end
                    className={({ isActive }) =>
                      `ml-2.5 block rounded-l px-2.5 py-2 text-sm md:py-[5px] ${isActive ? "bg-page font-semibold text-ink" : "text-[#dbe5e7] hover:bg-white/10"}`
                    }
                  >
                    {label}
                  </NavLink>
                ))}
              </div>
            ))}
          </nav>
          <button className={`${open ? "block" : "hidden"} px-5 pb-5 pt-3 text-left text-[13px] text-[#a9bcc1] hover:text-white md:mt-auto md:block`} onClick={toggle}>
            Switch to {dark ? "light" : "dark"} mode
          </button>
        </div>
      </aside>
      <main className="min-w-0 px-4 pb-16 pt-7 sm:px-8 lg:px-12">
        <div className="mx-auto max-w-[1160px]">
          <KeyPrompt />
          <Routes>
            {GROUPS.flatMap(([, links]) => links).map(([path, , page]) => <Route key={path} path={path} element={page} />)}
          </Routes>
        </div>
      </main>
    </div>
  );
}

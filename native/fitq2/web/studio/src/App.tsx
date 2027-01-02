// SPDX-License-Identifier: CC-BY-NC-SA-4.0
import React, { useCallback, useEffect, useRef, useState } from "react";
import { getT, safeStorageGet, safeStorageSet } from "./lib/i18n";
import {
  apiClearCache,
  apiGetInfo,
  apiReloadVramCap,
  apiStartTunnel,
  apiStopTunnel,
  apiSwitchDevice,
  apiSwitchModel,
  apiUpdateIpWhitelist,
  type HttpError,
} from "./lib/api";
import { shortenGpuName } from "./lib/audio";
import { ServerControlPanel } from "./components/ServerControlPanel";
import { QuickInferencePanel } from "./components/QuickInferencePanel";
import type { Lang, ServerInfo, StatusTone, Theme } from "./types";

function initLang(): Lang {
  const s = safeStorageGet("say_a_lang");
  if (s === "ko" || s === "en") return s;
  return (navigator.language || "").toLowerCase().startsWith("ko") ? "ko" : "en";
}

function initTheme(): Theme {
  return safeStorageGet("say_a_theme") === "dark" ? "dark" : "light";
}

let nextToastId = 1;

export const App: React.FC = () => {
  const [lang, setLang] = useState<Lang>(initLang);
  const [theme, setTheme] = useState<Theme>(initTheme);
  const [info, setInfo] = useState<ServerInfo | null>(null);
  const [infoErrDot, setInfoErrDot] = useState(false);
  const [selectedModel, setSelectedModel] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [isSwitchingModel, setIsSwitchingModel] = useState(false);
  const [isSwitchingGpu, setIsSwitchingGpu] = useState(false);
  const [isReloadingVram, setIsReloadingVram] = useState(false);
  const [isClearingCache, setIsClearingCache] = useState(false);
  const [isSavingWhitelist, setIsSavingWhitelist] = useState(false);
  const [isTogglingTunnel, setIsTogglingTunnel] = useState(false);
  const [tunnelPassword, setTunnelPassword] = useState("");
  const [tunnelAuthAuto, setTunnelAuthAuto] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string>(() => getT(initLang()).ready);
  const [statusTone, setStatusTone] = useState<StatusTone>("");
  const [statusInitial, setStatusInitial] = useState(true);
  const [toasts, setToasts] = useState<Array<{ id: number; msg: string }>>([]);

  const infoSeqRef = useRef(0);
  const t = getT(lang);

  const showToast = useCallback((msg: string, ms = 2600) => {
    if (!msg) return;
    const id = nextToastId++;
    setToasts((p) => [...p, { id, msg }]);
    setTimeout(() => setToasts((p) => p.filter((x) => x.id !== id)), ms);
  }, []);

  const setStatus = useCallback((msg: string, tone: StatusTone = "") => {
    setStatusInitial(false);
    setStatusMsg(msg);
    setStatusTone(tone);
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    safeStorageSet("say_a_theme", theme);
  }, [theme]);

  useEffect(() => {
    document.documentElement.lang = lang;
    safeStorageSet("say_a_lang", lang);
    if (statusInitial) setStatusMsg(getT(lang).ready);
  }, [lang, statusInitial]);

  const loadInfo = useCallback(
    async (silent = false) => {
      const seq = ++infoSeqRef.current;
      try {
        const d = await apiGetInfo();
        if (seq !== infoSeqRef.current) return;
        setInfo(d);
        setInfoErrDot(false);
        setSelectedModel((cur) => d.model || cur);
        if ((!d.tunnel?.enabled || !d.tunnel?.can_manage) && !isTogglingTunnel) {
          setTunnelPassword("");
          setTunnelAuthAuto(false);
        }
        if (!d.loaded && !isSwitchingModel && !isSwitchingGpu && !isReloadingVram) {
          setStatus(getT(lang).serverUnloaded, "err");
        }
      } catch (e) {
        if (seq === infoSeqRef.current && !silent) {
          setInfoErrDot(true);
          setStatus(getT(lang).infoErr((e as Error)?.message || String(e)), "err");
        }
        throw e;
      }
    },
    [isReloadingVram, isSwitchingGpu, isSwitchingModel, isTogglingTunnel, lang, setStatus]
  );

  // Initial load + 5s telemetry refresh while idle
  useEffect(() => {
    loadInfo(false).catch(() => {});
  }, []);

  useEffect(() => {
    const id = setInterval(() => {
      if (document.hidden || isGenerating || isSwitchingModel || isSwitchingGpu || isReloadingVram || isTogglingTunnel) return;
      loadInfo(true).catch(() => {});
    }, 5000);
    return () => clearInterval(id);
  }, [isGenerating, isReloadingVram, isSwitchingGpu, isSwitchingModel, isTogglingTunnel, loadInfo]);

  const handleSwitchModel = async (target: string) => {
    if (!target || isGenerating || isSwitchingModel || isSwitchingGpu || isReloadingVram) return;
    if (info && target === info.model && info.loaded) return;
    setIsSwitchingModel(true);
    setSelectedModel(target);
    setStatus(t.switchingModel(target), "");
    try {
      const j = await apiSwitchModel(target);
      const finalModel = j.model || target;
      setSelectedModel(finalModel);
      setStatus(t.modelSwitched(finalModel), "ok");
      showToast(t.modelSwitched(finalModel));
    } catch (e) {
      const m = (e as Error)?.message || String(e);
      setStatus(t.errPrefix(m), "err");
      showToast(t.errPrefix(m), 3600);
    } finally {
      try {
        await loadInfo(true);
      } catch {}
      setIsSwitchingModel(false);
    }
  };

  const handleSwitchGpu = async (devIdx: number) => {
    if (!Number.isInteger(devIdx) || isGenerating || isSwitchingModel || isSwitchingGpu || isReloadingVram) return;
    if (info && info.device_index === devIdx && info.loaded) return;
    const gEntry = info?.gpus?.find((g) => g.index === devIdx);
    const label = gEntry ? `GPU ${gEntry.index} · ${gEntry.name}` : `GPU ${devIdx}`;
    setIsSwitchingGpu(true);
    setStatus(t.switchingGpu(label), "");
    try {
      const j = await apiSwitchDevice(devIdx);
      setStatus(t.gpuSwitched(j.gpu || label), "ok");
      showToast(t.gpuSwitched(j.gpu || label));
    } catch (e) {
      const m = (e as Error)?.message || String(e);
      setStatus(t.errPrefix(m), "err");
      showToast(t.errPrefix(m), 3600);
    } finally {
      try {
        await loadInfo(true);
      } catch {}
      setIsSwitchingGpu(false);
    }
  };

  const handleReloadVramCap = async (vramCapMib: number): Promise<boolean> => {
    if (isGenerating || isSwitchingModel || isSwitchingGpu || isReloadingVram) return false;
    const cleanMib = Number.isFinite(vramCapMib) && vramCapMib > 0 ? Math.round(vramCapMib) : 0;
    const label = cleanMib > 0 ? t.vramCapFmt((cleanMib / 1024).toFixed(1)) : t.vramAutoLabel;
    setIsReloadingVram(true);
    setStatus(t.reloadingVram(label), "");
    try {
      const j = await apiReloadVramCap(cleanMib, true);
      const resMib = typeof j.vram_cap_mib === "number" && Number.isFinite(j.vram_cap_mib) ? j.vram_cap_mib : cleanMib;
      const doneLbl = resMib > 0 ? t.vramCapFmt((resMib / 1024).toFixed(1)) : t.vramAutoLabel;
      setStatus(t.vramReloaded(doneLbl), "ok");
      showToast(t.vramReloaded(doneLbl));
      return true;
    } catch (e) {
      const m = (e as Error)?.message || String(e);
      setStatus(t.errPrefix(m), "err");
      showToast(t.errPrefix(m), 3800);
      return false;
    } finally {
      try {
        await loadInfo(true);
      } catch {}
      setIsReloadingVram(false);
    }
  };

  const handleClearCache = async () => {
    if (isGenerating || isSwitchingModel || isSwitchingGpu || isReloadingVram || isClearingCache) return;
    setIsClearingCache(true);
    try {
      const j = await apiClearCache();
      const freedMb = typeof j.freed_cache_mb === "number" && Number.isFinite(j.freed_cache_mb) ? j.freed_cache_mb : 0;
      const msg =
        freedMb >= 1
          ? t.cacheClearedFreed(freedMb >= 1024 ? `${(freedMb / 1024).toFixed(2)} GiB` : `${Math.round(freedMb)} MB`)
          : t.cacheClearedTrim;
      showToast(msg);
    } catch (e) {
      const m = (e as Error)?.message || String(e);
      showToast(t.errPrefix(m), 3400);
    } finally {
      try {
        await loadInfo(true);
      } catch {}
      setIsClearingCache(false);
    }
  };

  const handleUpdateIpWhitelist = async (payload: { enabled?: boolean; ips?: string }): Promise<boolean> => {
    if (isSavingWhitelist) return false;
    setIsSavingWhitelist(true);
    try {
      const j = await apiUpdateIpWhitelist(payload);
      const on = !!j.enabled;
      const cnt = typeof j.count === "number" ? j.count : Array.isArray(j.ips) ? j.ips.length : 0;
      showToast(on ? t.wlSavedOn(cnt) : t.wlSavedOff);
      return true;
    } catch (e) {
      const m = (e as Error)?.message || String(e);
      setStatus(t.errPrefix(m), "err");
      showToast(t.errPrefix(m), 3800);
      return false;
    } finally {
      try {
        await loadInfo(true);
      } catch {}
      setIsSavingWhitelist(false);
    }
  };

  const handleToggleTunnel = async () => {
    if (isTogglingTunnel) return;
    const currentlyOn = !!info?.tunnel?.enabled;
    setIsTogglingTunnel(true);
    try {
      if (currentlyOn) {
        await apiStopTunnel();
        setTunnelPassword("");
        setTunnelAuthAuto(false);
        setStatus(t.tunStoppedMsg, "ok");
        showToast(t.tunStoppedMsg);
      } else {
        const j = await apiStartTunnel();
        if (j.password) {
          setTunnelPassword(j.password);
          setTunnelAuthAuto(!!j.auth_auto);
        }
        setStatus(t.tunStartedMsg, "ok");
        showToast(t.tunStartedMsg);
      }
    } catch (e) {
      const err = e as HttpError;
      let m = err.message || String(e);
      if (!currentlyOn && (err.code === "cloudflared_launch_failed" || /not found|enoent|cannot execute/i.test(m))) {
        m = t.tunMissing;
      }
      setStatus(t.errPrefix(m), "err");
      showToast(t.errPrefix(m), 3800);
    } finally {
      setIsTogglingTunnel(false);
      try {
        await loadInfo(true);
      } catch {}
    }
  };

  const hdrDotCls =
    "dot" +
    (infoErrDot
      ? " err"
      : !info || isSwitchingModel || isSwitchingGpu || isReloadingVram
        ? " warn"
        : info.loaded
          ? ""
          : " err");

  return (
    <div className="console-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand-group">
            <span className="brand-mark" aria-hidden="true">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round">
                <path d="M4 10v4M8 6v12M12 3v18M16 7v10M20 10v4" />
              </svg>
            </span>
            <div>
              <div className="brand-title-row">
                <strong className="brand-name">Say-A</strong>
                <span className="badge" id="footVer">
                  {info?.version ? `v${info.version}` : "Console"}
                </span>
                <span className="status-chip">
                  <span className={hdrDotCls} id="hdrDot" />
                  <span id="navModelName">
                    {info ? `${String(info.model || "-").replace(/^drama3-fitq2-/, "")}${info.gpu ? ` · ${shortenGpuName(info.gpu)}` : ""}` : "…"}
                  </span>
                </span>
              </div>
              <p className="brand-sub">{t.consoleSub}</p>
            </div>
          </div>

          <div className="topbar-actions">
            <a className="btn btn-outline btn-xs" href="/docs" target="_blank" rel="noopener noreferrer">
              API Docs
            </a>
            <a className="btn btn-text btn-xs desktop-only" href="/openapi.json" target="_blank" rel="noopener noreferrer">
              OpenAPI
            </a>
            <button
              type="button"
              id="langBtn"
              className="btn btn-text btn-xs"
              onClick={() => setLang(lang === "ko" ? "en" : "ko")}
            >
              {t.langBtn}
            </button>
            <button
              type="button"
              id="themeBtn"
              className="btn btn-outline btn-xs"
              onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
            >
              {theme === "dark" ? t.themeLight : t.themeDark}
            </button>
          </div>
        </div>
      </header>

      <main className="console-grid">
        <ServerControlPanel
          lang={lang}
          info={info}
          selectedModel={selectedModel}
          busy={isGenerating || isSwitchingModel || isSwitchingGpu || isReloadingVram}
          isReloadingVram={isReloadingVram}
          isClearingCache={isClearingCache}
          isSavingWhitelist={isSavingWhitelist}
          isTogglingTunnel={isTogglingTunnel}
          tunnelPassword={tunnelPassword}
          tunnelAuthAuto={tunnelAuthAuto}
          onSwitchModel={handleSwitchModel}
          onRefreshModels={async () => {
            try {
              const latest = await apiGetInfo();
              setInfo(latest);
              setInfoErrDot(false);
              if (latest.model) setSelectedModel(latest.model);
              showToast(t.modelsRefreshed(latest.models?.length ?? 0));
            } catch (e) {
              showToast(t.errPrefix((e as Error)?.message || String(e)), 3200);
            }
          }}
          onSwitchGpu={handleSwitchGpu}
          onReloadVramCap={handleReloadVramCap}
          onClearCache={handleClearCache}
          onUpdateIpWhitelist={handleUpdateIpWhitelist}
          onToggleTunnel={handleToggleTunnel}
          onClearTunnelSecret={() => {
            setTunnelPassword("");
            setTunnelAuthAuto(false);
          }}
          onToast={showToast}
        />

        <QuickInferencePanel
          lang={lang}
          info={info}
          selectedModel={selectedModel}
          busyExternal={isSwitchingModel || isSwitchingGpu || isReloadingVram}
          isGenerating={isGenerating}
          setIsGenerating={setIsGenerating}
          statusMsg={statusMsg}
          statusTone={statusTone}
          setStatus={setStatus}
        />
      </main>

      <div className="toast-stack" id="toastStack" aria-live="polite">
        {toasts.map((x) => (
          <div key={x.id} className="toast">
            {x.msg}
          </div>
        ))}
      </div>
    </div>
  );
};

// SPDX-License-Identifier: CC-BY-NC-SA-4.0
import React, { useEffect, useState } from "react";
import { getT } from "../lib/i18n";
import { copyToClipboard } from "../lib/audio";
import type { Lang, ModelCatalogItem, ServerInfo } from "../types";

interface ServerControlPanelProps {
  lang: Lang;
  info: ServerInfo | null;
  selectedModel: string;
  busy: boolean;
  isClearingCache: boolean;
  isSavingWhitelist: boolean;
  isTogglingTunnel: boolean;
  tunnelPassword: string;
  tunnelAuthAuto: boolean;
  onSwitchModel: (model: string) => void;
  onRefreshModels: () => void;
  onSwitchGpu: (dev: number) => void;
  onClearCache: () => void;
  onUpdateIpWhitelist: (payload: { enabled?: boolean; ips?: string }) => Promise<boolean>;
  onToggleTunnel: () => void;
  onClearTunnelSecret: () => void;
  onToast: (msg: string) => void;
}

const HelpTip: React.FC<{ text: string }> = ({ text }) => (
  <span className="help-tip" tabIndex={0} aria-label={text}>
    ?
    <span className="help-tip-pop" role="tooltip">
      {text}
    </span>
  </span>
);

export const ServerControlPanel: React.FC<ServerControlPanelProps> = ({
  lang,
  info,
  selectedModel,
  busy,
  isClearingCache,
  isSavingWhitelist,
  isTogglingTunnel,
  tunnelPassword,
  tunnelAuthAuto,
  onSwitchModel,
  onRefreshModels,
  onSwitchGpu,
  onClearCache,
  onUpdateIpWhitelist,
  onToggleTunnel,
  onClearTunnelSecret,
  onToast,
}) => {
  const t = getT(lang);
  const [credRevealed, setCredRevealed] = useState(true);
  const [copiedKey, setCopiedKey] = useState("");
  const [wlDraft, setWlDraft] = useState("");
  const [wlDirty, setWlDirty] = useState(false);

  const wl = info?.ip_whitelist;
  const wlEnabled = !!wl?.enabled;
  const wlCanManage = wl?.can_manage !== false;
  const wlSavedIps = Array.isArray(wl?.ips) ? wl!.ips : [];
  const wlAutoIps = Array.isArray(wl?.auto_ips) && wl!.auto_ips.length > 0 ? wl!.auto_ips : ["127.0.0.1"];
  const wlSavedText = wlSavedIps.join("\n");

  useEffect(() => {
    if (!wlDirty) {
      setWlDraft(wlSavedText);
    }
  }, [wlSavedText, wlDirty]);

  const rawModels: ModelCatalogItem[] =
    info && Array.isArray(info.models) && info.models.length > 0
      ? info.models.map((m) => ({ id: m.id, loaded: !!m.loaded, missing: false }))
      : [];
  const hasActiveInList = !!(info?.model && rawModels.some((m) => m.id === info.model));
  const models = rawModels.slice();
  if (info?.model && info.loaded && !hasActiveInList) {
    models.unshift({ id: info.model, loaded: true, missing: true });
  } else if (models.length === 0 && info?.model) {
    models.push({ id: info.model, loaded: !!info.loaded, missing: false });
  }

  const vUsedNum = info && Number.isFinite(info.vram_used_gib) ? info.vram_used_gib : 0;
  const vTotNum = info && Number.isFinite(info.vram_total_gib) ? info.vram_total_gib : 0;
  const pVramNum = info && Number.isFinite(info.process_vram_gib) ? info.process_vram_gib! : 0;
  const vUsed = info && Number.isFinite(info.vram_used_gib) ? vUsedNum.toFixed(1) : "?";
  const vTot = info && Number.isFinite(info.vram_total_gib) ? vTotNum.toFixed(1) : "?";
  const vramPct = vTotNum > 0 ? Math.max(0, Math.min(100, (vUsedNum / vTotNum) * 100)) : 0;
  const vramSelfPct = vTotNum > 0 ? Math.max(0, Math.min(vramPct, (pVramNum / vTotNum) * 100)) : 0;
  const vramOtherPct = Math.max(0, vramPct - vramSelfPct);

  const rUsedNum = info && Number.isFinite(info.ram_used_gib) ? info.ram_used_gib! : 0;
  const rTotNum = info && Number.isFinite(info.ram_total_gib) ? info.ram_total_gib! : 0;
  const pRamNum = info && Number.isFinite(info.process_ram_gib) ? info.process_ram_gib! : 0;
  const cacheMbNum = info && Number.isFinite(info.cache_ram_mb) ? Math.max(0, info.cache_ram_mb!) : 0;
  const cacheEntries = info && Number.isInteger(info.cache_entries) ? Math.max(0, info.cache_entries!) : 0;
  const cacheGibNum = cacheMbNum / 1024;
  const modelRamGibNum = Math.max(0, pRamNum - cacheGibNum);
  const cacheSizeText = cacheMbNum >= 1024 ? `${cacheGibNum.toFixed(2)} GiB` : `${Math.round(cacheMbNum)} MB`;
  const hasRam = rTotNum > 0;
  const rUsed = hasRam ? rUsedNum.toFixed(1) : "?";
  const rTot = hasRam ? rTotNum.toFixed(1) : "?";
  const ramPct = hasRam ? Math.max(0, Math.min(100, (rUsedNum / rTotNum) * 100)) : 0;
  const ramSelfTotalPct = hasRam ? Math.max(0, Math.min(ramPct, (pRamNum / rTotNum) * 100)) : 0;
  const ramCachePct = hasRam ? Math.max(0, Math.min(ramSelfTotalPct, (cacheGibNum / rTotNum) * 100)) : 0;
  const ramModelPct = Math.max(0, ramSelfTotalPct - ramCachePct);
  const ramOtherPct = Math.max(0, ramPct - ramSelfTotalPct);
  const memLevel = (pct: number) => (pct >= 92 ? " crit" : pct >= 82 ? " warn" : "");

  const devIdx = info && Number.isInteger(info.device_index) ? info.device_index! : 0;
  const gpus = info && Array.isArray(info.gpus) ? info.gpus : [];

  const tun = info?.tunnel || {};
  const canManage = !!tun.can_manage;
  const tunOn = !!tun.enabled;
  const tunStatus = tunOn ? tun.status || "starting" : "off";
  const tunStateText =
    tunStatus === "active"
      ? t.tunActive
      : tunStatus === "error"
        ? t.tunError
        : tunStatus === "propagating"
          ? t.tunPropagating
          : tunStatus === "starting"
            ? t.tunStarting
            : t.tunOff;
  const tunDotCls = "dot" + (tunStatus === "active" ? "" : tunStatus === "error" ? " err" : tunOn ? " warn" : " off");
  const fullTunnelUrl = tunOn && tun.url ? (/^https?:\/\//i.test(tun.url) ? tun.url : "https://" + tun.url) : "";

  const apiOrigin = fullTunnelUrl || (typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:8877");
  const apiEndpoint = `${apiOrigin}/v1/tts`;
  const curlCmd = `curl -X POST "${apiEndpoint}" -H "Content-Type: application/json" -d '{"text":"Hello from Say-A"}' --output out.wav`;

  const doCopy = async (key: string, text: string) => {
    const ok = await copyToClipboard(text);
    if (ok) {
      setCopiedKey(key);
      onToast(t.copied);
      setTimeout(() => setCopiedKey((cur) => (cur === key ? "" : cur)), 1600);
    }
  };

  return (
    <aside className="console-col console-server" id="serverControlPanel">
      <div className="col-head">
        <h2>{t.serverSection}</h2>
      </div>

      {/* Unified Server Control Panel */}
      <section className="panel">
        <div className="field-block">
          <div className="field-top">
            <div className="label-row">
              <label className="field-label" htmlFor="modelSelect">
                {t.modelTitle}
              </label>
              <HelpTip text={t.modelDesc} />
            </div>
            <button
              type="button"
              id="refreshModelsBtn"
              className="btn btn-outline btn-xs"
              disabled={busy}
              onClick={onRefreshModels}
            >
              {t.refreshBtn}
            </button>
          </div>
          <select
            id="modelSelect"
            className="select-input"
            disabled={busy || models.length <= 1}
            value={selectedModel || info?.model || ""}
            onChange={(e) => onSwitchModel(e.target.value)}
          >
            {models.map((m) => (
              <option key={m.id} value={m.id} data-missing={m.missing ? "1" : undefined}>
                {m.missing ? `${m.id} (loaded)` : m.id}
              </option>
            ))}
          </select>
        </div>

        <div className="divider" />

        <div className="field-block">
          <div className="field-top">
            <div className="label-row">
              <label className="field-label" htmlFor="gpuSelect">
                {t.gpuTitle}
              </label>
              <HelpTip text={t.gpuDesc} />
            </div>
          </div>

          <div id="gpuPickerWrap">
            {gpus.length > 1 ? (
              <select
                id="gpuSelect"
                className="select-input"
                disabled={busy}
                value={String(devIdx)}
                onChange={(e) => {
                  const idx = parseInt(e.target.value, 10);
                  if (Number.isInteger(idx)) onSwitchGpu(idx);
                }}
              >
                {gpus.map((g) => {
                  const totR = Number.isFinite(g.vram_total_gib) ? Math.round(g.vram_total_gib) : 0;
                  const hasFree = typeof g.vram_free_gib === "number" && Number.isFinite(g.vram_free_gib);
                  const vTag = totR > 0
                    ? hasFree
                      ? ` (${t.gpuFreeFmt(g.vram_free_gib!.toFixed(1), totR)}${g.shared ? ` · ${t.gpuSharedTag}` : ""})`
                      : ` (${totR} GiB)`
                    : "";
                  const uTag = g.supported === false ? ` ${t.gpuUnsupported}` : "";
                  return (
                    <option key={g.index} value={String(g.index)} disabled={g.supported === false}>
                      {`[GPU ${g.index}] ${g.name || "GPU"}${vTag}${uTag}`}
                    </option>
                  );
                })}
              </select>
            ) : (
              <div className="static-hw-row">
                <span>{info?.gpu || "-"}</span>
                <span className="hint">{vTotNum > 0 ? `${vTot} GiB` : ""}</span>
              </div>
            )}
          </div>

          <div className="mem-stack">
            <div className="mem-meter">
              <div className="mem-head">
                <span className="mem-name">
                  {t.vramLabel}
                  {pVramNum > 0 && (
                    <span className="mem-self mem-self-vram" id="procVramReadout">
                      {" · "}
                      {t.sayATag(pVramNum.toFixed(1))}
                    </span>
                  )}
                </span>
                <span className="mono-pill" id="vramReadout">
                  {info ? `${vUsed} / ${vTot} GiB` : "-"}
                </span>
              </div>
              <div className="vram-bar" title={t.vramLabel}>
                {pVramNum > 0 ? (
                  <>
                    <div className="mem-bar-other" style={{ width: `${vramOtherPct.toFixed(1)}%` }} />
                    <div className={`vram-bar-fill${memLevel(vramPct)}`} style={{ width: `${vramSelfPct.toFixed(1)}%` }} />
                  </>
                ) : (
                  <div className={`vram-bar-fill${memLevel(vramPct)}`} style={{ width: `${vramPct.toFixed(1)}%` }} />
                )}
              </div>
            </div>

            <div className="mem-meter">
              <div className="mem-head">
                <span className="mem-name">
                  {t.ramLabel}
                  {pRamNum > 0 && (
                    <span className="mem-self mem-self-ram" id="procRamReadout">
                      {" · "}
                      {t.sayATag(modelRamGibNum.toFixed(1))}
                    </span>
                  )}
                </span>
                <span className="mono-pill" id="ramReadout">
                  {hasRam ? `${rUsed} / ${rTot} GiB` : "-"}
                </span>
              </div>
              <div className="vram-bar" title={t.ramLabel}>
                {pRamNum > 0 ? (
                  <>
                    <div className="mem-bar-other" style={{ width: `${ramOtherPct.toFixed(1)}%` }} />
                    <div className={`ram-bar-fill${memLevel(ramPct)}`} style={{ width: `${ramModelPct.toFixed(1)}%` }} />
                    {ramCachePct > 0 && (
                      <div className="ram-bar-cache" style={{ width: `${Math.max(0.8, ramCachePct).toFixed(1)}%` }} />
                    )}
                  </>
                ) : (
                  <div className={`ram-bar-fill${memLevel(ramPct)}`} style={{ width: `${ramPct.toFixed(1)}%` }} />
                )}
              </div>
              <div className="mem-cache-row">
                <span
                  className={`mem-cache-label${cacheMbNum >= 1 || cacheEntries > 0 ? " has-cache" : ""}`}
                  id="cacheRamReadout"
                >
                  <span className="cache-dot" />
                  {t.cacheLabel(cacheSizeText, cacheEntries)}
                </span>
                <button
                  type="button"
                  id="clearCacheBtn"
                  className="btn btn-outline btn-xs"
                  disabled={busy || isClearingCache}
                  onClick={onClearCache}
                >
                  {isClearingCache ? t.clearingCacheBtn : t.clearCacheBtn}
                </button>
              </div>
            </div>
          </div>
        </div>

        <div className="divider" />

        {/* 2. Cloudflare Quick Tunnel */}
        <div className="field-block" id="tunnelCard">
          <div className="field-top">
            <div className="label-row">
              <span className="field-label">{t.tunnelTitle}</span>
              <HelpTip text={t.tunnelDesc} />
            </div>
            <button
            type="button"
            id="tunnelBtn"
            className={`btn btn-sm${tunOn ? " btn-danger" : " btn-primary"}${!canManage ? " hidden" : ""}`}
            disabled={isTogglingTunnel}
            onClick={onToggleTunnel}
          >
            {isTogglingTunnel
              ? tunOn
                ? t.tunClosing
                : t.tunOpening
              : tunOn
                ? t.tunClose
                : t.tunOpen}
          </button>
        </div>

        <div className="tunnel-box">
          <div className="tunnel-status-line">
            <span className={tunDotCls} id="tunnelDot" />
            <strong id="tunnelStateText">{tunStateText}</strong>
          </div>

          {fullTunnelUrl && (
            <div className="copy-line" id="tunnelUrlRow">
              <a id="tunnelPublicLink" href={fullTunnelUrl} target="_blank" rel="noopener noreferrer">
                {fullTunnelUrl}
              </a>
              <button
                type="button"
                id="tunnelUrlCopy"
                className="btn btn-outline btn-xs"
                onClick={() => doCopy("tunUrl", fullTunnelUrl)}
              >
                {copiedKey === "tunUrl" ? t.copied : t.copy}
              </button>
            </div>
          )}

          {tun.error && (
            <p className="inline-err" id="tunnelErrorText">
              {tun.error}
            </p>
          )}
          {!canManage && (
            <p className="hint" id="tunnelReadonlyNote">
              {t.tunReadonly}
            </p>
          )}
        </div>

        {tunnelPassword && (
          <div className="cred-box" id="tunnelCredBar" role="status">
            <div className="cred-top">
              <div className="label-row">
                <span id="tunnelCredLabel">{tunnelAuthAuto ? t.tunCredAuto : t.tunCredKey}</span>
                <HelpTip text={tunnelAuthAuto ? t.tunCredHintAuto : t.tunCredHintKey} />
              </div>
              <button
                type="button"
                id="tunnelCredClose"
                className="btn btn-text btn-xs"
                onClick={onClearTunnelSecret}
              >
                {t.clearSecret}
              </button>
            </div>
            <div className="copy-line">
              <code id="tunnelCredVal">
                {credRevealed ? tunnelPassword : "•".repeat(Math.min(24, tunnelPassword.length))}
              </code>
              <button
                type="button"
                id="tunnelCredReveal"
                className="btn btn-outline btn-xs"
                onClick={() => setCredRevealed((v) => !v)}
              >
                {credRevealed ? t.hide : t.reveal}
              </button>
              <button
                type="button"
                id="tunnelCredCopy"
                className="btn btn-primary btn-xs"
                onClick={() => doCopy("tunPw", tunnelPassword)}
              >
                {copiedKey === "tunPw" ? t.copied : t.copy}
              </button>
            </div>
          </div>
        )}
        </div>

        <div className="divider" />

        <div className="field-block">
          <div className="field-top">
            <div className="label-row">
              <span className="field-label">{t.apiTitle}</span>
              <HelpTip text={t.apiDesc} />
            </div>
            <button
              type="button"
              className="btn btn-outline btn-xs"
              onClick={() => doCopy("curl", curlCmd)}
            >
              {copiedKey === "curl" ? t.copied : t.copyCurl}
            </button>
          </div>
          <div className="api-row" title={apiEndpoint}>
            <span className="method-badge">POST</span>
            <code className="api-path">{fullTunnelUrl ? "/v1/tts" : apiEndpoint}</code>
            {fullTunnelUrl && <span className="badge badge-acc">{t.apiViaTunnel}</span>}
            <button
              type="button"
              className="btn btn-outline btn-xs"
              onClick={() => doCopy("apiUrl", apiEndpoint)}
            >
              {copiedKey === "apiUrl" ? t.copied : t.copyUrl}
            </button>
          </div>
        </div>

        <div className="divider" />

        <div className="field-block" id="ipWhitelistSection">
          <div className="field-top">
            <div className="label-row">
              <span className="field-label">{t.wlTitle}</span>
              <HelpTip text={t.wlDesc} />
            </div>
            <label className="wl-toggle">
              <input
                type="checkbox"
                id="ipWhitelistToggle"
                checked={wlEnabled}
                disabled={!wlCanManage || isSavingWhitelist}
                onChange={async (e) => {
                  const nextOn = e.target.checked;
                  const ok = await onUpdateIpWhitelist(nextOn ? { enabled: true, ips: wlDraft } : { enabled: false });
                  if (ok && nextOn) setWlDirty(false);
                }}
              />
              <span>{t.wlEnable}</span>
            </label>
          </div>

          <div className="wl-auto-row" id="ipWhitelistAutoList">
            <span>{t.wlAutoLabel}:</span>
            {wlAutoIps.map((ip) => (
              <span key={ip} className="wl-chip">
                {ip}
              </span>
            ))}
          </div>

          {wlEnabled && (
            <>
              <textarea
                id="ipWhitelistInput"
                className="wl-area"
                rows={3}
                spellCheck={false}
                placeholder={t.wlPlaceholder}
                value={wlDraft}
                disabled={!wlCanManage || isSavingWhitelist}
                onChange={(e) => {
                  setWlDraft(e.target.value);
                  setWlDirty(true);
                }}
              />
              <div className="wl-foot">
                <span className="hint" id="ipWhitelistCount">
                  {t.wlRuleCount(wlSavedIps.length)}
                </span>
                {wlCanManage && (
                  <button
                    type="button"
                    id="ipWhitelistSaveBtn"
                    className="btn btn-primary btn-xs"
                    disabled={isSavingWhitelist}
                    onClick={async () => {
                      const ok = await onUpdateIpWhitelist({ enabled: true, ips: wlDraft });
                      if (ok) setWlDirty(false);
                    }}
                  >
                    {isSavingWhitelist ? t.wlSaving : t.wlApply}
                  </button>
                )}
              </div>
            </>
          )}

          {!wlCanManage && <p className="hint">{t.wlReadonly}</p>}
        </div>
      </section>
    </aside>
  );
};

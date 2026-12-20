import React, { useId, useState } from 'react';
import { Wifi } from 'lucide-react';
import { getApiBase, getApiToken, setApiBase, setApiToken } from '../api/client';
import ModalDialog from './ModalDialog';
import ProgressBar from './ProgressBar';

export default function TunnelModal({ open, onClose, onConnected, connected }) {
  const idPrefix = useId();
  const [url, setUrl] = useState(getApiBase() || 'http://127.0.0.1:8000');
  const [token, setToken] = useState(getApiToken());
  const [testing, setTesting] = useState(false);
  const [statusMsg, setStatusMsg] = useState('');

  if (!open) return null;

  const testAndSave = async (rawUrl, rawToken = token) => {
    const nextUrl = String(rawUrl || '').trim().replace(/\/+$/, '');
    const nextToken = String(rawToken || '').trim();
    setTesting(true);
    setStatusMsg('');
    try {
      if (nextUrl) {
        const parsed = new URL(nextUrl);
        const host = (parsed.hostname || '').toLowerCase();
        const isLoopback = host === 'localhost' || host === '127.0.0.1' || host === '::1' || host === '[::1]';
        if (parsed.protocol !== 'https:' && !isLoopback) {
          throw new Error('Remote backend URLs must use https:// to protect your access token.');
        }
      }
      const headers = {
        Accept: 'application/json',
        'ngrok-skip-browser-warning': 'true',
        ...(nextToken ? { Authorization: `Bearer ${nextToken}` } : {}),
      };
      const res = await fetch(`${nextUrl}/api/health`, { headers });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const contentType = (res.headers.get('content-type') || '').toLowerCase();
      if (!contentType.includes('application/json')) {
        throw new Error('Returned HTML instead of OmniClips API JSON (check tunnel URL)');
      }
      const json = await res.json();
      if (json.status !== 'ok') throw new Error('Unexpected health response');

      const authCheck = await fetch(`${nextUrl}/api/system/status`, { headers });
      if (authCheck.status === 401 || authCheck.status === 403) {
        throw new Error('Authentication failed — paste the Access Token printed by your tunnel launcher.');
      }
      if (!authCheck.ok) {
        throw new Error(`System check failed (HTTP ${authCheck.status})`);
      }

      setApiBase(nextUrl);
      setApiToken(nextToken);
      setUrl(nextUrl);
      setToken(nextToken);
      setStatusMsg('Connected successfully.');
      onConnected?.();
      onClose();
    } catch (err) {
      setStatusMsg(`Connection failed: ${err.message}`);
    } finally {
      setTesting(false);
    }
  };

  return (
    <ModalDialog open={open} onClose={onClose} labelledBy="tunnel-modal-title">
        <div className="row-between">
          <h2 id="tunnel-modal-title" className="section-heading">Connect backend</h2>
          <span className={`status-label ${connected ? 'success' : 'danger'}`}>
            <span className={`conn-dot ${connected ? 'online' : 'offline'}`} aria-hidden="true" />
            {connected ? 'Connected' : 'Offline'}
          </span>
        </div>

        <p className="small muted" style={{ margin: 0 }}>
          Using the hosted page? Paste the HTTPS address of your tunnel, such as from{' '}
          <code>cloudflared tunnel --url http://127.0.0.1:8000</code>. Running locally? Use the local proxy.
        </p>

        <div className="field">
          <label className="field-label" htmlFor={`${idPrefix}-tunnel-url`}>
            <span>Backend URL</span>
          </label>
          <input
            id={`${idPrefix}-tunnel-url`}
            type="url"
            className="input"
            placeholder="https://your-tunnel.trycloudflare.com"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
          />
        </div>

        <div className="field">
          <label className="field-label" htmlFor={`${idPrefix}-tunnel-token`}>
            <span>Access token (required for remote tunnels)</span>
          </label>
          <input
            id={`${idPrefix}-tunnel-token`}
            type="password"
            className="input"
            placeholder="Paste OMNICLIPS_API_TOKEN from tunnel terminal"
            value={token}
            onChange={(e) => setToken(e.target.value)}
            autoComplete="off"
          />
        </div>

        {testing && <ProgressBar label="Testing connection" />}
        {statusMsg && (
          <div className={`small ${statusMsg.includes('failed') ? 'text-danger' : 'text-success'}`}>{statusMsg}</div>
        )}

        <div className="row-between wrap">
          <button
            type="button"
            className="btn btn-sm"
            disabled={testing}
            onClick={() => {
              setUrl('');
              testAndSave('', token);
            }}
          >
            Use local proxy
          </button>
          <div className="row">
            <button type="button" className="btn btn-sm btn-ghost" disabled={testing} onClick={onClose}>
              Cancel
            </button>
            <button
              type="button"
              className="btn btn-sm btn-primary"
              disabled={testing}
              onClick={() => testAndSave(url, token)}
            >
              <Wifi size={14} /> {testing ? 'Testing...' : 'Save and connect'}
            </button>
          </div>
        </div>
    </ModalDialog>
  );
}

import React, { useEffect, useId, useRef, useState } from 'react';
import { Download, Package, Plus, RefreshCw, Trash2, Upload } from 'lucide-react';
import { api, resolveMediaUrl } from '../api/client';
import ModalDialog, { ConfirmDialog } from './ModalDialog';

function buildPackDownloadUrl(baseUrl, format) {
  if (!baseUrl) return '';
  if (baseUrl.includes('format=')) return resolveMediaUrl(baseUrl);
  const sep = baseUrl.includes('?') ? '&' : '?';
  return resolveMediaUrl(`${baseUrl}${sep}format=${format}`);
}

export default function PacksSection({
  connected = true,
  onPackApplied,
  notify,
}) {
  const idPrefix = useId();
  const fileInputRef = useRef(null);
  const [packs, setPacks] = useState([]);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState('');
  const [statusMessage, setStatusMessage] = useState('');

  const [exportOpen, setExportOpen] = useState(false);
  const [exportForm, setExportForm] = useState({
    name: '',
    pack_id: '',
    version: '1.0.0',
    author: '',
    description: '',
    tags: '',
    include_captions: true,
    include_vocab: true,
    include_lexicons: true,
    include_publish: true,
  });

  const [applyTarget, setApplyTarget] = useState(null);
  const [applyMode, setApplyMode] = useState('merge');
  const [applyComponents, setApplyComponents] = useState({
    captions: true,
    vocab: true,
    lexicons: true,
    publish: true,
  });

  const [deleteTarget, setDeleteTarget] = useState(null);

  const loadPacks = async () => {
    if (!connected) return;
    setLoading(true);
    try {
      const res = await api.listPacks();
      setPacks(Array.isArray(res?.packs) ? res.packs : []);
    } catch (err) {
      notify(`Failed loading OmniClips Packs: ${err.message}`, 'error');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (connected) loadPacks();
  }, [connected]);

  const handleOpenApply = (pack) => {
    const present = new Set(pack.components || []);
    setApplyTarget(pack);
    setApplyMode('merge');
    setApplyComponents({
      captions: present.has('captions'),
      vocab: present.has('vocab'),
      lexicons: present.has('lexicons'),
      publish: present.has('publish'),
    });
  };

  const handleApplySubmit = async (e) => {
    e.preventDefault();
    if (!applyTarget) return;
    const selected = Object.entries(applyComponents)
      .filter(([, enabled]) => enabled)
      .map(([key]) => key);
    if (selected.length === 0) {
      notify('Select at least one component to apply.', 'error');
      return;
    }
    setBusy('apply');
    try {
      const res = await api.applyPack(applyTarget.pack_id, {
        mode: applyMode,
        components: selected,
        persist_config: true,
      });
      setApplyTarget(null);
      const msg = `Applied "${applyTarget.name}" (${res.mode}): ${(res.applied_components || []).join(', ')}.`;
      setStatusMessage(msg);
      notify(msg, 'success');
      await onPackApplied?.(res);
      await loadPacks();
    } catch (err) {
      notify(`Failed applying pack: ${err.message}`, 'error');
    } finally {
      setBusy('');
    }
  };

  const handleExportSubmit = async (e) => {
    e.preventDefault();
    if (!exportForm.name.trim()) {
      notify('Enter a pack display name.', 'error');
      return;
    }
    setBusy('export');
    try {
      const tags = exportForm.tags
        .split(',')
        .map((t) => t.trim())
        .filter(Boolean);
      const res = await api.exportPack({
        pack_id: exportForm.pack_id.trim() || null,
        name: exportForm.name.trim(),
        version: exportForm.version.trim() || '1.0.0',
        author: exportForm.author.trim(),
        description: exportForm.description.trim(),
        tags,
        include_captions: exportForm.include_captions,
        include_vocab: exportForm.include_vocab,
        include_lexicons: exportForm.include_lexicons,
        include_publish: exportForm.include_publish,
      });
      setExportOpen(false);
      setExportForm({
        name: '',
        pack_id: '',
        version: '1.0.0',
        author: '',
        description: '',
        tags: '',
        include_captions: true,
        include_vocab: true,
        include_lexicons: true,
        include_publish: true,
      });
      const msg = `Saved pack "${res?.pack?.metadata?.name || res?.pack_id || 'custom'}".`;
      setStatusMessage(msg);
      notify(msg, 'success');
      await loadPacks();
    } catch (err) {
      notify(`Failed creating pack: ${err.message}`, 'error');
    } finally {
      setBusy('');
    }
  };

  const handleImportFile = async (e) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setBusy('import');
    try {
      const res = await api.importPack(file, file.name);
      const msg = `Imported pack "${res?.pack?.metadata?.name || file.name}".`;
      setStatusMessage(msg);
      notify(msg, 'success');
      await loadPacks();
    } catch (err) {
      notify(`Pack import failed: ${err.message}`, 'error');
    } finally {
      setBusy('');
    }
  };

  const handleDeleteConfirm = async () => {
    if (!deleteTarget) return;
    setBusy('delete');
    try {
      await api.deletePack(deleteTarget.pack_id);
      const msg = `Deleted pack "${deleteTarget.name}".`;
      setDeleteTarget(null);
      setStatusMessage(msg);
      notify(msg, 'success');
      await loadPacks();
    } catch (err) {
      notify(`Failed deleting pack: ${err.message}`, 'error');
    } finally {
      setBusy('');
    }
  };

  return (
    <section className="surface-sheet stack-md" aria-labelledby={`${idPrefix}-packs-heading`}>
      <div className="section-header">
        <div className="stack-xs">
          <div className="row wrap" style={{ gap: 8 }}>
            <Package size={18} />
            <h2 id={`${idPrefix}-packs-heading`} className="section-heading">
              Shareable OmniClips Packs
            </h2>
          </div>
          <p className="section-desc">
            Bundle caption styles (.ass template), transcription dictionaries, supercut lexicons, and publish rules into portable packs.
          </p>
        </div>
        <div className="row wrap" style={{ gap: 8 }}>
          <input
            ref={fileInputRef}
            id={`${idPrefix}-pack-upload`}
            type="file"
            accept=".zip,.json,.ocpack.zip,.ocpack.json"
            onChange={handleImportFile}
            style={{ display: 'none' }}
          />
          <button
            type="button"
            className="btn btn-sm"
            disabled={!connected || Boolean(busy)}
            onClick={() => fileInputRef.current?.click()}
          >
            <Upload size={14} /> {busy === 'import' ? 'Importing...' : 'Import pack'}
          </button>
          <button
            type="button"
            className="btn btn-sm btn-primary"
            disabled={!connected || Boolean(busy)}
            onClick={() => setExportOpen(true)}
          >
            <Plus size={14} /> Create pack from workspace
          </button>
          <button
            type="button"
            className="btn btn-sm btn-ghost"
            disabled={!connected || loading}
            onClick={loadPacks}
            aria-label="Refresh packs"
          >
            <RefreshCw size={14} className={loading ? 'spin' : ''} />
          </button>
        </div>
      </div>

      {statusMessage && (
        <p className="small muted" aria-live="polite" style={{ margin: 0 }}>
          {statusMessage}
        </p>
      )}

      {packs.length === 0 ? (
        <div className="empty-state">
          {loading ? 'Loading OmniClips Packs...' : 'No packs installed yet. Create one from your workspace or import a .ocpack.zip/.json file.'}
        </div>
      ) : (
        <div className="grid-auto">
          {packs.map((pack) => {
            const comps = pack.components || [];
            return (
              <article key={pack.pack_id} className="clip-item stack-sm">
                <div className="row-between wrap" style={{ gap: 6 }}>
                  <strong>{pack.name}</strong>
                  <span className={`status-label ${pack.builtin ? 'muted' : 'success'}`}>
                    {pack.builtin ? 'Built-in' : 'Installed'} · v{pack.version}
                  </span>
                </div>
                <div className="small muted">
                  <code>{pack.pack_id}</code>
                  {pack.author ? ` · by ${pack.author}` : ''}
                </div>
                {pack.description && (
                  <p className="small" style={{ margin: 0 }}>
                    {pack.description}
                  </p>
                )}
                <div className="meta-line wrap">
                  {comps.includes('captions') && <span className="status-label muted">Captions</span>}
                  {comps.includes('vocab') && (
                    <span className="status-label muted tabular">Vocab ({pack.vocab_count ?? 0})</span>
                  )}
                  {comps.includes('lexicons') && (
                    <span className="status-label muted tabular">Lexicons ({pack.lexicon_count ?? 0})</span>
                  )}
                  {comps.includes('publish') && <span className="status-label muted">Publish rules</span>}
                </div>
                <div className="row wrap" style={{ marginTop: 'auto', gap: 6 }}>
                  <button
                    type="button"
                    className="btn btn-sm btn-primary"
                    disabled={Boolean(busy)}
                    onClick={() => handleOpenApply(pack)}
                  >
                    Apply
                  </button>
                  {pack.download_zip_url && (
                    <a
                      href={buildPackDownloadUrl(pack.download_zip_url, 'zip')}
                      download={`${pack.pack_id}.ocpack.zip`}
                      className="btn btn-sm"
                    >
                      <Download size={14} /> .zip
                    </a>
                  )}
                  {pack.download_json_url && (
                    <a
                      href={buildPackDownloadUrl(pack.download_json_url, 'json')}
                      download={`${pack.pack_id}.ocpack.json`}
                      className="btn btn-sm btn-ghost"
                    >
                      <Download size={14} /> .json
                    </a>
                  )}
                  {!pack.builtin && (
                    <button
                      type="button"
                      className="btn btn-sm btn-ghost"
                      disabled={Boolean(busy)}
                      onClick={() => setDeleteTarget(pack)}
                      aria-label={`Delete ${pack.name}`}
                    >
                      <Trash2 size={14} />
                    </button>
                  )}
                </div>
              </article>
            );
          })}
        </div>
      )}

      {/* Export Workspace to Pack Modal */}
      <ModalDialog
        open={exportOpen}
        onClose={() => (busy === 'export' ? undefined : setExportOpen(false))}
        labelledBy={`${idPrefix}-export-pack-title`}
      >
        <form className="stack-md" aria-labelledby={`${idPrefix}-export-pack-title`} onSubmit={handleExportSubmit}>
          <div>
            <h2 id={`${idPrefix}-export-pack-title`} className="section-heading">
              Create OmniClips Pack
            </h2>
            <p className="small muted" style={{ margin: '4px 0 0' }}>
              Host-specific font and glossary file paths are stripped automatically before sharing.
            </p>
          </div>

          <div className="grid-2">
            <div className="field">
              <label className="field-label" htmlFor={`${idPrefix}-exp-name`}>
                <span>Display name</span>
              </label>
              <input
                id={`${idPrefix}-exp-name`}
                type="text"
                className="input"
                required
                placeholder="Valorant Ranked Pack"
                value={exportForm.name}
                onChange={(e) => setExportForm({ ...exportForm, name: e.target.value })}
              />
            </div>
            <div className="field">
              <label className="field-label" htmlFor={`${idPrefix}-exp-id`}>
                <span>
                  Pack ID <span className="field-hint">optional slug</span>
                </span>
              </label>
              <input
                id={`${idPrefix}-exp-id`}
                type="text"
                className="input"
                placeholder="valorant_ranked_pack"
                value={exportForm.pack_id}
                onChange={(e) => setExportForm({ ...exportForm, pack_id: e.target.value })}
              />
            </div>
          </div>

          <div className="grid-2">
            <div className="field">
              <label className="field-label" htmlFor={`${idPrefix}-exp-version`}>
                <span>Version</span>
              </label>
              <input
                id={`${idPrefix}-exp-version`}
                type="text"
                className="input"
                value={exportForm.version}
                onChange={(e) => setExportForm({ ...exportForm, version: e.target.value })}
              />
            </div>
            <div className="field">
              <label className="field-label" htmlFor={`${idPrefix}-exp-author`}>
                <span>Author</span>
              </label>
              <input
                id={`${idPrefix}-exp-author`}
                type="text"
                className="input"
                placeholder="@creator"
                value={exportForm.author}
                onChange={(e) => setExportForm({ ...exportForm, author: e.target.value })}
              />
            </div>
          </div>

          <div className="field">
            <label className="field-label" htmlFor={`${idPrefix}-exp-desc`}>
              <span>Description</span>
            </label>
            <textarea
              id={`${idPrefix}-exp-desc`}
              className="textarea"
              rows={2}
              value={exportForm.description}
              onChange={(e) => setExportForm({ ...exportForm, description: e.target.value })}
            />
          </div>

          <div className="field">
            <label className="field-label" htmlFor={`${idPrefix}-exp-tags`}>
              <span>
                Tags <span className="field-hint">comma-separated</span>
              </span>
            </label>
            <input
              id={`${idPrefix}-exp-tags`}
              type="text"
              className="input"
              placeholder="gaming, shorts, uppercase"
              value={exportForm.tags}
              onChange={(e) => setExportForm({ ...exportForm, tags: e.target.value })}
            />
          </div>

          <fieldset style={{ border: '1px solid var(--border)', borderRadius: 'var(--radius-md)', padding: '10px 14px' }}>
            <legend className="small strong" style={{ padding: '0 6px' }}>
              Included components
            </legend>
            <div className="row wrap" style={{ gap: '10px 18px' }}>
              {[
                { key: 'include_captions', label: 'Caption style & .ass template' },
                { key: 'include_vocab', label: 'Transcription dictionary' },
                { key: 'include_lexicons', label: 'Supercut lexicons' },
                { key: 'include_publish', label: 'Publish rules' },
              ].map((item) => {
                const cbId = `${idPrefix}-${item.key}`;
                return (
                  <label key={item.key} htmlFor={cbId} className="row small" style={{ gap: 8, cursor: 'pointer' }}>
                    <input
                      id={cbId}
                      type="checkbox"
                      checked={exportForm[item.key]}
                      onChange={(e) => setExportForm({ ...exportForm, [item.key]: e.target.checked })}
                      style={{ accentColor: 'var(--accent)', width: 16, height: 16 }}
                    />
                    <span>{item.label}</span>
                  </label>
                );
              })}
            </div>
          </fieldset>

          <div className="row-end">
            <button type="button" className="btn btn-ghost" disabled={busy === 'export'} onClick={() => setExportOpen(false)}>
              Cancel
            </button>
            <button type="submit" className="btn btn-primary" disabled={busy === 'export'}>
              {busy === 'export' ? 'Creating...' : 'Create pack'}
            </button>
          </div>
        </form>
      </ModalDialog>

      {/* Apply Pack Modal */}
      <ModalDialog
        open={Boolean(applyTarget)}
        onClose={() => (busy === 'apply' ? undefined : setApplyTarget(null))}
        labelledBy={`${idPrefix}-apply-pack-title`}
      >
        {applyTarget && (
          <form className="stack-md" aria-labelledby={`${idPrefix}-apply-pack-title`} onSubmit={handleApplySubmit}>
            <div>
              <h2 id={`${idPrefix}-apply-pack-title`} className="section-heading">
                Apply {applyTarget.name}
              </h2>
              <p className="small muted" style={{ margin: '4px 0 0' }}>
                Your local font folder and glossary path remain untouched.
              </p>
            </div>

            <fieldset style={{ border: '1px solid var(--border)', borderRadius: 'var(--radius-md)', padding: '10px 14px' }}>
              <legend className="small strong" style={{ padding: '0 6px' }}>
                Dictionary and lexicon mode
              </legend>
              <div className="stack-xs">
                <label htmlFor={`${idPrefix}-mode-merge`} className="row small" style={{ gap: 8, cursor: 'pointer' }}>
                  <input
                    id={`${idPrefix}-mode-merge`}
                    type="radio"
                    name={`${idPrefix}-apply-mode`}
                    value="merge"
                    checked={applyMode === 'merge'}
                    onChange={() => setApplyMode('merge')}
                    style={{ accentColor: 'var(--accent)' }}
                  />
                  <span>Merge (keep existing vocab entries and other lexicons)</span>
                </label>
                <label htmlFor={`${idPrefix}-mode-replace`} className="row small" style={{ gap: 8, cursor: 'pointer' }}>
                  <input
                    id={`${idPrefix}-mode-replace`}
                    type="radio"
                    name={`${idPrefix}-apply-mode`}
                    value="replace"
                    checked={applyMode === 'replace'}
                    onChange={() => setApplyMode('replace')}
                    style={{ accentColor: 'var(--accent)' }}
                  />
                  <span>Replace (overwrite vocab and clear existing lexicons first)</span>
                </label>
              </div>
            </fieldset>

            <fieldset style={{ border: '1px solid var(--border)', borderRadius: 'var(--radius-md)', padding: '10px 14px' }}>
              <legend className="small strong" style={{ padding: '0 6px' }}>
                Components to apply
              </legend>
              <div className="row wrap" style={{ gap: '10px 18px' }}>
                {[
                  { key: 'captions', label: 'Captions' },
                  { key: 'vocab', label: 'Vocab dictionary' },
                  { key: 'lexicons', label: 'Supercut lexicons' },
                  { key: 'publish', label: 'Publish rules' },
                ].map((item) => {
                  const available = (applyTarget.components || []).includes(item.key);
                  const cbId = `${idPrefix}-apply-${item.key}`;
                  return (
                    <label
                      key={item.key}
                      htmlFor={cbId}
                      className={`row small ${available ? '' : 'muted'}`}
                      style={{ gap: 8, cursor: available ? 'pointer' : 'not-allowed' }}
                    >
                      <input
                        id={cbId}
                        type="checkbox"
                        disabled={!available}
                        checked={available && applyComponents[item.key]}
                        onChange={(e) =>
                          setApplyComponents({ ...applyComponents, [item.key]: e.target.checked })
                        }
                        style={{ accentColor: 'var(--accent)', width: 16, height: 16 }}
                      />
                      <span>{item.label}</span>
                    </label>
                  );
                })}
              </div>
            </fieldset>

            <div className="row-end">
              <button type="button" className="btn btn-ghost" disabled={busy === 'apply'} onClick={() => setApplyTarget(null)}>
                Cancel
              </button>
              <button type="submit" className="btn btn-primary" disabled={busy === 'apply'}>
                {busy === 'apply' ? 'Applying...' : 'Apply pack'}
              </button>
            </div>
          </form>
        )}
      </ModalDialog>

      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title={`Delete "${deleteTarget?.name || ''}"?`}
        message="This removes the installed pack file from your data/packs/ folder. Settings already applied to your workspace stay intact."
        confirmLabel="Delete pack"
        busy={busy === 'delete'}
        onCancel={() => setDeleteTarget(null)}
        onConfirm={handleDeleteConfirm}
      />
    </section>
  );
}
